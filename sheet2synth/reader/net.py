"""ReaderNet: the neural detector of the homemade sheet reader.

Runtime module (imports only torch, numpy, cv2). It holds the model definition
(shared with training in train/train_reader.py) and CPU inference.

Input: a chunk image as the app makes them (one system, grayscale uint8,
0 = ink, 255 = paper, staff interline ~20 px). It is resized so the interline
is `net_interline` px (16 by default, stored in the checkpoint) and padded to
a multiple of 32.

Network: a fully convolutional U-Net / FPN with residual blocks
(BatchNorm + Hardswish -- a SiLU-shaped activation that is ~4x cheaper than
SiLU on CPU -- with BN folded into the convs at load time).

    stride 1  stem 8 ch -------------------------------------------+  hi-res skip
    stride 2  24 ch  -----------------------------------+          |
    stride 4  48 ch,  1 res block ---------------+      |          |
    stride 8  96 ch,  2 res blocks -------+      |      |          |
    stride 16 160 ch, 2 dilated blocks +  |      |      |          |
    stride 32 320 ch, 2 dilated blocks -> d16 -> d8 -> d4 -> d2 ---> mask head (stride 1)
                                       96     64    48    32
                                                         |
                                                         +--> heatmaps (one per glyph class),
                                                              offset (2) and size (2), stride 2

(DEFAULT_CONFIG; ~6.0 M parameters, ~35 GMAC for a 512 x 2496 net input,
theoretical receptive field ~700 px = 45 interlines.) The class and mask
heads are deliberately thin at high resolution: CPU time is dominated by the
stride-1/2 layers.

Heads
  heat  (B, K, H/2, W/2)  CenterNet class heatmap logits.
  reg   (B, 4, H/2, W/2)  sub-cell offset (dx, dy in [0, 1) of a stride-2 cell)
                          and box size (w, h) in interlines.
  mask  (B, M, H, W)      logits of every line-like mask bit at full net resolution.

Coordinates are continuous pixel coordinates (pixel k covers [k, k+1)), so a
centre at x = 10.5 is the centre of pixel 10.  `infer` returns them in the
ORIGINAL image's coordinates.
"""
from __future__ import annotations

import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FORMAT = "readernet-v1"

DEFAULT_CONFIG = {
    "stem": 8,                             # stride-1 features (the hi-res skip of the mask head)
    "widths": [24, 48, 96, 160, 320],      # strides 2, 4, 8, 16, 32
    "plain": [0, 0, 0, 0, 0],              # plain 3x3 convs after each stride-2 conv
    "depths": [0, 1, 2, 2, 2],             # residual blocks per stage
    "dilations": [1, 1, 1, 2, 2],          # dilation of the 2nd conv in each res block
    "dec": [96, 64, 48, 32],               # decoder widths at strides 16, 8, 4, 2
    "dec_res": [1, 0, 0, 0],               # residual block after each decoder fusion
    "head": 48,                            # hidden width of the stride-2 heads
    "head_k": 1,                           # kernel of the shared head layer (the fusion before is 3x3)
    "mask_up": 8,                          # stride-2 features passed up to the mask head
    "mask_hidden": 12,                     # hidden width of the stride-1 mask head
    "act": "hardswish",                    # hardswish (SiLU-shaped, ~4x cheaper on CPU) | silu | relu
}


# ----------------------------------------------------------------------------
# building blocks

ACTS = {"silu": nn.SiLU, "hardswish": nn.Hardswish, "relu": nn.ReLU}


def make_act(name):
    return ACTS[name](inplace=True) if name else nn.Identity()


class ConvBNAct(nn.Module):
    def __init__(self, cin, cout, k=3, s=1, d=1, act="silu"):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, padding=d * (k // 2), dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = make_act(act)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    @torch.no_grad()
    def fuse(self):
        """Fold the BatchNorm into the conv (inference only)."""
        if isinstance(self.bn, nn.Identity):
            return
        c, bn = self.conv, self.bn
        std = torch.sqrt(bn.running_var + bn.eps)
        w = c.weight * (bn.weight / std).reshape(-1, 1, 1, 1)
        b = bn.bias - bn.weight * bn.running_mean / std
        conv = nn.Conv2d(c.in_channels, c.out_channels, c.kernel_size, c.stride,
                         c.padding, c.dilation, c.groups, bias=True)
        conv.weight.copy_(w)
        conv.bias.copy_(b)
        self.conv, self.bn = conv, nn.Identity()


class ResBlock(nn.Module):
    def __init__(self, c, d=1, act="silu"):
        super().__init__()
        self.c1 = ConvBNAct(c, c, 3, act=act)
        self.c2 = ConvBNAct(c, c, 3, d=d, act=None)
        self.act = make_act(act)

    def forward(self, x):
        return self.act(x + self.c2(self.c1(x)))


class Up(nn.Module):
    """FPN-style fusion: upsample the coarse map, add a 1x1 projection of the
    skip, then a 3x3 conv (and an optional residual block)."""

    def __init__(self, c_coarse, c_skip, cout, res=True, act="silu"):
        super().__init__()
        self.top = ConvBNAct(c_coarse, cout, 1, act=None)
        self.lat = ConvBNAct(c_skip, cout, 1, act=None)
        self.act = make_act(act)
        self.mix = ConvBNAct(cout, cout, 3, act=act)
        self.res = ResBlock(cout, act=act) if res else nn.Identity()

    def forward(self, x, skip):
        x = F.interpolate(self.top(x), size=skip.shape[-2:], mode="nearest")
        return self.res(self.mix(self.act(x + self.lat(skip))))


# ----------------------------------------------------------------------------
# the network

class ReaderNet(nn.Module):
    def __init__(self, n_classes, n_masks, config=None):
        super().__init__()
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(config or {})
        self.config = cfg
        self.n_classes, self.n_masks = n_classes, n_masks
        st, W, D, dil, dec = cfg["stem"], cfg["widths"], cfg["depths"], cfg["dilations"], cfg["dec"]

        a = cfg["act"]
        self.stem = nn.Sequential(ConvBNAct(1, st, 3, act=a), ConvBNAct(st, st, 3, act=a))
        stages, cin = [], st
        for w, p, d, dl in zip(W, cfg["plain"], D, dil):
            blocks = ([ConvBNAct(cin, w, 3, s=2, act=a)] + [ConvBNAct(w, w, 3, act=a) for _ in range(p)]
                      + [ResBlock(w, dl, act=a) for _ in range(d)])
            stages.append(nn.Sequential(*blocks))
            cin = w
        self.stages = nn.ModuleList(stages)
        # decoder: 32 -> 16 -> 8 -> 4 -> 2
        dr = cfg["dec_res"]
        self.up16 = Up(W[4], W[3], dec[0], res=bool(dr[0]), act=a)
        self.up8 = Up(dec[0], W[2], dec[1], res=bool(dr[1]), act=a)
        self.up4 = Up(dec[1], W[1], dec[2], res=bool(dr[2]), act=a)
        self.up2 = Up(dec[2], W[0], dec[3], res=bool(dr[3]), act=a)
        h = cfg["head"]
        # one shared hidden layer for the stride-2 heads, then 1x1 to classes / regression
        self.head = ConvBNAct(dec[3], h, cfg.get("head_k", 3), act=a)
        self.heat_out = nn.Conv2d(h, n_classes, 1)
        self.reg_out = nn.Conv2d(h, 4, 1)
        mh, mu = cfg["mask_hidden"], cfg["mask_up"]
        self.mask_up = ConvBNAct(dec[3], mu, 1, act=a)
        self.mask_head = nn.Sequential(ConvBNAct(st + mu, mh, 3, act=a), nn.Conv2d(mh, n_masks, 1))
        self._init_heads()

    def _init_heads(self):
        # CenterNet prior: heatmaps start near 0.01 so the focal loss is stable
        nn.init.constant_(self.heat_out.bias, -4.6)
        nn.init.normal_(self.heat_out.weight, std=0.001)
        nn.init.constant_(self.mask_head[-1].bias, -3.0)

    def forward(self, x):
        f1 = self.stem(x)
        f2 = self.stages[0](f1)
        f4 = self.stages[1](f2)
        f8 = self.stages[2](f4)
        f16 = self.stages[3](f8)
        f32 = self.stages[4](f16)
        d = self.up16(f32, f16)
        d = self.up8(d, f8)
        d = self.up4(d, f4)
        d2 = self.up2(d, f2)
        h = self.head(d2)
        heat = self.heat_out(h)
        reg = self.reg_out(h)
        m = F.interpolate(self.mask_up(d2), size=f1.shape[-2:], mode="bilinear", align_corners=False)
        mask = self.mask_head(torch.cat([m, f1], 1))
        return heat, reg, mask

    def fuse(self):
        for m in self.modules():
            if isinstance(m, ConvBNAct):
                m.fuse()
        return self


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------
# preprocessing shared by training and inference

def to_gray(img):
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def resize_to(img, scale):
    """Resize a uint8 image by `scale` the way the net expects (area for
    shrinking, linear for enlarging). Returns the image; its size is
    round(H * scale) x round(W * scale)."""
    h, w = img.shape[:2]
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    if (nh, nw) == (h, w):
        return img
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (nw, nh), interpolation=interp)


def resize_channels(a, size_wh, interp):
    """cv2.resize of an (H, W, C) array with any C (some OpenCV builds and
    interpolations accept at most 4 channels): groups of 4. Returns (h, w, C)."""
    if a.ndim == 2:
        a = a[:, :, None]
    C = a.shape[2]
    if C <= 4:
        r = cv2.resize(a, size_wh, interpolation=interp)
        return r if r.ndim == 3 else r[:, :, None]
    parts = []
    for i in range(0, C, 4):
        r = cv2.resize(np.ascontiguousarray(a[:, :, i:i + 4]), size_wh, interpolation=interp)
        parts.append(r if r.ndim == 3 else r[:, :, None])
    return np.concatenate(parts, 2)


def to_input(img_u8):
    """uint8 gray (0 ink, 255 paper) -> float32 array with ink = 1."""
    return (255.0 - img_u8.astype(np.float32)) * (1.0 / 255.0)


def pad32(a, mult=32):
    """Pad a 2-D float array (ink = 1, paper = 0) at the bottom/right to a multiple."""
    h, w = a.shape
    ph, pw = (-h) % mult, (-w) % mult
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw)))
    return a


# ----------------------------------------------------------------------------
# checkpoint I/O

def make_checkpoint(model, class_names, mask_names, *, src_interline=20.0, net_interline=16.0,
                    thresholds=None, mask_thresholds=None, data_version="", train_info=None,
                    half=True):
    """Build the small shippable checkpoint dict (conv weights fp16, BN fp32)."""
    sd = {}
    for k, v in model.state_dict().items():
        v = v.detach().cpu()
        if half and v.is_floating_point() and v.ndim == 4:
            v = v.half()
        sd[k] = v.clone()
    if thresholds is None:
        thresholds = [0.35] * len(class_names)
    if mask_thresholds is None:
        mask_thresholds = [0.5] * len(mask_names)
    return {
        "format": FORMAT,
        "config": dict(model.config),
        "class_names": list(class_names),
        "mask_names": list(mask_names),
        "src_interline": float(src_interline),
        "net_interline": float(net_interline),
        "thresholds": [float(t) for t in thresholds],
        "mask_thresholds": [float(t) for t in mask_thresholds],
        "data_version": str(data_version),
        "train_info": dict(train_info or {}),
        "state_dict": sd,
    }


def default_threads():
    # measured on an i9-13900H (6P+8E, 20 threads): 6-8 threads are fastest,
    # more threads land on E-cores and slow every conv down
    n = os.cpu_count() or 4
    return max(1, min(8, n // 2))


def load(path, threads=None, fuse=True):
    """Load a checkpoint -> ReaderNet on CPU (float32, eval, BN folded).
    The checkpoint's metadata is in `model.meta`."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} checkpoint")
    model = ReaderNet(len(ck["class_names"]), len(ck["mask_names"]), ck["config"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in ck["state_dict"].items()})
    model.eval()
    if fuse:
        model.fuse()
    model.to(memory_format=torch.channels_last)        # faster oneDNN convs on CPU
    model.meta = {k: v for k, v in ck.items() if k != "state_dict"}
    if threads is None:
        threads = default_threads()
    if threads and torch.get_num_threads() != threads:
        torch.set_num_threads(threads)
    return model


def model_from_checkpoint_dict(ck):
    model = ReaderNet(len(ck["class_names"]), len(ck["mask_names"]), ck["config"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in ck["state_dict"].items()})
    model.meta = {k: v for k, v in ck.items() if k != "state_dict"}
    return model


# ----------------------------------------------------------------------------
# inference

def _forward_tiled(model, x, max_pixels, tile_w, overlap):
    """Run the net on a padded (1, 1, H, W) tensor, whole or in overlapping
    vertical-cut tiles along x. Returns heat, reg (stride 2) and mask (stride 1)
    logits for the whole padded image."""
    _, _, H, W = x.shape
    tile_w = max(256, (tile_w // 32) * 32)
    overlap = max(32, (overlap // 32) * 32)
    if H * W <= max_pixels or W <= tile_w:
        return model(x)
    starts = tile_starts(W, tile_w, overlap)
    n = len(starts)
    # boundary between tile i and i+1: middle of their overlap, on the 32 grid
    bounds = [0] + [int(round((starts[i + 1] + starts[i] + tile_w) / 64.0)) * 32
                    for i in range(n - 1)] + [W]
    heat = reg = mask = None
    for i, s in enumerate(starts):
        e = s + tile_w
        h_, r_, m_ = model(x[..., s:e])
        if heat is None:
            cl = torch.channels_last if h_.is_contiguous(memory_format=torch.channels_last) \
                else torch.contiguous_format
            heat = torch.empty((1, h_.shape[1], H // 2, W // 2), dtype=h_.dtype, memory_format=cl)
            reg = torch.empty((1, r_.shape[1], H // 2, W // 2), dtype=r_.dtype, memory_format=cl)
            mask = torch.empty((1, m_.shape[1], H, W), dtype=m_.dtype, memory_format=cl)
        a, b = bounds[i], bounds[i + 1]
        heat[..., a // 2:b // 2] = h_[..., (a - s) // 2:(b - s) // 2]
        reg[..., a // 2:b // 2] = r_[..., (a - s) // 2:(b - s) // 2]
        mask[..., a:b] = m_[..., a - s:b - s]
    return heat, reg, mask


def tile_starts(W, tile_w, overlap):
    """x starts (multiples of 32) of tiles of width tile_w covering [0, W) with
    at least `overlap` px of context on each side of every internal seam."""
    step = max(32, tile_w - 2 * overlap) // 32 * 32
    starts = list(range(0, max(0, W - tile_w) + 1, step))
    if starts[-1] + tile_w < W:
        starts.append(W - tile_w)
    return starts


def _logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def decode_heat(heat, reg, thresholds, max_objects=4000, stride=2, max_candidates=200_000):
    """Peaks of the class heatmaps (3x3 local maxima above the class threshold).

    heat (h, w, K) logits and reg (h, w, 4), any strides (the NHWC view of a
    channels-last output is free). Returns an array of rows
    (cls, cx, cy, w, h, score) in NET pixel coordinates, w/h in interlines.
    max_pool2d is very slow on CPU, so the threshold goes first and the 3x3
    neighbourhood is only checked at the (few) candidates."""
    h, w, K = heat.shape
    thr = torch.tensor([_logit(t) for t in thresholds], dtype=heat.dtype)
    cand = (heat > thr).nonzero(as_tuple=False)               # (n, 3) = y, x, cls
    if cand.shape[0] == 0:
        return np.zeros((0, 6), np.float32)
    y, x, c = cand.unbind(1)
    v = heat[y, x, c]
    if v.shape[0] > max_candidates:
        top = torch.topk(v, max_candidates).indices
        y, x, c, v = y[top], x[top], c[top], v[top]
    keep = torch.ones_like(v, dtype=torch.bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                ny, nx = y + dy, x + dx
                inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
                n = heat[ny.clamp(0, h - 1), nx.clamp(0, w - 1), c]
                # strict on one side so a plateau of equal values yields one peak
                keep &= ((v > n) if (dy, dx) < (0, 0) else (v >= n)) | ~inside
    y, x, c, v = y[keep], x[keep], c[keep], v[keep]
    if v.shape[0] > max_objects:
        top = torch.topk(v, max_objects).indices
        y, x, c, v = y[top], x[top], c[top], v[top]
    r = reg[y, x].float()                                     # (n, 4)
    cx = (x.float() + r[:, 0].clamp(0, 1)) * stride
    cy = (y.float() + r[:, 1].clamp(0, 1)) * stride
    out = torch.stack([c.float(), cx, cy, r[:, 2].clamp(min=0), r[:, 3].clamp(min=0),
                       torch.sigmoid(v.float())], 1)
    return out.numpy()


@torch.inference_mode()
def infer(model, img, interline=None, thresholds=None, want_masks=True, mask_dtype=np.uint8,
          max_pixels=2_600_000, tile_w=1536, overlap=128, max_objects=4000):
    """Detect glyphs and line-like masks in a chunk image.

    img        uint8 grayscale (or BGR) chunk, 0 = ink, 255 = paper.
    interline  measured staff interline of `img` in px (default: the
               checkpoint's src_interline, i.e. the app's 20 px chunks).
    Returns {"objects": [(class_id, class_name, cx, cy, w, h, score), ...]
             (ORIGINAL image coordinates, continuous pixel units),
             "masks": {name: (H, W) uint8 0-255 (or float32 0-1)},
             "scale": net px per original px, "timing": {...} (seconds)}.
    """
    t0 = time.perf_counter()
    meta = model.meta
    src_il = float(interline or meta["src_interline"])
    s = meta["net_interline"] / src_il
    names = meta["class_names"]
    thr = thresholds if thresholds is not None else meta["thresholds"]
    if isinstance(thr, (int, float)):
        thr = [float(thr)] * len(names)

    g = to_gray(img)
    H, W = g.shape
    small = resize_to(g, s)
    hn, wn = small.shape
    sx, sy = wn / W, hn / H                                   # exact per-axis scale
    a = pad32(to_input(small))
    x = torch.from_numpy(a)[None, None].contiguous(memory_format=torch.channels_last)
    t1 = time.perf_counter()
    heat, reg, mask = _forward_tiled(model, x, max_pixels, tile_w, overlap)
    t2 = time.perf_counter()

    hh, hw = (hn + 1) // 2, (wn + 1) // 2
    det = decode_heat(heat[0].permute(1, 2, 0)[:hh, :hw], reg[0].permute(1, 2, 0)[:hh, :hw],
                      thr, max_objects)
    il_net = meta["net_interline"]
    objects = []
    for c, cx, cy, bw, bh, sc in det:
        c = int(c)
        objects.append((c, names[c], float(cx / sx), float(cy / sy),
                        float(bw * il_net / sx), float(bh * il_net / sy), float(sc)))
    objects.sort(key=lambda o: (o[2], o[3]))
    t3 = time.perf_counter()

    masks = {}
    if want_masks:
        # sigmoid at net resolution, then one multi-channel cv2 resize (HWC)
        m = torch.sigmoid(mask[0].permute(1, 2, 0)[:hn, :wn])
        if mask_dtype == np.uint8:
            m = (m * 255.0 + 0.5).to(torch.uint8)
        mn = np.ascontiguousarray(m.numpy())
        big = resize_channels(mn, (W, H), cv2.INTER_LINEAR)
        try:
            chans = cv2.split(big)
        except cv2.error:                                     # builds limited to 4 channels
            chans = list(np.moveaxis(big, 2, 0).copy())
        masks = {name: chans[i] for i, name in enumerate(meta["mask_names"])}
    t4 = time.perf_counter()
    return {"objects": objects, "masks": masks, "scale": s,
            "timing": {"prep": t1 - t0, "net": t2 - t1, "decode": t3 - t2,
                       "masks": t4 - t3, "total": t4 - t0}}
