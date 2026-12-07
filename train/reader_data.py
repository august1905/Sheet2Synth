"""PyTorch data pipeline for ReaderNet (train/train_reader.py).

A sample is one generated system (see train/README.md):
    NNNNNN.png        clean grayscale system, interline 20 px
    NNNNNN.mask.png   uint16 bit mask, bit i = taxonomy.MASK_NAMES[i]
    NNNNNN.json       ground truth (objects with class id, bbox, centre, ...)

Per sample (in a DataLoader worker):
  1. pick the net scale (16 px interline, +-8 % jitter: covers staff-finder error)
     and a crop window in source pixels, biased so it contains staff;
  2. degrade the crop with train/degrade.py (video 60 %, scan 20 %, clean 20 %;
     geometry unchanged, so labels stay valid) + brightness/contrast jitter;
  3. resize with the SAME function the runtime uses (sheet2synth.reader.net),
     small vertical shift, pad to the crop size;
  4. masks: every bit plane is area-resized and thresholded at 40 % coverage
     (thin 1.5 px lines survive the 0.8 scale), packed back into uint16;
  5. objects -> (cls, cx, cy, w, h) in net pixels.

Heatmaps / offset / size targets are built on the GPU from the object list
(`build_targets`): shipping 87 dense heatmaps per crop through worker IPC
would cost ~15 MB per sample.

Data workers do not import torch (`Feeder`, `val_items`): on Windows every
process that imports torch loads all of torch/lib's CUDA DLLs, ~1.5 GB of
commit charge per worker, which a 16 GB machine shared with the generator
cannot afford. With S2S_NO_TORCH=1 this module needs only numpy / cv2 /
degrade.py.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import taxonomy                                       # noqa: E402

NO_TORCH = os.environ.get("S2S_NO_TORCH") == "1"


def _resize_to_copy(img, scale):
    """Copy of sheet2synth.reader.net.resize_to for torch-free workers
    (net.py imports torch); train_reader checks at start that both agree."""
    h, w = img.shape[:2]
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    if (nh, nw) == (h, w):
        return img
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (nw, nh), interpolation=interp)


if NO_TORCH:
    torch = None
    Dataset = object
    resize_to = _resize_to_copy
else:
    import torch                                      # noqa: E402
    from torch.utils.data import Dataset              # noqa: E402
    from sheet2synth.reader import net as rnet        # noqa: E402
    resize_to = rnet.resize_to

CLASS_NAMES = list(taxonomy.NAMES)
MASK_NAMES = list(taxonomy.MASK_NAMES)
N_CLASSES, N_MASKS = len(CLASS_NAMES), len(MASK_NAMES)
SRC_INTERLINE = 20.0
NET_INTERLINE = 16.0
MAX_OBJS = 1024
MASK_COVER = 0.4             # coverage above which a resized mask pixel is "on"

try:                         # the generator's on-the-fly degradations
    import degrade as _degrade                        # noqa: E402
except Exception as e:       # pragma: no cover - only while degrade.py is being written
    _degrade = None
    _degrade_err = repr(e)


# ----------------------------------------------------------------------------
# ground-truth parsing (the one place that knows the json schema)

MIN_VISIBLE = 0.6           # objects cut by the chunk edge: below this visible fraction, no target


def parse_objects(js, min_visible=MIN_VISIBLE):
    """json -> float32 array (n, 5): cls, cx, cy, w, h in source pixels
    (continuous coordinates: pixel k covers [k, k+1)). "bbox" is the visible
    (clipped) box, "c" its centre; objects with clipped < min_visible are
    dropped (too little of the glyph shows to name it)."""
    out = []
    for o in js.get("objects", []):
        c = o.get("cls")
        if c is None or not (0 <= int(c) < N_CLASSES):
            continue
        if float(o.get("clipped", 1.0)) < min_visible:
            continue
        bb = o.get("bbox")
        if bb is not None:
            x0, y0, x1, y1 = (float(v) for v in bb)
            w, h = x1 - x0, y1 - y0
        else:
            w = h = 0.0
        ce = o.get("c") or o.get("center") or o.get("centre")
        if ce is not None:
            cx, cy = float(ce[0]), float(ce[1])
        elif bb is not None:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        else:
            continue
        out.append((int(c), cx, cy, max(w, 1.0), max(h, 1.0)))
    if not out:
        return np.zeros((0, 5), np.float32)
    return np.asarray(out, np.float32)


def interline_of(js):
    """Staff interline of a sample in px (render.py: layout.S, = 20)."""
    v = js.get("interline") or (js.get("layout") or {}).get("S")
    return float(v) if v else SRC_INTERLINE


def staff_rows(js, shape):
    """(top, bottom) source-y extents of the staves, for crop biasing."""
    rows = []
    for st in js.get("staves", []) or []:
        ys = st.get("lines") or st.get("line_y") or st.get("y")
        if isinstance(ys, (list, tuple)):
            ys = [float(v) for v in ys if isinstance(v, (int, float))]   # null = line not rendered
            if ys:
                rows.append((min(ys), max(ys)))
        elif isinstance(st, dict) and "top" in st and "bottom" in st:
            rows.append((float(st["top"]), float(st["bottom"])))
    return rows


def unpack_mask(m16):
    """uint16 (H, W) -> uint8 (H, W, 16) with 0/255 per bit (bit i in channel i)."""
    m16 = np.ascontiguousarray(m16, dtype="<u2")
    h, w = m16.shape
    bits = np.unpackbits(m16.view(np.uint8).reshape(h, w, 2), axis=-1, bitorder="little")
    bits *= 255
    return bits


def pack_mask(on):
    """bool (H, W, 16) -> uint16 (H, W)."""
    h, w, _ = on.shape
    return np.packbits(on, axis=-1, bitorder="little").reshape(h, w * 2).view("<u2").reshape(h, w)


_BIT_LUTS = [np.where(np.arange(256) & (1 << b), 255, 0).astype(np.uint8) for b in range(8)]


def resize_mask_ref(m16, scale, out_hw=None):
    """Reference (numpy) version of resize_mask."""
    h, w = m16.shape
    nh, nw = out_hw if out_hw else (max(1, int(round(h * scale))), max(1, int(round(w * scale))))
    anyb = int(np.bitwise_or.reduce(m16, axis=None)) if m16.size else 0
    out = np.zeros((nh, nw), np.uint16)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    thr = max(1, int(255 * MASK_COVER))
    for b in range(16):
        if anyb >> b & 1:
            plane = ((m16 & np.uint16(1 << b)) != 0).view(np.uint8) * np.uint8(255)
            r = cv2.resize(plane, (nw, nh), interpolation=interp)
            out |= (r >= thr).view(np.uint8).astype(np.uint16) << np.uint16(b)
    return out


def resize_mask(m16, scale, out_hw=None):
    """Area-resize every bit plane and keep pixels covered >= MASK_COVER
    (bit-exact with resize_mask_ref, ~3x faster: byte planes + cv2 LUT /
    threshold / bitwise ops)."""
    h, w = m16.shape
    nh, nw = out_hw if out_hw else (max(1, int(round(h * scale))), max(1, int(round(w * scale))))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    thr = max(1, int(255 * MASK_COVER))
    m16 = np.ascontiguousarray(m16, dtype="<u2")
    by = m16.view(np.uint8).reshape(h, w, 2)
    out = np.zeros((nh, nw, 2), np.uint8)
    for half in range(2):
        src = np.ascontiguousarray(by[:, :, half])
        present = int(np.bitwise_or.reduce(src, axis=None)) if src.size else 0   # bits used
        if not present:
            continue
        acc = np.zeros((nh, nw), np.uint8)
        for b in range(8):
            if present >> b & 1:
                plane = cv2.LUT(src, _BIT_LUTS[b])
                r = cv2.resize(plane, (nw, nh), interpolation=interp)
                _, t = cv2.threshold(r, thr - 1, 1 << b, cv2.THRESH_BINARY)
                cv2.bitwise_or(acc, t, dst=acc)
        out[:, :, half] = acc
    return out.view("<u2").reshape(nh, nw)


def read_png(path, flags):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flags)


def list_samples(root):
    """Complete samples (json + png + mask.png) in a split folder, sorted."""
    root = Path(root)
    if not root.exists():
        return []
    names = {e.name for e in os.scandir(root)}
    ids = sorted(n[:-5] for n in names if n.endswith(".json") and not n.endswith(".mask.json"))
    return [root / i for i in ids if i + ".png" in names and i + ".mask.png" in names]


def load_sample(stem):
    stem = Path(stem)
    img = read_png(str(stem) + ".png", cv2.IMREAD_GRAYSCALE)
    m16 = read_png(str(stem) + ".mask.png", cv2.IMREAD_UNCHANGED)
    with open(str(stem) + ".json", encoding="utf-8") as f:
        js = json.load(f)
    if m16 is None or m16.dtype != np.uint16:
        m16 = (m16 if m16 is not None else np.zeros(img.shape, np.uint16)).astype(np.uint16)
    return img, m16, js


# ----------------------------------------------------------------------------
# degradation

def degrade_crop(img, m16, rng, mix=(0.6, 0.2, 0.2)):
    """Apply one of video / scan / clean degradations (train/degrade.py).
    Returns (img, m16, kind, noise). Pixels changed by synthetic cursors /
    highlight boxes / erasures go to mask bit cursor_or_noise."""
    u = rng.random()
    kind = "video" if u < mix[0] else ("scan" if u < mix[0] + mix[1] else "clean")
    if _degrade is None:
        return _fallback_degrade(img, kind, rng), m16, kind, None
    out, noise = _degrade.degrade(img, rng, kind, mask=m16)
    if noise is not None and noise.any():
        m16 = _degrade.apply_noise_bit(m16, noise)
    else:
        noise = None
    return out, m16, kind, noise


def drop_erased(objs, before, after, noise, x0=0, y0=0, min_kept=0.35):
    """Objects (source px, crop offset x0, y0) that a synthetic erasure (the
    app's removed cursor strip) wiped out are not targets: among objects that
    touch noise pixels, keep those that still show >= min_kept of their ink."""
    if noise is None or len(objs) == 0:
        return objs
    h, w = before.shape
    ink0 = (before < 128).view(np.uint8)
    kept = ((before < 128) & (after < 170)).view(np.uint8)
    nz = noise.astype(bool).view(np.uint8)
    I0, I1, IN = cv2.integral(ink0), cv2.integral(kept), cv2.integral(nz)
    keep = np.ones(len(objs), bool)
    for k, (c, cx, cy, bw, bh) in enumerate(objs):
        a = int(np.clip(cx - x0 - bw / 2, 0, w)), int(np.clip(cy - y0 - bh / 2, 0, h))
        b = int(np.clip(cx - x0 + bw / 2 + 1, 0, w)), int(np.clip(cy - y0 + bh / 2 + 1, 0, h))
        if b[0] <= a[0] or b[1] <= a[1]:
            continue
        box = lambda I: I[b[1], b[0]] - I[a[1], b[0]] - I[b[1], a[0]] + I[a[1], a[0]]  # noqa: E731
        if box(IN) == 0:
            continue
        n0 = box(I0)
        if n0 > 0 and box(I1) < min_kept * n0:
            keep[k] = False
    return objs[keep]


def _fallback_degrade(img, kind, rng):
    """Used only until train/degrade.py exists (mock testing)."""
    if kind == "clean":
        return img
    out = img.astype(np.float32)
    if kind == "video":
        f = rng.uniform(0.45, 0.8)
        h, w = img.shape
        out = cv2.resize(cv2.resize(out, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA),
                         (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 0.9))
        out += rng.normal(0, rng.uniform(3, 12), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    q = int(rng.integers(35, 90))
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)


def photometric(img, rng):
    """Brightness / contrast / gamma jitter that keeps ink dark and paper light."""
    if rng.random() < 0.2:
        return img
    x = np.arange(256, dtype=np.float32) / 255.0
    g = math.exp(rng.uniform(-0.35, 0.35))
    lo, hi = rng.uniform(0.0, 0.25), rng.uniform(0.8, 1.0)        # ink level, paper level
    lut = np.clip((lo + (hi - lo) * x ** g) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


# ----------------------------------------------------------------------------
# the dataset

class ReaderDataset(Dataset):
    """Random crops for training (train=True) or whole systems for validation
    (train=False: deterministic degradation seeded by index, no jitter)."""

    def __init__(self, root, train=True, crop=(448, 768), scale_jitter=0.08, mix=(0.6, 0.2, 0.2),
                 shift=6, seed=0, limit=None, degrade=True, rare_p=0.35, freq_sample=1500,
                 dynamic=False, virtual_len=1_000_000, refresh_s=300, items=None, exclude=None, cls_w=None):
        """dynamic=True (training while the generator still writes): every
        worker re-lists `root` every refresh_s seconds and samples uniformly
        from the current listing; __len__ is virtual_len. items: explicit list
        of sample stems instead of listing root; exclude: stem names (e.g. a
        validation holdout) never used."""
        self.root = Path(root)
        self.exclude = {Path(e).name for e in (exclude or ())}
        self.items = [Path(p) for p in items] if items is not None else self._list()
        if limit:
            self.items = self.items[:limit]
        self.limit, self.dynamic, self.virtual_len, self.refresh_s = limit, dynamic, virtual_len, refresh_s
        self._listed = time.time()
        self.train, self.crop, self.jitter, self.mix = train, crop, scale_jitter, mix
        self.shift, self.seed, self.degrade = shift, seed, degrade
        self.epoch = 0
        # class-balanced crops: with probability rare_p a crop is centred on an
        # object drawn with weight 1/sqrt(class frequency) (frequencies from a sample)
        self.rare_p = rare_p if train else 0.0
        self.cls_w = np.ones(N_CLASSES, np.float64)
        if cls_w is not None:
            self.cls_w = np.asarray(cls_w, np.float64)
        elif self.rare_p > 0 and self.items:
            cnt = np.zeros(N_CLASSES)
            r = random.Random(seed)
            for st in r.sample(self.items, min(freq_sample, len(self.items))):
                try:
                    with open(str(st) + ".json", encoding="utf-8") as f:
                        o = parse_objects(json.load(f))
                    np.add.at(cnt, o[:, 0].astype(int), 1)
                except Exception:
                    pass
            self.cls_freq = cnt
            self.cls_w = 1.0 / np.sqrt(np.maximum(cnt, 1.0))

    def _list(self):
        return [p for p in list_samples(self.root) if p.name not in self.exclude]

    def __len__(self):
        return self.virtual_len if self.dynamic else len(self.items)

    def set_epoch(self, e):
        self.epoch = e

    def _rng(self, i):
        if self.train:
            return np.random.default_rng((self.seed, self.epoch, i, random.getrandbits(32)))
        return np.random.default_rng((self.seed, 12345, i))

    def _pick(self, i, rng):
        if not self.dynamic:
            return self.items[i]
        if time.time() - self._listed > self.refresh_s:
            items = self._list()
            if self.limit:
                items = items[:self.limit]
            if items:
                self.items = items
            self._listed = time.time()
        return self.items[int(rng.integers(len(self.items)))]

    n_errors = 0

    def multi(self, i, n):
        """n training crops from ONE loaded system (amortizes PNG decode and
        json parsing); each crop has its own window and degradation."""
        assert self.train
        rng = self._rng(i)
        for attempt in range(8):
            stem = self._pick(i, rng)
            try:
                img, m16, js = load_sample(stem)
                if img is None:
                    raise IOError(f"unreadable {stem}")
                objs = parse_objects(js)
                src_il = interline_of(js)
                return [self._train_item(img, m16, js, objs, src_il, r) for r in rng.spawn(n)]
            except Exception as e:
                if not self.dynamic or attempt == 7:
                    raise
                ReaderDataset.n_errors += 1
                if ReaderDataset.n_errors <= 20:
                    print(f"reader_data: skipped {stem}: {type(e).__name__}: {e}",
                          file=sys.stderr, flush=True)

    def __getitem__(self, i):
        rng = self._rng(i)
        for attempt in range(8):
            stem = self._pick(i, rng)
            try:
                img, m16, js = load_sample(stem)
                if img is None:
                    raise IOError(f"unreadable {stem}")
                objs = parse_objects(js)
                src_il = interline_of(js)
                if self.train:
                    return self._train_item(img, m16, js, objs, src_il, rng)
                return self._val_item(img, m16, objs, src_il, rng, i)
            except Exception as e:
                # training: a file still being written or an odd sample must not
                # stop the run; take another one (validation is a fixed set: raise)
                if not self.train or not self.dynamic or attempt == 7:
                    raise
                ReaderDataset.n_errors += 1
                if ReaderDataset.n_errors <= 20:
                    print(f"reader_data: skipped {stem}: {type(e).__name__}: {e}",
                          file=sys.stderr, flush=True)

    # -- validation: the whole system, like inference
    def _val_item(self, img, m16, objs, src_il, rng, i):
        kind = "clean"
        if self.degrade:
            img0 = img
            img, m16, kind, noise = degrade_crop(img, m16, rng, self.mix)
            objs = drop_erased(objs, img0, img, noise)
        s = NET_INTERLINE / src_il
        small = resize_to(img, s)
        hn, wn = small.shape
        sx, sy = wn / img.shape[1], hn / img.shape[0]
        mk = resize_mask(m16, s, (hn, wn))
        o = objs.copy()
        o[:, 1] *= sx
        o[:, 2] *= sy
        o[:, 3] *= sx
        o[:, 4] *= sy
        return {"img": small, "mask": mk, "objs": o, "scale": (sx, sy), "kind": kind,
                "src_shape": img.shape, "idx": i}

    # -- training: random crop
    def _train_item(self, img, m16, js, objs, src_il, rng):
        ch, cw = self.crop
        s = NET_INTERLINE / src_il * (1.0 + rng.uniform(-self.jitter, self.jitter))
        H, W = img.shape
        # crop window in source pixels (with a margin so resize borders are clean)
        sh, sw = int(math.ceil(ch / s)) + 4, int(math.ceil(cw / s)) + 4
        x0 = int(rng.integers(0, max(1, W - sw + 1)))
        if len(objs) and rng.random() < self.rare_p:          # centre on a (rare) object
            w = self.cls_w[objs[:, 0].astype(int)]
            k = int(rng.choice(len(objs), p=w / w.sum()))
            cx = objs[k, 1] + rng.uniform(-0.35, 0.35) * sw
            x0 = int(np.clip(cx - sw / 2, 0, max(0, W - sw)))
        if H <= sh:
            y0 = 0
        else:
            rows = staff_rows(js, img.shape)
            if rows and rng.random() < 0.85:          # centre on a random staff
                t, b = rows[int(rng.integers(len(rows)))]
                cy = (t + b) / 2 + rng.normal(0, 2 * src_il)
                y0 = int(np.clip(cy - sh / 2, 0, H - sh))
            else:
                y0 = int(rng.integers(0, H - sh + 1))
        crop = img[y0:y0 + sh, x0:x0 + sw]
        mcrop = m16[y0:y0 + sh, x0:x0 + sw]
        kind = "clean"
        if self.degrade:
            crop0 = crop
            crop, mcrop, kind, noise = degrade_crop(crop, mcrop, rng, self.mix)
            objs = drop_erased(objs, crop0, crop, noise, x0, y0)
        crop = photometric(crop, rng)
        small = resize_to(crop, s)
        hn, wn = small.shape
        sx, sy = wn / crop.shape[1], hn / crop.shape[0]
        mk = resize_mask(mcrop, s, (hn, wn))
        # place into the fixed crop canvas with a small random vertical shift
        dy = int(rng.integers(-self.shift, self.shift + 1)) if self.shift else 0
        oy = max(0, (ch - hn) // 2) + dy if hn < ch else dy
        out = np.full((ch, cw), 255, np.uint8)
        mout = np.zeros((ch, cw), np.uint16)
        ys, yd = max(0, -oy), max(0, oy)
        n_h = min(hn - ys, ch - yd)
        n_w = min(wn, cw)
        if n_h > 0:
            out[yd:yd + n_h, :n_w] = small[ys:ys + n_h, :n_w]
            mout[yd:yd + n_h, :n_w] = mk[ys:ys + n_h, :n_w]
        o = objs.copy()
        if len(o):
            o[:, 1] = (o[:, 1] - x0) * sx
            o[:, 2] = (o[:, 2] - y0) * sy + (yd - ys)
            o[:, 3] *= sx
            o[:, 4] *= sy
            inside = (o[:, 1] >= 0) & (o[:, 1] < n_w) & (o[:, 2] >= yd) & (o[:, 2] < yd + max(n_h, 0))
            o = o[inside]
        return {"img": out, "mask": mout, "objs": o, "kind": kind}


def collate_np(batch):
    """Training items -> numpy batch: img uint8 (B, 1, H, W), mask int16
    (B, H, W) holding the uint16 bits, objs float32 (B, n, 5), valid (B, n)."""
    B = len(batch)
    imgs = np.stack([b["img"] for b in batch])[:, None]
    masks = np.stack([b["mask"].view(np.int16) for b in batch])
    n = min(MAX_OBJS, max([len(b["objs"]) for b in batch] + [1]))
    objs = np.zeros((B, n, 5), np.float32)
    valid = np.zeros((B, n), bool)
    for i, b in enumerate(batch):
        o = b["objs"][:n]
        objs[i, :len(o)] = o
        valid[i, :len(o)] = True
    return {"img": imgs, "mask": masks, "objs": objs, "valid": valid,
            "kind": [b["kind"] for b in batch]}


def batch_to_torch(b):
    return {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v) for k, v in b.items()}


def collate_train(batch):
    return batch_to_torch(collate_np(batch))


def collate_val(batch):
    return batch          # whole systems of different sizes: one at a time


# ----------------------------------------------------------------------------
# torch-free worker processes

class _light_spawn:
    """Context for starting spawn-children that must not import torch: the
    children get S2S_NO_TORCH=1 and do not re-import the parent's __main__
    script (multiprocessing re-runs it via __main__.__file__ otherwise, and
    train_reader.py imports torch)."""

    # OpenBLAS reserves a buffer per thread at numpy import: ~600 MB of commit
    # per process on a 20-thread CPU; the workers do no BLAS work.
    ENV = {"S2S_NO_TORCH": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1"}

    def __enter__(self):
        self.main = sys.modules["__main__"]
        self.file = getattr(self.main, "__file__", None)
        self.env = {k: os.environ.get(k) for k in self.ENV}
        if self.file is not None:
            del self.main.__file__
        os.environ.update(self.ENV)
        return self

    def __exit__(self, *exc):
        if self.file is not None:
            self.main.__file__ = self.file
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return False


def _feed_worker(ds_kwargs, bs, wid, q, stop, per_load=2):
    import queue as _queue
    import traceback
    try:
        cv2.setNumThreads(1)            # parallelism comes from the worker processes
        ds = ReaderDataset(**ds_kwargs)
        k = 0
        while not stop.is_set():
            items = []
            while len(items) < bs:
                idx = (wid * 1_000_003 + k * bs + len(items)) % max(1, len(ds))
                items += ds.multi(idx, min(per_load, bs - len(items)))
            b = collate_np(items)
            k += 1
            while not stop.is_set():
                try:
                    q.put(b, timeout=1.0)
                    break
                except _queue.Full:
                    pass
    except Exception:
        q.put({"error": f"worker {wid}: " + traceback.format_exc()})


class Feeder:
    """Endless stream of training batches (numpy -> torch in the parent) from
    `workers` torch-free processes, each building whole batches of `bs`
    random crops from ReaderDataset(**ds_kwargs)."""

    def __init__(self, ds_kwargs, bs, workers, prefetch=3, per_load=2):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(maxsize=max(2, workers * prefetch))
        self.stop = ctx.Event()
        self.procs = []
        with _light_spawn():
            for w in range(workers):
                p = ctx.Process(target=_feed_worker,
                                args=(ds_kwargs, bs, w, self.q, self.stop, per_load),
                                daemon=True, name=f"feed{w}")
                p.start()
                self.procs.append(p)

    def get(self, timeout=900):
        import queue as _queue
        t0 = time.time()
        while True:
            try:
                b = self.q.get(timeout=10)
                break
            except _queue.Empty:
                dead = [p.name for p in self.procs if not p.is_alive()]
                if len(dead) == len(self.procs) or time.time() - t0 > timeout:
                    raise RuntimeError(f"no batch from the data workers (dead: {dead})")
        if "error" in b:
            raise RuntimeError(b["error"])
        return batch_to_torch(b)

    def __iter__(self):
        while True:
            yield self.get()

    def close(self):
        self.stop.set()
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


_VAL_DS = None


def _val_init(ds_kwargs):
    global _VAL_DS
    _VAL_DS = ReaderDataset(**ds_kwargs)


def _val_get(i):
    return _VAL_DS[i]


def val_items(ds_kwargs, n, workers=2):
    """Yield [item] for the n validation systems in order, prepared by a
    short-lived pool of torch-free processes."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with _light_spawn():
        pool = ctx.Pool(workers, initializer=_val_init, initargs=(ds_kwargs,))
    try:
        for it in pool.imap(_val_get, range(n)):
            yield [it]
    finally:
        pool.terminate()
        pool.join()


# ----------------------------------------------------------------------------
# GPU-side targets

def to_input(img_u8_t):
    """uint8 tensor (B, 1, H, W), 0 ink -> float ink = 1 (same as net.to_input)."""
    return (255.0 - img_u8_t.float()) * (1.0 / 255.0)


def unpack_mask_t(m16, n=N_MASKS):
    """int16 tensor (B, H, W) holding uint16 bits -> float (B, n, H, W), in
    channels-last memory (like the net's outputs)."""
    m = m16.to(torch.int32) & 0xFFFF
    bits = torch.arange(n, device=m.device, dtype=torch.int32)
    return ((m[..., None] >> bits) & 1).float().permute(0, 3, 1, 2)


def sigma_cells(w, h, stride=2):
    """Gaussian sigma (in heat cells) tied to object size (net px)."""
    return (0.12 * torch.sqrt((w / stride).clamp(min=1) * (h / stride).clamp(min=1))).clamp(0.6, 3.0)


def build_targets(objs, valid, n_classes, hh, hw, stride=2, net_interline=NET_INTERLINE, R=9):
    """objs (B, N, 5) = cls, cx, cy, w, h (net px), valid (B, N) ->
    heat (B, K, hh, hw) CenterNet Gaussians (peak 1 at the centre cell),
    ind (B, N) flat cell index, reg (B, N, 4) = dx, dy, w/il, h/il, rmask (B, N)."""
    dev = objs.device
    B, N, _ = objs.shape
    heat = torch.zeros(B * hh * hw * n_classes, device=dev)      # NHWC buffer -> channels-last view
    cls = objs[..., 0].long().clamp(0, n_classes - 1)
    gx, gy = objs[..., 1] / stride, objs[..., 2] / stride
    ix, iy = gx.floor().long(), gy.floor().long()
    ok = valid & (ix >= 0) & (ix < hw) & (iy >= 0) & (iy < hh)
    sig = sigma_cells(objs[..., 3], objs[..., 4], stride)
    if ok.any():
        b_idx = torch.arange(B, device=dev).view(B, 1).expand(B, N)[ok]
        c, x, y, s = cls[ok], ix[ok], iy[ok], sig[ok]
        r = torch.arange(-R, R + 1, device=dev)
        dy_, dx_ = torch.meshgrid(r, r, indexing="ij")
        dx_, dy_ = dx_.reshape(1, -1), dy_.reshape(1, -1)
        g = torch.exp(-(dx_ ** 2 + dy_ ** 2) / (2 * s.view(-1, 1) ** 2))
        X, Y = x.view(-1, 1) + dx_, y.view(-1, 1) + dy_
        inb = (X >= 0) & (X < hw) & (Y >= 0) & (Y < hh) & (g > 1e-3)
        flat = ((b_idx.view(-1, 1) * hh + Y.clamp(0, hh - 1)) * hw + X.clamp(0, hw - 1)) * n_classes \
            + c.view(-1, 1)
        heat.scatter_reduce_(0, flat[inb], g[inb], reduce="amax")
    heat = heat.view(B, hh, hw, n_classes).permute(0, 3, 1, 2)
    ind = (iy.clamp(0, hh - 1) * hw + ix.clamp(0, hw - 1))
    reg = torch.stack([gx - ix, gy - iy, objs[..., 3] / net_interline, objs[..., 4] / net_interline], -1)
    return heat, ind, reg, ok
