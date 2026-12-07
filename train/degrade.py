"""On-the-fly degradations of a clean 20 px/space system image. Geometry is
unchanged (every resampling returns to the same pixel grid), so the masks and
ground truth of the clean sample stay valid.

    out, noise = degrade(img, rng, kind, mask=None)

kind: "video" (YouTube sheet-music frame: rendered at the video's native
staff spacing, codec blocks, blur, cursor lines and highlight boxes the app
leaves, paper tint/texture, then the app's level normalization), "scan"
(printed and scanned page: ink spread or thinning, bleed, broken staff lines,
speckle, uneven light, small warp, binarization), "clean" (unchanged).
rng: numpy Generator. noise: bool array of pixels changed by synthetic
cursors / highlight boxes / erasures (mask bit "cursor_or_noise").
"""
import cv2
import numpy as np

import taxonomy as T

KINDS = ("video", "scan", "clean")


def _lowfreq(h, w, rng, cell, amp):
    gh, gw = max(2, h // cell + 2), max(2, w // cell + 2)
    g = rng.normal(0, 1, (gh, gw)).astype(np.float32)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) * amp


def paper(h, w, rng, textured=None):
    base = rng.uniform(228, 255) if rng.random() < 0.6 else 255.0
    p = np.full((h, w), base, np.float32)
    if rng.random() < 0.5:
        p += _lowfreq(h, w, rng, int(rng.integers(80, 400)), rng.uniform(1, 8))
    if textured or (textured is None and rng.random() < 0.25):
        t = rng.normal(0, rng.uniform(3, 9), (h, w)).astype(np.float32)
        t = cv2.GaussianBlur(t, (0, 0), rng.uniform(0.6, 1.6))
        p += t
    return p


def compose(img, rng, textured=None, ink=None):
    a = 1.0 - img.astype(np.float32) / 255.0           # ink coverage
    h, w = img.shape
    p = paper(h, w, rng, textured)
    ink = rng.uniform(0, 60) if ink is None else ink
    return p * (1 - a) + ink * a


def _gamma(x, rng, lo=0.75, hi=1.35):
    g = rng.uniform(lo, hi)
    return 255.0 * np.power(np.clip(x, 0, 255) / 255.0, g)


def app_levels(x):
    """The app's normalization (video.levels + video.normalize)."""
    x = np.clip(x, 0, 255).astype(np.uint8)
    small = x[::4, ::4]
    ink, pap = np.percentile(small, 2), np.percentile(small, 95)
    if pap - ink < 60:
        ink, pap = 0, 255
    g = (x.astype(np.float32) - ink) * (255.0 / max(1.0, pap - ink))
    return np.clip(g, 0, 255)


def _staff_rows(h, rng):
    return 0, h


# ---------------------------------------------------------------- overlays
def cursor_line(x, rng, noise, S=20.0):
    h, w = x.shape
    c = int(rng.integers(0, w))
    wd = int(rng.integers(1, 6))
    val = rng.uniform(60, 200)
    alpha = rng.uniform(0.4, 1.0)
    y0, y1 = 0, h
    if rng.random() < 0.4:      # only over part of the height
        y0 = int(rng.integers(0, h // 3))
        y1 = int(rng.integers(2 * h // 3, h + 1))
    sl = np.s_[y0:y1, max(0, c - wd // 2):min(w, c - wd // 2 + wd)]
    x[sl] = x[sl] * (1 - alpha) + val * alpha
    noise[sl] = True
    if rng.random() < 0.4:      # arrow head on top
        tri = np.array([[c - 6, y0], [c + 6, y0], [c, y0 + 14]], np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(m, tri, 1)
        x[m > 0] = val * 0.6
        noise[m > 0] = True


def removed_cursor(x, rng, noise, S=20.0):
    """White strip where the app removed a coloured cursor (clean_gray),
    sometimes with faint grey edges."""
    h, w = x.shape
    wd = int(rng.uniform(0.2, 1.5) * S)
    c = int(rng.integers(0, max(1, w - wd)))
    x[:, c:c + wd] = rng.uniform(245, 255)
    noise[:, c:c + wd] = True
    if rng.random() < 0.6:
        v = rng.uniform(150, 235)
        for e in (c - 1, c + wd):
            if 0 <= e < w:
                x[:, e] = np.minimum(x[:, e], v)
                noise[:, e] = True


def highlight_box(x, rng, noise, S=20.0):
    """Translucent grey box over a note column (the app's highlight), or a
    coloured one the app turned to paper (eats light anti-aliased ink)."""
    h, w = x.shape
    bw = int(rng.uniform(0.8, 4.0) * S)
    c = int(rng.integers(0, max(1, w - bw)))
    if rng.random() < 0.6:
        y0, y1 = 0, h
    else:
        y0 = int(rng.integers(0, h // 2))
        y1 = int(min(h, y0 + rng.uniform(6, 14) * S))
    sl = np.s_[y0:y1, c:c + bw]
    reg = x[sl]
    if rng.random() < 0.65:
        g = rng.uniform(195, 238)
        alpha = rng.uniform(0.5, 1.0)
        reg = np.minimum(reg, reg * (1 - alpha) + g * alpha) if rng.random() < 0.5 else reg * (g / 255.0)
    else:
        t = rng.uniform(90, 170)
        reg = np.where(reg > t, 255.0, reg)
    x[sl] = reg
    noise[sl] = True


# ---------------------------------------------------------------- codec
def jpeg(x, q, offset=(0, 0)):
    u8 = np.clip(x, 0, 255).astype(np.uint8)
    oy, ox = offset
    if oy or ox:
        u8 = np.pad(u8, ((oy, 0), (ox, 0)), mode="edge")
    ok, buf = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    return out[oy:, ox:]


def native_spacing(rng, kind):
    if kind == "video":
        r = rng.random()
        if r < 0.45:
            return rng.uniform(9, 13)
        if r < 0.8:
            return rng.uniform(13, 17)
        return rng.uniform(17, 24)
    return rng.uniform(13, 24)


def resample(x, rng, s_native, codec_q=None, blur=0.0, noise_sd=0.0):
    h, w = x.shape
    f = s_native / 20.0
    sw, sh = max(8, int(round(w * f))), max(8, int(round(h * f)))
    small = cv2.resize(np.clip(x, 0, 255).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    if blur > 0:
        small = cv2.GaussianBlur(small, (0, 0), blur)
    if noise_sd > 0:
        small = small + rng.normal(0, noise_sd, small.shape).astype(np.float32)
    if codec_q is not None:
        small = jpeg(small, codec_q)
        if rng.random() < 0.4:     # a second grid (16x16 macroblock / re-encode look)
            small = jpeg(small, min(95, codec_q + rng.integers(0, 25)),
                         (int(rng.integers(1, 8)), int(rng.integers(1, 8))))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


# ---------------------------------------------------------------- kinds
def video(img, rng, mask=None):
    h, w = img.shape
    noise = np.zeros((h, w), bool)
    x = compose(img, rng)
    for _ in range(rng.choice([0, 0, 1, 1, 2])):
        rng.choice([cursor_line, cursor_line, removed_cursor, highlight_box, highlight_box])(x, rng, noise)
    s = native_spacing(rng, "video")
    q = int(rng.choice([rng.integers(18, 40), rng.integers(35, 70), rng.integers(60, 92)]))
    blur = rng.choice([0.0, rng.uniform(0.2, 0.8)])
    x = resample(x, rng, s, codec_q=q, blur=blur, noise_sd=rng.choice([0.0, rng.uniform(0.5, 3)]))
    if rng.random() < 0.5:
        x = _gamma(x, rng, 0.8, 1.25)
    if rng.random() < 0.85:
        x = app_levels(x)
    return np.clip(x, 0, 255).astype(np.uint8), noise


def scan(img, rng, mask=None):
    h, w = img.shape
    noise = np.zeros((h, w), bool)
    ink = (255 - img).astype(np.float32)
    r = rng.random()
    if r < 0.4:      # ink spread (bold print, Ballade)
        k = int(rng.choice([2, 2, 3]))
        ink = np.maximum(ink, cv2.dilate(ink, np.ones((k, k), np.uint8)) * rng.uniform(0.6, 1.0))
    elif r < 0.65:   # thin / light print
        ink = np.maximum(cv2.erode(ink, np.ones((2, 2), np.uint8)), ink * rng.uniform(0.5, 0.8))
    if rng.random() < 0.5:   # bleed: blur then re-sharpen through a soft threshold
        b = cv2.GaussianBlur(ink, (0, 0), rng.uniform(0.5, 1.3))
        t, k = rng.uniform(70, 140), rng.uniform(0.03, 0.08)
        ink = 255.0 / (1.0 + np.exp(-k * (b - t)))
    x = 255.0 - np.clip(ink, 0, 255)
    # broken staff lines (only pixels that are nothing but staff line)
    if mask is not None and rng.random() < 0.6:
        only = mask == (1 << T.MASK_BITS["staff_line"])
        ys, xs = np.nonzero(only)
        if len(ys):
            for _ in range(int(rng.integers(5, 60))):
                i = int(rng.integers(len(ys)))
                L = int(rng.integers(2, 25))
                sl = np.s_[max(0, ys[i] - 2):ys[i] + 3, xs[i]:xs[i] + L]
                x[sl] = np.where(only[sl], np.maximum(x[sl], rng.uniform(150, 255)), x[sl])
    # compose with paper and uneven light
    a = 1.0 - x / 255.0
    p = paper(h, w, rng, textured=rng.random() < 0.4)
    p += _lowfreq(h, w, rng, int(rng.integers(150, 600)), rng.uniform(0, 14))
    x = p * (1 - a) + rng.uniform(0, 70) * a
    # speckle
    if rng.random() < 0.7:
        n = int(rng.integers(20, 400))
        ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
        rad = rng.choice([1, 1, 1, 2], n)
        for y, xx, rr in zip(ys, xs, rad):
            cv2.circle(x, (int(xx), int(y)), int(rr), float(rng.uniform(40, 160)), -1)
            noise[max(0, y - rr):y + rr + 1, max(0, xx - rr):xx + rr + 1] = True
    if rng.random() < 0.3:   # white holes in ink
        n = int(rng.integers(20, 300))
        ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
        x[ys, xs] = np.maximum(x[ys, xs], rng.uniform(120, 230, n))
    # small warp (<= 0.3 px)
    if rng.random() < 0.6:
        amp = rng.uniform(0.1, 0.3)
        dx = _lowfreq(h, w, rng, 120, amp)
        dy = _lowfreq(h, w, rng, 120, amp)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        x = cv2.remap(x.astype(np.float32), gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # scan resolution + mild compression
    x = resample(x, rng, native_spacing(rng, "scan"),
                 codec_q=int(rng.integers(55, 96)) if rng.random() < 0.6 else None,
                 blur=rng.choice([0.0, rng.uniform(0.2, 0.6)]), noise_sd=rng.uniform(0, 4))
    if rng.random() < 0.35:   # binarized scan
        t = rng.uniform(140, 200)
        x = np.where(x < t, rng.uniform(0, 40), 255.0)
        if rng.random() < 0.5:
            x = cv2.GaussianBlur(x.astype(np.float32), (0, 0), rng.uniform(0.3, 0.7))
    if rng.random() < 0.5:
        x = _gamma(x, rng, 0.8, 1.3)
    if rng.random() < 0.85:
        x = app_levels(x)
    return np.clip(x, 0, 255).astype(np.uint8), noise


def clean(img, rng, mask=None):
    return img.copy(), np.zeros(img.shape, bool)


def degrade(img, rng, kind, mask=None):
    return {"video": video, "scan": scan, "clean": clean}[kind](img, rng, mask)


def random_kind(rng, p=(0.65, 0.25, 0.10)):
    return KINDS[int(rng.choice(3, p=p))]


def apply_noise_bit(mask, noise):
    m = mask.copy()
    m[noise] |= np.uint16(1 << T.MASK_BITS["cursor_or_noise"])
    return m
