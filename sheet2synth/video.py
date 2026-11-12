"""Turn a sheet-music video into a list of clean, normalized "chunks"
(one grand-staff system image each), in playing order."""
import cv2
import numpy as np

CANON_S = 20  # staff-line spacing (px) in normalized images
MARGIN_TOP = 8.5  # staff spaces above first staff
MARGIN_BOT = 6.5  # staff spaces below last staff


# ---------------------------------------------------------------- pixels
def clean_gray(bgr, S_hint=12):
    """Grayscale with coloured cursors / highlight boxes removed. Coloured
    note-sized blobs are kept (as black)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    col = ((hsv[..., 1] > 90) & (hsv[..., 2] > 60)).astype(np.uint8)
    if col.any():
        n, lab, st, _ = cv2.connectedComponentsWithStats(col, 8)
        S = max(6, S_hint)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            m = lab[y:y + h, x:x + w] == i
            notehead = (0.7 * S <= w <= 2.2 * S and 0.5 * S <= h <= 1.6 * S
                        and a >= 0.3 * S * S)
            gray[y:y + h, x:x + w][m] = 0 if notehead else 255
    return gray


def levels(gray):
    small = gray[::4, ::4]
    ink, paper = np.percentile(small, 2), np.percentile(small, 95)
    if paper - ink < 60:
        ink, paper = 0, 255
    return float(ink), float(paper)


def binarize(gray, lv=None):
    ink, paper = lv or levels(gray)
    t = min(max(ink + 0.72 * (paper - ink), 100), 215)
    return gray < t


def normalize(gray, lv=None):
    ink, paper = lv or levels(gray)
    g = (gray.astype(np.float32) - ink) * (255.0 / max(1.0, paper - ink))
    return np.clip(g, 0, 255).astype(np.uint8)


def _strip_staves(prof, h):
    lines = []
    for a, b in _runs(prof > 0.5):
        if b - a <= max(4, h // 150):
            lines.append((a + b - 1) / 2)
    out, i = [], 0
    while i + 4 < len(lines):
        g = np.diff(lines[i:i + 5])
        if g.min() > 3 and g.max() / g.min() < 1.35:
            out.append((lines[i], float(g.mean())))
            i += 5
        else:
            i += 1
    return out


class Dewarp:
    """Straightens wavy / tilted staff lines (filmed or scaled sheets)."""

    def __init__(self, dark):
        h, w = dark.shape
        sw = max(40, w // 24)
        cols = []
        for xs in range(0, w - sw + 1, sw):
            cols.append((xs + sw / 2, _strip_staves(dark[:, xs:xs + sw].mean(1), h)))
        self.maps = None
        if not cols:
            return
        ref_i = max(range(len(cols)), key=lambda i: len(cols[i][1]))
        ref = cols[ref_i][1]
        if not ref:
            return
        tracks = []
        for top, S in ref:
            pts = {ref_i: top}
            for direction in (-1, 1):
                y, i = top, ref_i + direction
                while 0 <= i < len(cols):
                    cand = [t for t, s2 in cols[i][1] if abs(t - y) < 0.45 * S and abs(s2 - S) < 0.15 * S]
                    if cand:
                        y = min(cand, key=lambda t: abs(t - y))
                        pts[i] = y
                    i += direction
            if len(pts) >= max(3, len(cols) // 3):
                xs = np.array([cols[i][0] for i in sorted(pts)])
                ys = np.array([pts[i] for i in sorted(pts)])
                deg = min(3, len(xs) - 1)
                keep = np.ones(len(xs), bool)
                for _ in range(3):
                    p = np.polyfit(xs[keep], ys[keep], deg)
                    res = np.abs(np.polyval(p, xs) - ys)
                    keep = res < max(0.25 * S, np.median(res) * 3)
                    if keep.sum() < deg + 2:
                        break
                xr = np.clip(np.arange(w), xs[keep].min(), xs[keep].max())
                fit = np.polyval(p, xr)
                tracks.append((float(np.median(ys)), fit - np.median(ys)))
        if not tracks:
            return
        amp = max(np.abs(d).max() for _, d in tracks)
        if amp < 0.6:
            return
        tracks.sort(key=lambda t: t[0])
        ys = np.array([t[0] for t in tracks])
        D = np.stack([t[1] for t in tracks])  # (n_staves, w)
        Y = np.arange(h, dtype=np.float32)
        dy = np.empty((h, w), np.float32)
        for x in range(w):
            dy[:, x] = np.interp(Y, ys, D[:, x])
        X, Yg = np.meshgrid(np.arange(w, dtype=np.float32), Y)
        self.maps = (X, Yg + dy)

    def apply(self, gray):
        if self.maps is None:
            return gray
        return cv2.remap(gray, self.maps[0], self.maps[1], cv2.INTER_LINEAR,
                         borderValue=255)


# ---------------------------------------------------------------- staves
def _runs(mask):
    """Start/end (exclusive) of True runs in a 1-D bool array."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def find_staves(dark):
    h, w = dark.shape
    thin = max(4, h // 150)
    d8 = dark.astype(np.uint8)
    L = max(40, w // 25)
    opened = cv2.morphologyEx(d8, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    # drop horizontal structures that are thick (panels, frame borders, beams)
    thick = cv2.morphologyEx(opened, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * thin)))
    thick = cv2.dilate(thick, np.ones((3, 1), np.uint8))
    opened = opened & (1 - thick)
    cnt = opened.sum(1).astype(np.float32)
    lines = []
    for a, b in _runs(cnt >= L):
        seg = cnt[a:b]
        for ca, cb in _runs(seg >= 0.75 * seg.max()):
            if cb - ca <= thin:
                lines.append(((a + ca + a + cb - 1) / 2, cb - ca, float(seg[ca:cb].max())))
    staves, used = [], set()
    ys = [l[0] for l in lines]
    for i in range(len(lines)):
        if i in used:
            continue
        found = None
        for j in range(i + 1, len(lines)):
            g = ys[j] - ys[i]
            if g < 3:
                continue
            if g > h / 8:
                break
            idx = [i, j]
            for k in (2, 3, 4):
                target = ys[i] + k * g
                c = [m for m in range(j + 1, len(lines))
                     if abs(ys[m] - target) <= max(1.5, 0.12 * g) and m not in used]
                if not c:
                    break
                idx.append(min(c, key=lambda m: abs(ys[m] - target)))
            if len(idx) == 5:
                strengths = [lines[m][2] for m in idx]
                if min(strengths) >= 0.5 * max(strengths):
                    found = idx
                    break
        if found:
            used.update(found)
            sy = [ys[m] for m in found]
            staves.append({"ys": sy, "top": sy[0], "bot": sy[4],
                           "S": float(np.mean(np.diff(sy))),
                           "lw": max(1, int(np.mean([lines[m][1] for m in found])))})
    for st in staves:  # horizontal extent from the staff lines themselves
        S = st["S"]
        x0s, x1s = [], []
        for y in st["ys"]:
            yi = int(round(y))
            row = dark[max(0, yi - 1): yi + 2].any(0)
            # bridge small gaps
            k = max(3, int(S))
            row = cv2.morphologyEx(row.astype(np.uint8)[None], cv2.MORPH_CLOSE,
                                   np.ones((1, k), np.uint8))[0].astype(bool)
            runs = _runs(row)
            if runs:
                a, b = max(runs, key=lambda r: r[1] - r[0])
                x0s.append(a)
                x1s.append(b)
        st["x0"], st["x1"] = int(np.median(x0s)), int(np.median(x1s))
    return [s for s in staves if s["x1"] - s["x0"] > 10 * s["S"]]


def group_systems(staves, per_system):
    systems, i = [], 0
    while i + per_system <= len(staves):
        grp = staves[i:i + per_system]
        S = np.mean([s["S"] for s in grp])
        ok = all(grp[k + 1]["top"] - grp[k]["bot"] < 14 * S for k in range(per_system - 1))
        if ok:
            systems.append(grp)
            i += per_system
        else:
            i += 1
    return systems


def _barrier_rows(dark, x0, x1, S):
    frac = dark[:, x0:x1].mean(1)
    bar = np.zeros(len(frac), bool)
    for a, b in _runs(frac > 0.3):
        if b - a >= max(4, 0.5 * S):
            bar[a:b] = True
    # pure dark frame borders
    return bar


# ---------------------------------------------------------------- canonical
class Layout:
    def __init__(self, n_staves, gaps):
        self.n = n_staves
        self.gaps = gaps  # inner gaps in staff spaces
        S = CANON_S
        self.tops = []
        y = MARGIN_TOP * S
        for k in range(n_staves):
            self.tops.append(y)
            y += 4 * S + (gaps[k] * S if k < n_staves - 1 else 0)
        self.h = int(round(y + MARGIN_BOT * S))


def _paper_span(norm, system, S):
    """Horizontal run of paper-coloured columns around the staves."""
    y0 = int(max(0, system[0]["top"] - 2 * S))
    y1 = int(min(norm.shape[0], system[-1]["bot"] + 2 * S))
    col = (norm[y0:y1] > 200).mean(0) > 0.4
    col = cv2.morphologyEx(col.astype(np.uint8)[None], cv2.MORPH_CLOSE,
                           np.ones((1, int(3 * S)), np.uint8))[0].astype(bool)
    cx = int(np.mean([(s["x0"] + s["x1"]) / 2 for s in system]))
    for a, b in _runs(col):
        if a <= cx < b:
            return a, b
    return 0, norm.shape[1]


def canonicalize(dark, norm, system, prev_sys, next_sys, layout):
    """Cut each staff's band out of the frame and paste it into the
    normalized layout. Returns uint8 grayscale (0 = ink, 255 = paper)."""
    S = np.mean([s["S"] for s in system])
    f = CANON_S / S
    pa, pb = _paper_span(norm, system, S)
    x0 = int(max(pa, min(s["x0"] for s in system) - 1.5 * S))
    x1 = int(min(pb, max(s["x1"] for s in system) + 0.5 * S))
    barrier = _barrier_rows(dark, x0, x1, S)
    W = int(round((x1 - x0) * f))
    out = np.full((layout.h, W), 255, np.uint8)
    n = len(system)
    for k, st in enumerate(system):
        if k == 0:
            up = st["top"] - MARGIN_TOP * S
            if prev_sys is not None:
                up = max(up, (prev_sys[-1]["bot"] + st["top"]) / 2)
        else:
            up = (system[k - 1]["bot"] + st["top"]) / 2
        if k == n - 1:
            lo = st["bot"] + MARGIN_BOT * S
            if next_sys is not None:
                lo = min(lo, (st["bot"] + next_sys[0]["top"]) / 2)
        else:
            lo = (st["bot"] + system[k + 1]["top"]) / 2
        # stop at keyboard / frame border
        t, b = int(st["top"]), int(st["bot"])
        for y in range(t - 1, int(max(0, up)) - 1, -1):
            if barrier[y]:
                up = y + 1
                break
        for y in range(b + 1, int(min(dark.shape[0], lo))):
            if barrier[y]:
                lo = y - 0.4 * S
                break
        up = int(max(0, np.ceil(up) - (1 if k else 0)))
        lo = int(min(dark.shape[0], lo + (1 if k < n - 1 else 0)))
        band = norm[up:lo, x0:x1]
        band = cv2.resize(band, (W, max(1, int(round((lo - up) * f)))),
                          interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        y_dst = int(round(layout.tops[k] - (st["top"] - up) * f))
        sy, dy = max(0, -y_dst), max(0, y_dst)
        hh = min(band.shape[0] - sy, layout.h - dy)
        if hh > 0:
            region = out[dy:dy + hh]
            np.minimum(region, band[sy:sy + hh], out=region)
    return out


# ---------------------------------------------------------------- compare
def _ink(img):
    return img < 160


def _ink_nl(img):
    """Ink without staff lines (they dominate any overlap measure)."""
    ink = _ink(img).astype(np.uint8)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (3 * CANON_S, 1)))
    return (ink & (1 - lines)).astype(bool)


def similarity(a, b):
    """Tolerant ink overlap of two canonical images (same height)."""
    w = min(a.shape[1], b.shape[1])
    if w < 10 or abs(a.shape[1] - b.shape[1]) > 0.15 * max(a.shape[1], b.shape[1]):
        return 0.0
    A, B = _ink_nl(a[:, :w]), _ink_nl(b[:, :w])
    k = np.ones((5, 5), np.uint8)
    dA = cv2.dilate(A.astype(np.uint8), k).astype(bool)
    dB = cv2.dilate(B.astype(np.uint8), k).astype(bool)
    tot = A.sum() + B.sum()
    if tot == 0:
        return 1.0
    return float(((A & dB).sum() + (B & dA).sum()) / tot)


def scroll_offset(a, b, min_frac=0.25):
    """If b is a horizontally scrolled continuation of a, return dx such that
    a[:, dx:] ~ b[:, :wa-dx]; else None."""
    A, B = _ink_nl(a).astype(np.float32), _ink_nl(b).astype(np.float32)
    pa, pb = A.sum(0), B.sum(0)
    pa, pb = pa - pa.mean(), pb - pb.mean()
    wa, wb = len(pa), len(pb)
    scores = []
    for dx in range(CANON_S, int(wa * (1 - min_frac)), 2):
        ov = min(wa - dx, wb)
        if ov < min_frac * min(wa, wb):
            break
        x, y = pa[dx:dx + ov], pb[:ov]
        den = np.linalg.norm(x) * np.linalg.norm(y)
        if den > 0:
            scores.append((float(x @ y / den), dx))
    scores.sort(reverse=True)
    for c, dx0 in scores[:4]:
        if c < 0.5:
            break
        for dx in range(max(CANON_S, dx0 - 2), dx0 + 3):
            ov = min(wa - dx, wb)
            if ov > 0 and _ink_nl(a[:, dx:dx + ov]).sum() > 20 * CANON_S and \
                    similarity(a[:, dx:dx + ov], b[:, :ov]) > 0.95:
                return dx
    return None


# ---------------------------------------------------------------- barlines
def barline_columns(img, layout):
    ink = _ink(img)
    S = CANON_S
    ok = np.ones(img.shape[1], bool)
    for t in layout.tops:
        seg = ink[int(t) + 1: int(t + 4 * S)]
        ok &= seg.mean(0) > 0.92
    cols = []
    for a, b in _runs(ok):
        if b - a <= 0.9 * S:
            cols.append((a, b))
    return cols


# ---------------------------------------------------------------- main
def iter_frames(path, step, start=0.0, end=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    every = max(1, int(round(step * fps)))
    i = 0
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        i = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    while True:
        if i % every == 0:
            ok, fr = cap.read()
            if not ok:
                break
            t = i / fps
            if end is not None and t > end:
                break
            yield t, fr
        else:
            if not cap.grab():
                break
        i += 1
    cap.release()


class Segment:
    def __init__(self, img, t, page):
        self.img = img
        self.col_time = np.full(img.shape[1], t, np.float32)
        self.page = page
        self.last_view = img

    def extend(self, new_cols, t, view):
        self.img = np.hstack([self.img, new_cols])
        self.col_time = np.concatenate([self.col_time, np.full(new_cols.shape[1], t, np.float32)])
        self.last_view = view


def extract(path, staves_per_system=2, step=0.5, start=0.0, end=None,
            keep_color=False, log=print):
    layout = None
    warp, warp_fail = None, False
    S_hint = 12
    prev_sig, stable, committed = None, 0, None
    segments, page = [], 0
    n_frames = 0
    for t, fr in iter_frames(path, step, start, end):
        n_frames += 1
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if keep_color else clean_gray(fr, S_hint)
        if warp is None or (warp_fail and n_frames % 10 == 0):
            warp = Dewarp(binarize(gray))
        gray = warp.apply(gray)
        lv = levels(gray)
        dark = binarize(gray, lv)
        norm = normalize(gray, lv)
        staves = find_staves(dark)
        warp_fail = not staves
        systems = group_systems(staves, staves_per_system)
        if not systems:
            prev_sig, stable = None, 0
            continue
        S_hint = int(np.mean([s["S"] for s in staves]))
        if layout is None:
            gaps = []
            for k in range(staves_per_system - 1):
                g = np.median([(sy[k + 1]["top"] - sy[k]["bot"]) / sy[k]["S"] for sy in systems])
                gaps.append(float(min(max(g, 4.0), 13.0)))
            layout = Layout(staves_per_system, gaps)
        imgs = []
        for j, sy in enumerate(systems):
            imgs.append(canonicalize(dark, norm, sy, systems[j - 1] if j else None,
                                     systems[j + 1] if j + 1 < len(systems) else None, layout))
        same = (prev_sig is not None and len(prev_sig) == len(imgs) and
                all(similarity(x, y) > 0.97 for x, y in zip(prev_sig, imgs)))
        shifted = (not same and prev_sig is not None and len(prev_sig) == len(imgs) and
                   all(scroll_offset(x, y) is not None for x, y in zip(prev_sig, imgs)))
        stable = stable + 1 if same else 0
        prev_sig = imgs
        # commit a frame once it is clean: identical to the previous sample
        # (page view) or an exact shift of it (scrolling view)
        if not (stable == 1 or shifted):
            continue
        t0 = t - step if stable == 1 else t
        if committed is not None and len(committed) == len(imgs) and \
                all(similarity(x, y) > 0.93 for x, y in zip(committed, imgs)):
            continue
        new_page = True
        for img in imgs:
            if committed is not None and not shifted and \
                    any(similarity(img, c) > 0.93 for c in committed):
                continue  # system already captured (page moved up by a system)
            if segments:
                last = segments[-1]
                dx = scroll_offset(last.last_view, img)
                if dx is not None:
                    ov = last.last_view.shape[1] - dx
                    if img.shape[1] > ov:
                        last.extend(img[:, ov:], t0, img)
                    else:
                        last.last_view = img
                    continue
            if new_page:
                page += 1
                new_page = False
            segments.append(Segment(img, t0, page))
        committed = imgs
    log(f"frames sampled: {n_frames}, segments: {len(segments)}")
    return segments, layout


def make_chunks(segments, layout, max_w_spaces=160, min_w_spaces=30):
    """Split long (scrolled) strips at barlines. Returns list of dicts."""
    chunks = []
    max_w = int(max_w_spaces * CANON_S)
    for si, seg in enumerate(segments):
        img = seg.img
        if img.shape[1] <= max_w:
            cuts = [0, img.shape[1]]
        else:
            bars = [b for _, b in barline_columns(img, layout)]
            cuts, last = [0], 0
            for i, b in enumerate(bars):
                nxt = bars[i + 1] if i + 1 < len(bars) else img.shape[1]
                if nxt - last > max_w and b - last > 4 * CANON_S:
                    cuts.append(b + 1)
                    last = b + 1
            cuts.append(img.shape[1])
        # never leave a sliver: merge a short tail into the previous piece
        while len(cuts) > 2 and cuts[-1] - cuts[-2] < min_w_spaces * CANON_S:
            del cuts[-2]
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a < 4 * CANON_S:
                continue
            chunks.append({"img": img[:, a:b], "t": float(seg.col_time[a]),
                           "page": seg.page, "segment": si})
    return chunks
