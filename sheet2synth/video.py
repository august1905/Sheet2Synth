"""Turn a sheet-music video into a list of clean, normalized "chunks"
(one grand-staff system image each), in playing order."""
import cv2
import numpy as np

CANON_S = 20  # staff-line spacing (px) in normalized images
MARGIN_TOP = 8.5  # staff spaces above first staff
MARGIN_BOT = 6.5  # staff spaces below last staff
# a system seen again (re-rendered, nudged a few px, its right edge cropped
# differently) scores 0.9+; different systems <= 0.5 (Sunny, Anomalie, Hugo)
SAME_SYSTEM = 0.85
# two samples of a still view: >= 0.95 even with a moving playback cursor (it is
# removed, leaving a gap); 0.97 never committed the cursor video's bars 16-18
SAME_VIEW = 0.94


def imwrite(path, img, params=None):
    """cv2.imwrite that works for any path. OpenCV's own file I/O uses the
    ANSI code page on Windows and silently writes nothing for names like
    "Gymnopédie" or emoji titles; encode in memory and write with Python."""
    ext = "." + str(path).rsplit(".", 1)[-1]
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        raise RuntimeError(f"could not encode image {path}")
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    return True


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
                # step from the last line with the mean gap so far: sub-pixel
                # jitter must not accumulate over four gaps (720p videos)
                gk = (ys[idx[-1]] - ys[i]) / (k - 1)
                target = ys[idx[-1]] + gk
                c = [m for m in range(j + 1, len(lines))
                     if abs(ys[m] - target) <= max(1.5, 0.12 * gk) and m not in used]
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
            # bridge small gaps (a removed playback cursor is up to ~1.5 spaces wide)
            k = max(3, int(2 * S))
            row = cv2.morphologyEx(row.astype(np.uint8)[None], cv2.MORPH_CLOSE,
                                   np.ones((1, k), np.uint8))[0].astype(bool)
            runs = _runs(row)
            if runs:
                a, b = max(runs, key=lambda r: r[1] - r[0])
                x0s.append(a)
                x1s.append(b)
        st["x0"], st["x1"] = (int(np.median(x0s)), int(np.median(x1s))) if x0s else (0, 0)
    out = []
    for s in staves:
        if s["x1"] - s["x0"] <= 10 * s["S"]:
            continue
        # a real staff sits on paper: between its lines there is little ink.
        # Video footage (stage lights, keyboards, stripes) is mostly "ink".
        t, b = int(np.ceil(s["top"])) + 1, int(s["bot"])
        band = dark[t:b, s["x0"]:s["x1"]]
        if band.size == 0:
            continue
        lines = np.zeros(band.shape[0], bool)
        for y in s["ys"]:
            lines[max(0, int(round(y)) - t - s["lw"]):int(round(y)) - t + s["lw"] + 1] = True
        gaps = band[~lines]
        if gaps.size == 0 or gaps.mean() <= 0.35:  # tiny staves: nothing to judge, keep
            out.append(s)
    return out


def group_systems(staves, per_system):
    systems, i = [], 0
    while i + per_system <= len(staves):
        grp = staves[i:i + per_system]
        Ss = [s["S"] for s in grp]
        S = np.mean(Ss)
        # staves of one system: same line spacing, stacked (no overlap), close
        ok = max(Ss) / min(Ss) < 1.3 and all(
            S < grp[k + 1]["top"] - grp[k]["bot"] < 14 * S for k in range(per_system - 1))
        if ok:
            systems.append(grp)
            i += per_system
        else:
            i += 1
    return systems


def _barrier_rows(dark, x0, x1, S, system=None):
    """Rows of a keyboard, footage or dark frame border (stops the staff bands).
    Dense runs touching the system's staves or lying between them are chords on
    ledger lines (music), never a barrier: cutting there erased whole bars."""
    frac = dark[:, x0:x1].mean(1)
    bar = np.zeros(len(frac), bool)
    top, bot = (system[0]["top"], system[-1]["bot"]) if system else (np.inf, -np.inf)
    for a, b in _runs(frac > 0.3):
        if b - a >= max(4, 0.5 * S) and not (a <= bot + 1 and b >= top - 1):
            bar[a:b] = True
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


GAP_TOL = 0.75   # staff spaces: a system whose staff gap differs more keeps its own


def system_layout(system, layout, own_layouts):
    """The layout a captured system is pasted into: the song's (from the first
    frame) when its inner staff gaps are within GAP_TOL of it, else one with
    its own gaps (reused for every system within GAP_TOL of it, so captures of
    one system share one geometry). Pasting at the song's gap cuts the bands
    at the system's midpoint and moves them together or apart: Hugo's
    Nocturne (gaps up to 10.5 spaces in a 6.5 layout) had its dynamics and
    hairpins pasted over the bass staff's notes."""
    S = float(np.mean([st["S"] for st in system]))
    own = [min(max((system[k + 1]["top"] - system[k]["bot"]) / S, 2.5), 16.0)
           for k in range(len(system) - 1)]
    if all(abs(a - b) <= GAP_TOL for a, b in zip(own, layout.gaps)):
        return layout
    for lay in own_layouts:
        if all(abs(a - b) <= GAP_TOL for a, b in zip(own, lay.gaps)):
            return lay
    lay = Layout(layout.n, own)
    own_layouts.append(lay)
    return lay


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
    if x1 - x0 < 10 * S:
        return None  # not a usable system (caller skips it)
    barrier = _barrier_rows(dark, x0, x1, S, system)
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
        if band.size == 0:
            return None  # degenerate staff band (caller skips the system)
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


def similarity(a, b, max_shift=16):
    """Tolerant ink overlap of two canonical images (same height). A crop that
    moved sideways by a few pixels (paper-span estimate changed) still counts."""
    s = _similarity(a, b)
    if s >= 0.97 or max_shift <= 0 or min(a.shape[1], b.shape[1]) < 4 * max_shift:
        return s
    if a.shape[1] != b.shape[1] and abs(a.shape[1] - b.shape[1]) <= 0.02 * a.shape[1]:
        # the page was re-rendered a touch wider/narrower: compare at one scale
        b = cv2.resize(b, (a.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)
        s = max(s, _similarity(a, b))
        if s >= 0.97:
            return s
    pa, pb = _ink_nl(a).sum(0).astype(np.float32), _ink_nl(b).sum(0).astype(np.float32)
    w = min(len(pa), len(pb)) - max_shift
    best, dx = -1.0, 0
    for d in range(-max_shift, max_shift + 1):
        x = pa[max(0, d):max(0, d) + w]
        y = pb[max(0, -d):max(0, -d) + w]
        c = float(x @ y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9)
        if c > best:
            best, dx = c, d
    if dx == 0:
        return s
    return max(s, _similarity(a[:, max(0, dx):], b[:, max(0, -dx):]))


def _similarity(a, b):
    w = min(a.shape[1], b.shape[1])
    if w < 10 or abs(a.shape[1] - b.shape[1]) > 0.15 * max(a.shape[1], b.shape[1])             or a.shape[0] != b.shape[0]:   # systems pasted at other staff gaps
        return 0.0
    A, B = _ink_nl(a[:, :w]), _ink_nl(b[:, :w])
    k = np.ones((5, 5), np.uint8)
    dA = cv2.dilate(A.astype(np.uint8), k).astype(bool)
    dB = cv2.dilate(B.astype(np.uint8), k).astype(bool)
    tot = A.sum() + B.sum()
    if tot == 0:
        return 1.0
    return float(((A & dB).sum() + (B & dA).sum()) / tot)


def settle(prev, imgs):
    """Two samples of one still view: a moving playback cursor (removed by
    clean_gray) leaves a gap in each at a different place; the ink of both
    fills it."""
    return [np.minimum(x, y) if x.shape == y.shape and _similarity(x, y) > SAME_VIEW else y
            for x, y in zip(prev, imgs)]


def seen(img, committed):
    """Is this system one of the systems captured last (re-rendered, nudged)?
    Regression: Anomalie's bars 15-17 came back 3 s later at 0.918 (the old
    threshold was 0.93) and went into the MIDI twice."""
    return any(similarity(img, c) > SAME_SYSTEM for c in committed)


def overlap(prev, imgs):
    """How many leading systems of a new view continue the previous view (its
    last k systems, in order: the page moved up by some systems). Only those are
    already captured: a system that merely looks like an earlier one (a chorus
    written out again on the next page) is new music."""
    for k in range(min(len(prev), len(imgs)), 0, -1):
        if all(seen(imgs[i], [prev[len(prev) - k + i]]) for i in range(k)):
            return k
    return 0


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
def barline_columns(img, tops):
    """Columns where a barline crosses every staff (tops: the staff tops, or
    a Layout)."""
    tops = getattr(tops, "tops", tops)
    ink = _ink(img)
    S = CANON_S
    ok = np.ones(img.shape[1], bool)
    for t in tops:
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
    def __init__(self, img, t, page, visible=None, layout=None):
        self.img = img
        self.col_time = np.full(img.shape[1], t, np.float32)
        self.page = page
        self.last_view = img
        self.visible = visible  # [True, False]: only the top staff was on screen
        self.layout = layout    # its staff geometry (None: the song's layout)

    def extend(self, new_cols, t, view):
        self.img = np.hstack([self.img, new_cols])
        self.col_time = np.concatenate([self.col_time, np.full(new_cols.shape[1], t, np.float32)])
        self.last_view = view


def duration(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return n / fps


def grab_frame(path, t):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


def extract(path, staves_per_system=2, step=0.5, start=0.0, end=None,
            keep_color=False, log=print, progress=None, check=None):
    span = max(1e-3, (end if end is not None else duration(path)) - start)
    layout = None
    warp, warp_fail = None, False
    S_hint = 12
    prev_sig, stable, committed = None, 0, None
    segments, page = [], 0
    n_frames = skipped = 0
    partials, part_prev = [], None   # grand staff cut by the frame edge (see _edge_staff)
    own_layouts = []                 # systems pasted at their own staff gaps (system_layout)
    for t, fr in iter_frames(path, step, start, end):
        n_frames += 1
        if check:
            check()
        if progress:
            progress(min(1.0, (t - start) / span))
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
            edge = _edge_staff(staves, dark.shape) if staves_per_system == 2 and not segments else None
            if edge:  # (only before the first whole system: a title page cutting it off)
                st, k = edge
                crop = norm[max(0, int(st["top"] - 3 * st["S"])):int(st["bot"] + 3 * st["S"]), st["x0"]:st["x1"]]
                still = (part_prev is not None and part_prev.shape == crop.shape
                         and _similarity(part_prev, crop) > SAME_VIEW)
                known = any(p[5].shape == crop.shape and _similarity(p[5], crop) > SAME_SYSTEM
                            for p in partials)
                if still and not known:
                    partials.append((t - step, dark.copy(), norm.copy(), st, k, crop))
                part_prev = crop
            continue
        S_hint = int(np.mean([s["S"] for s in staves]))
        if layout is None:
            gaps = []
            for k in range(staves_per_system - 1):
                g = np.median([(sy[k + 1]["top"] - sy[k]["bot"]) / sy[k]["S"] for sy in systems])
                gaps.append(float(min(max(g, 4.0), 13.0)))
            layout = Layout(staves_per_system, gaps)
        imgs, src = [], []
        for j, sy in enumerate(systems):
            lay = system_layout(sy, layout, own_layouts)
            nb = (systems[j - 1] if j else None, systems[j + 1] if j + 1 < len(systems) else None)
            img = canonicalize(dark, norm, sy, nb[0], nb[1], lay)
            if img is not None:
                imgs.append(img)
                src.append((sy, nb, lay))
            else:
                skipped += 1
        if not imgs:
            prev_sig, stable = None, 0
            continue
        same = (prev_sig is not None and len(prev_sig) == len(imgs) and
                all(similarity(x, y) > SAME_VIEW for x, y in zip(prev_sig, imgs)))
        shifted = (not same and prev_sig is not None and len(prev_sig) == len(imgs) and
                   all(scroll_offset(x, y) is not None for x, y in zip(prev_sig, imgs)))
        stable = stable + 1 if same else 0
        if stable == 1:
            imgs = settle(prev_sig, imgs)
        prev_sig = imgs
        # commit a frame once it is clean: identical to the previous sample
        # (page view) or an exact shift of it (scrolling view)
        if not (stable == 1 or shifted):
            continue
        t0 = t - step if stable == 1 else t
        if committed is not None and len(committed) == len(imgs) and \
                all(seen(x, [y]) for x, y in zip(committed, imgs)):
            continue
        new_page = True
        skip = overlap(committed, imgs) if committed is not None and not shifted else 0
        for img, (sy, nb, lay) in zip(imgs[skip:], src[skip:]):  # (the first `skip` continue the previous view)
            if segments:
                last = segments[-1]
                seg_lay = last.layout or layout
                if lay is not seg_lay:
                    # a scrolled strip keeps the geometry it started with
                    again = canonicalize(dark, norm, sy, nb[0], nb[1], seg_lay)
                    if again is not None and scroll_offset(last.last_view, again) is not None:
                        img, lay = again, seg_lay
                dx = scroll_offset(last.last_view, img) if img.shape[0] == last.img.shape[0] else None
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
            segments.append(Segment(img, t0, page, layout=None if lay is layout else lay))
        committed = imgs
    if partials and layout is not None:
        segments = _partial_segments(partials, layout, segments) + segments
    log(f"frames sampled: {n_frames}, segments: {len(segments)}"
        + (f", {skipped} unusable staff detections skipped" if skipped else ""))
    return segments, layout


def _edge_staff(staves, shape):
    """A lone wide staff whose grand-staff partner would lie beyond the frame
    edge (Anomalie: the title page shows the first system's treble staff, its
    bass staff is below the frame). Returns (staff, its index 0/1) or None."""
    if len(staves) != 1:
        return None
    st = staves[0]
    h, w = shape
    if st["x1"] - st["x0"] < 0.5 * w:
        return None
    below, above = h - st["bot"] < 8 * st["S"], st["top"] < 8 * st["S"]
    if below == above:
        return None
    return st, (0 if below else 1)


def _partial_segments(partials, layout, segments):
    """Segments for the cut-off systems: the visible staff in its place, the
    other staff left blank. One that turns up later as a whole system is not
    new music and is dropped."""
    out = []
    S_c = CANON_S
    mid = int(round((layout.tops[0] + 4 * S_c + layout.tops[1]) / 2))
    one = Layout(1, [])
    for t, dark, norm, st, k, _ in partials:
        part = canonicalize(dark, norm, [st], None, None, one)   # the staff alone
        if part is None:
            continue
        img = np.full((layout.h, part.shape[1]), 255, np.uint8)
        dy = int(round(layout.tops[k] - one.tops[0]))
        for r in range(part.shape[0]):
            y = r + dy
            if 0 <= y < layout.h and (y < mid if k == 0 else y >= mid):
                img[y] = part[r]
        # barlines ran on to the cut-off staff: trim them to the visible one, or
        # Audiveris doesn't take them for barlines (Anomalie: 5 bars read as 1)
        top, bot = int(layout.tops[k]), int(layout.tops[k] + 4 * S_c)
        bars = (img[top + 1:bot] < 160).mean(0) > 0.92
        bars = np.convolve(bars.astype(int), [1, 1, 1], "same") > 0
        if k == 0:
            img[bot + 3:, bars] = 255
        else:
            img[:max(0, top - 2), bars] = 255
        rows = slice(0, mid) if k == 0 else slice(mid, None)
        if any(abs(sg.img.shape[1] - img.shape[1]) <= 0.15 * img.shape[1] and
               similarity(img[rows], sg.img[rows][:, :sg.img.shape[1]]) > SAME_SYSTEM
               for sg in segments[:4]):
            continue
        out.append(Segment(img, t, 0, visible=[k == 0, k == 1]))
    return out


def make_chunks(segments, layout, max_w_spaces=160, min_w_spaces=30):
    """Split long (scrolled) strips at barlines. Returns list of dicts."""
    chunks = []
    max_w = int(max_w_spaces * CANON_S)
    for si, seg in enumerate(segments):
        img = seg.img
        if img.shape[1] <= max_w:
            cuts = [0, img.shape[1]]
        else:
            bars = [b for _, b in barline_columns(img, seg.layout or layout)]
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
                           "page": seg.page, "segment": si, "visible": seg.visible,
                           "tops": list((seg.layout or layout).tops)})
    return chunks
