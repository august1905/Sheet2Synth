"""Staff geometry of a chunk image (one system), measured exactly.

A chunk is one system of the app's canonical layout (sheet2synth.video:
interline CANON_S = 20 px, the first staff's top line MARGIN_TOP = 8.5
interlines below the image top). The layout is only a prior: every line is
measured, along x, so a slightly curved or tilted staff (video straightening)
keeps its exact rows.

    find_staves(gray, line_mask=None) -> System

System.staves[k].line_y(i, x) is the row of line i (0 = top) of staff k at
column x (sub-pixel); step(x, y) the staff step of a point (0 = bottom line,
+1 per half space upwards, negative below the staff).
"""
from __future__ import annotations

import numpy as np
import cv2

CANON_S = 20.0


class Staff:
    """Five lines measured along x. ys: (5, W) float rows of the lines per
    column (interpolated where a line is hidden); x0..x1: columns where the
    lines are drawn; thickness: median line thickness (px)."""

    def __init__(self, ys, x0, x1, thickness, index=0):
        self.ys = ys
        self.x0, self.x1 = int(x0), int(x1)
        self.support = None
        self.cut = None              # index of a line cut away by the band edge
        self.thickness = float(thickness)
        self.index = index
        d = np.diff(ys, axis=0)                      # (4, W)
        self._il = d.mean(0)                         # interline per column
        self.interline = float(np.median(self._il[self.x0:self.x1 + 1])) if self.x1 > self.x0 \
            else float(np.median(self._il))

    # ------------------------------------------------------------------ geometry
    def _col(self, x):
        return int(min(max(round(float(x)), 0), self.ys.shape[1] - 1))

    def line_y(self, i, x):
        """Row of line i (0 = top, 4 = bottom) at column x."""
        return float(self.ys[i, self._col(x)])

    def il_at(self, x):
        return float(self._il[self._col(x)])

    @property
    def top(self):
        return float(np.median(self.ys[0, self.x0:self.x1 + 1]))

    @property
    def bottom(self):
        return float(np.median(self.ys[4, self.x0:self.x1 + 1]))

    def top_at(self, x):
        return self.line_y(0, x)

    def bottom_at(self, x):
        return self.line_y(4, x)

    def mid_at(self, x):
        return self.line_y(2, x)

    def step_f(self, x, y):
        """Continuous staff step of row y at column x: 0 = bottom line, 8 = top
        line, half a space per step; beyond the staff the local interline is
        extended."""
        c = self._col(x)
        col = self.ys[:, c]
        if y >= col[4]:
            return float(-(y - col[4]) / (self._il[c] / 2))
        if y <= col[0]:
            return float(8 + (col[0] - y) / (self._il[c] / 2))
        # inside: piecewise linear between lines
        k = int(np.searchsorted(col, y) - 1)         # col ascending (top line first)
        k = min(max(k, 0), 3)
        f = (y - col[k]) / max(1e-6, col[k + 1] - col[k])
        return float(8 - 2 * (k + f))

    def step(self, x, y):
        return int(round(self.step_f(x, y)))

    def y_of_step(self, x, s):
        """Row of staff step s at column x."""
        c = self._col(x)
        col = self.ys[:, c]
        il = self._il[c]
        if s <= 0:
            return float(col[4] + (-s) * il / 2)
        if s >= 8:
            return float(col[0] - (s - 8) * il / 2)
        k = (8 - s) / 2.0
        k0 = int(np.floor(k))
        k0 = min(k0, 3)
        f = k - k0
        return float(col[k0] + f * (col[k0 + 1] - col[k0]))

    def to_dict(self):
        xs = np.linspace(self.x0, self.x1, 9).round().astype(int)
        return {"x0": self.x0, "x1": self.x1, "interline": round(self.interline, 3),
                "thickness": round(self.thickness, 2),
                "lines": [[(int(x), round(float(self.ys[i, x]), 2)) for x in xs] for i in range(5)]}


class System:
    def __init__(self, staves, width, height, interline):
        self.staves = staves
        self.width, self.height = width, height
        self.interline = interline

    def __len__(self):
        return len(self.staves)

    def staff_of_y(self, x, y):
        """Index of the staff whose band contains row y (split half-way between
        staves)."""
        if not self.staves:
            return None
        best, bd = 0, 1e9
        for k, st in enumerate(self.staves):
            t, b = st.top_at(x), st.bottom_at(x)
            d = 0 if t <= y <= b else min(abs(y - t), abs(y - b))
            if d < bd:
                best, bd = k, d
        return best

    @property
    def x0(self):
        return min(s.x0 for s in self.staves)

    @property
    def x1(self):
        return max(s.x1 for s in self.staves)

    def to_dict(self):
        return {"interline": round(self.interline, 3), "staves": [s.to_dict() for s in self.staves]}


# ---------------------------------------------------------------------- helpers
def _line_evidence(gray, line_mask, il):
    """Float map, 1 on staff-line pixels: the staff_line mask when there is
    one, else dark pixels in long horizontal runs."""
    if line_mask is not None:
        m = line_mask.astype(np.float32)
        if m.max() > 1.5:
            m = m / 255.0
        return np.clip(m, 0, 1)
    # faint, anti-aliased lines of a video frame are ~150-200 grey: a light
    # threshold, then only long horizontal runs that are thin (beams are not)
    ink = (gray < 200).astype(np.uint8)
    k = max(8, int(round(2.5 * il)))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    kt = max(3, int(round(0.4 * il)))
    thick = cv2.morphologyEx(lines, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kt)))
    return (lines & (1 - thick)).astype(np.float32)


def _peaks(p, thr):
    """Sub-pixel centres of runs of p above thr (centroid of each run)."""
    above = p > thr
    out = []
    y = 0
    n = len(p)
    while y < n:
        if above[y]:
            a = y
            while y < n and above[y]:
                y += 1
            w = p[a:y]
            out.append((float((np.arange(a, y) * w).sum() / max(1e-9, w.sum())), float(w.max()), y - a))
        else:
            y += 1
    return out


def _interline(ev, il0=CANON_S):
    """Median spacing of neighbouring line peaks across vertical strips."""
    H, W = ev.shape
    sw = 96
    gaps = []
    for x in range(0, max(1, W - sw + 1), sw):
        p = ev[:, x:x + sw].mean(1)
        pk = [c for c, v, _ in _peaks(p, 0.5)]
        for a, b in zip(pk, pk[1:]):
            if 0.55 * il0 <= b - a <= 1.6 * il0:
                gaps.append(b - a)
    if len(gaps) < 8:
        return il0
    return float(np.median(gaps))


def _comb(p, il):
    """comb[y] = sum of p at y, y+il, ..., y+4il (linear interpolation)."""
    n = len(p)
    ys = np.arange(n, dtype=np.float32)
    out = np.zeros(n, np.float32)
    for i in range(5):
        out += np.interp(ys + i * il, ys, p, right=0.0).astype(np.float32)
    return out


def find_staves(gray, line_mask=None, il_hint=CANON_S, min_frac=0.25):
    """Measure the staves of a system image. gray: uint8 (0 = ink); line_mask:
    optional staff_line probability/binary map (same size). Returns System."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    ev = _line_evidence(gray, line_mask, il_hint)
    il = _interline(ev, il_hint)
    # ---- staff tops from the comb response summed over strips (tolerates tilt)
    sw = 128
    strips = list(range(0, max(1, W - sw // 2), sw // 2))
    centers, profs = [], []
    for x in strips:
        p = ev[:, x:x + sw].mean(1)
        profs.append(p)
        centers.append(min(W - 1, x + sw / 2))
    profs = np.array(profs)                               # (S, H)
    # (each staff at its own size: a frame's staves differ by a few per cent,
    # enough to put the fifth line out of reach of a comb of the mean size)
    combs = np.array([np.max([_comb(p, il * f) for f in (0.94, 0.97, 1.0, 1.03, 1.06)], 0)
                      for p in profs])                     # (S, H)
    # allow +-2 px drift per strip
    combs_d = np.array([cv2.dilate(c.reshape(-1, 1), np.ones((5, 1), np.uint8)).ravel() for c in combs])
    good = combs_d > 5 * 0.45                              # strip shows 5 lines here
    n_good = np.convolve(good.sum(0).astype(np.float32), np.ones(3) / 3, "same")
    # strength: the comb sum (5 lines beat the 4 of a comb one space off)
    R = np.where(good, combs_d, 0).sum(0)
    tops = []
    order = np.argsort(-R, kind="stable")
    measured, failed = {}, []
    for y in order:
        if R[y] <= 0:
            break
        if n_good[y] < max(2, min_frac * len(strips)):
            continue
        if all(abs(y - t) > 5 * il for t in tops) and all(abs(y - f) > 0.25 * il for f in failed):
            # a candidate that measures as no staff (a comb one space off
            # the lines) does not hide the true one next to it
            st = _measure_staff(ev, gray, profs, centers, sw, int(y), il)
            if st is None:
                failed.append(int(y))
                continue
            tops.append(int(y))
            measured[int(y)] = st
    tops.sort()
    staves = []
    for t in tops:
        st = measured[t]
        if st is not None:
            # a weak outer line opposite a band edge: the comb took one line
            # of clutter (a beam edge, ledgers) for the line the cut removed
            n = max(st.support)
            for weak, shift in ((0, 1), (4, -1)):
                if st.cut is None and st.support[weak] < 0.6 * n and st.support[4 - weak] >= 0.9 * n:
                    alt = _measure_staff(ev, gray, profs, centers, sw, t + shift * il, il)
                    if alt is not None and alt.cut == 4 - weak:
                        st = alt
                        break
            staves.append(st)
    # drop a "staff" that is a fragment much shorter than the others
    if staves:
        longest = max(s.x1 - s.x0 for s in staves)
        staves = [s for s in staves if s.x1 - s.x0 >= 0.3 * longest]
    for k, s in enumerate(staves):
        s.index = k
    ils = [s.interline for s in staves]
    return System(staves, W, H, float(np.median(ils)) if ils else il)


def _measure_staff(ev, gray, profs, centers, sw, t0, il):
    """Lines of the staff whose top line is near row t0, measured per strip."""
    H, W = ev.shape
    pts = [[] for _ in range(5)]                          # (x, y) per line
    for p, cx in zip(profs, centers):
        lo, hi = int(max(0, t0 - 0.6 * il)), int(min(H - 1, t0 + 0.6 * il))
        cb = _comb(p, il)
        if hi <= lo:
            continue
        y0 = lo + int(np.argmax(cb[lo:hi + 1]))
        if cb[y0] < 5 * 0.35:
            continue
        # refine each line by the centroid of its peak near the comb guess
        ok = []
        for i in range(5):
            g = y0 + i * il
            a, b = int(max(0, np.floor(g - 0.3 * il))), int(min(H, np.ceil(g + 0.3 * il) + 1))
            w = p[a:b]
            if w.max() < 0.3:
                ok.append(None)
                continue
            w = np.where(w >= 0.5 * w.max(), w, 0)
            ok.append(float((np.arange(a, b) * w).sum() / w.sum()))
        if sum(o is not None for o in ok) < 4:
            continue
        # a beam or a run of ledger notes lying along a line pulls its
        # centroid: lines off the strip's even spacing are not measured here
        vi = [i for i in range(5) if ok[i] is not None]
        dd = [(ok[j] - ok[i]) / (j - i) for i, j in zip(vi, vi[1:])]
        dm = float(np.median(dd))
        org = [ok[i] - i * dm for i in vi]
        om = float(np.median(org))
        for i, o in zip(vi, org):
            if abs(o - om) > 0.15 * il:
                ok[i] = None
        if sum(o is not None for o in ok) < 3:
            continue
        for i, y in enumerate(ok):
            if y is not None:
                pts[i].append((cx, y))
    support = [len(p) for p in pts]
    missing = [i for i in range(5) if support[i] < 2]
    # an outer line cut away by the chunk's band edge (the staff of a tight
    # layout is pasted with its 5th line beyond the band: blank paper there)
    cut = None
    if missing:
        if missing not in ([0], [4]) or min(support[i] for i in range(5) if i not in missing) < 2:
            return None
        cut = missing[0]
    ys = np.zeros((5, W), np.float32)
    xs_all = np.arange(W, dtype=np.float32)
    for i in range(5):
        if i == cut:
            continue
        a = np.array(pts[i])
        x, y = a[:, 0], a[:, 1]
        # outliers: off the running median by more than a quarter space
        if len(y) >= 5:
            med = np.array([np.median(y[max(0, j - 2):j + 3]) for j in range(len(y))])
            keep = np.abs(y - med) <= max(1.5, 0.25 * il)
            x, y = x[keep], y[keep]
        if len(y) >= 3:   # light smoothing
            ys_s = np.convolve(np.pad(y, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
        else:
            ys_s = y
        ys[i] = np.interp(xs_all, x, ys_s)
    if cut is not None:
        if cut == 4:
            ys[4] = ys[3] + (ys[3] - ys[0]) / 3
        else:
            ys[0] = ys[1] - (ys[4] - ys[1]) / 3
        yc = float(np.median(ys[cut]))
        a, b = int(np.floor(yc - 0.15 * il)), int(np.ceil(yc + 0.15 * il)) + 1
        if a >= 0 and b <= H and gray[a:b].min() < 235:
            return None              # ink where the line should be: not a cut staff
    # keep the lines evenly spaced where one of them was poorly measured
    d = np.diff(ys, axis=0)
    med_il = np.median(d, axis=0)
    for i in range(4):
        bad = np.abs(d[i] - med_il) > 0.2 * il
        if bad.any():
            ys[i + 1, bad] = ys[i, bad] + med_il[bad]
    # horizontal extent: columns where >= 4 of the 5 line rows are ink (any ink:
    # a beam lying on a line still continues the staff)
    hit = np.zeros(W, np.int32)
    inkf = np.maximum((gray < 200).astype(np.float32), ev)
    cols = np.arange(W)
    for i in range(5):
        r = np.clip(np.round(ys[i]).astype(int), 1, H - 2)
        v = np.maximum(np.maximum(inkf[r, cols], inkf[r - 1, cols]), inkf[r + 1, cols])
        hit += (v > 0.5).astype(np.int32)
    on = hit >= 4
    # close gaps up to 2 interlines (a white gap, a bracket of the cursor...)
    k = int(2 * il) | 1
    on_c = cv2.morphologyEx(on.astype(np.uint8).reshape(1, -1), cv2.MORPH_CLOSE,
                            np.ones((1, k), np.uint8)).ravel() > 0
    runs, x = [], 0
    while x < W:
        if on_c[x]:
            a = x
            while x < W and on_c[x]:
                x += 1
            runs.append((a, x - 1))
        else:
            x += 1
    if not runs:
        return None
    x0, x1 = max(runs, key=lambda r: r[1] - r[0])
    # merge neighbouring long runs (a long gap inside the staff is rare)
    for a, b in runs:
        if b - a > 10 * il and a > x1 and a - x1 < 6 * il:
            x1 = b
        if b - a > 10 * il and b < x0 and x0 - b < 6 * il:
            x0 = a
    # the ends: where the thin lines themselves are (not a brace or a barline)
    hit_ev = np.zeros(W, np.int32)
    for i in range(5):
        r = np.clip(np.round(ys[i]).astype(int), 1, H - 2)
        v = np.maximum(np.maximum(ev[r, cols], ev[r - 1, cols]), ev[r + 1, cols])
        hit_ev += (v > 0.5).astype(np.int32)
    good = np.nonzero(hit_ev[x0:x1 + 1] >= 3)[0]
    if len(good):
        x0, x1 = x0 + int(good[0]), x0 + int(good[-1])
    if x1 - x0 < 8 * il:
        return None
    # thickness: vertical ink run at the line rows
    th = []
    ink = gray < 200
    for i in range(5):
        for x in np.linspace(x0, x1, 25).astype(int)[1:-1]:
            yc = int(round(ys[i, x]))
            if not (2 <= yc < H - 2) or not ink[yc, x]:
                continue
            a = yc
            while a > 0 and ink[a - 1, x] and yc - a < il / 3:
                a -= 1
            b = yc
            while b < H - 1 and ink[b + 1, x] and b - yc < il / 3:
                b += 1
            th.append(b - a + 1)
    thick = float(np.median(th)) if th else max(1.0, il / 10)
    st = Staff(ys, x0, x1, thick)
    st.support = support
    st.cut = cut
    return st
