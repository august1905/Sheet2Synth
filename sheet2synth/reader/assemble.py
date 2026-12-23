"""From detections to music: staves, barlines, clefs/keys/times, chords
(heads + stems + beams/flags + dots + accidentals), rests, ties, tuplets,
graces, ottavas, voices -- then each measure is timed by rhythm.solve.

    assemble(dets, state=None) -> (model.SystemResult, info)

Everything is measured in the image's pixels; `il` is the staff interline.
Pitches are SOUNDING pitches (ottava applied).
"""
from __future__ import annotations

import copy
import math
from fractions import Fraction as F

import numpy as np
import cv2

from . import rhythm, staff as staffmod
from .model import (Cand, Event, Measure, Note, SystemResult, TupletHint, TYPE_DUR, STEPS, TYPES,
                    type_of_beams)

# ----------------------------------------------------------------------------- constants
CLEF_OF = {"clef_G": ("G", 2, 0), "clef_F": ("F", 4, 0), "clef_C": ("C", 3, 0), "clef_G8vb": ("G", 2, -1),
           "clef_G8va": ("G", 2, 1), "clef_F8vb": ("F", 4, -1), "clef_perc": ("G", 2, 0)}
# diatonic index (C0 = 0) of the bottom staff line for a clef
_BOTTOM = {("G", 2): 4 * 7 + 2, ("F", 4): 2 * 7 + 4, ("C", 3): 3 * 7 + 3, ("C", 4): 3 * 7 + 1,
           ("C", 1): 4 * 7 + 0, ("C", 2): 3 * 7 + 5, ("F", 3): 2 * 7 + 6, ("G", 1): 4 * 7 + 4}
ACC_ALTER = {"acc_sharp": 1, "acc_flat": -1, "acc_natural": 0, "acc_double_sharp": 2, "acc_double_flat": -2}
ACC_XML = {"acc_sharp": "sharp", "acc_flat": "flat", "acc_natural": "natural",
           "acc_double_sharp": "double-sharp", "acc_double_flat": "flat-flat"}
# y of the accidental's reference point (its staff step) relative to the box centre, in box heights
ACC_YREF = {"acc_sharp": 0.0, "acc_natural": 0.0, "acc_double_sharp": 0.0, "acc_flat": 0.22, "acc_double_flat": 0.22}
ACC_H = {"acc_sharp": 2.7, "acc_natural": 2.7, "acc_flat": 2.4, "acc_double_flat": 2.4, "acc_double_sharp": 1.0}
SHARP_STEPS_T = [8, 5, 9, 6, 3, 7, 4]       # treble staff steps of the key-signature sharps (F C G D A E B)
FLAT_STEPS_T = [4, 7, 3, 6, 2, 5, 1]        # B E A D G C F
REST_TYPE = {"rest_whole": "whole", "rest_half": "half", "rest_quarter": "quarter", "rest_8th": "eighth",
             "rest_16th": "16th", "rest_32nd": "32nd", "rest_64th": "64th", "rest_multi": "whole"}
FLAG_N = {"flag_8th": 1, "flag_16th": 2, "flag_32nd": 3, "flag_64th": 4}
TUPLET_N = {"tuplet_2": 2, "tuplet_3": 3, "tuplet_4": 4, "tuplet_5": 5, "tuplet_6": 6, "tuplet_7": 7,
            "tuplet_9": 9}
OTTAVA = {"ottava_8va": 1, "ottava_8vb": -1, "ottava_15ma": 2, "ottava_15mb": -2}
C_OVERFULL = 15.0     # a bar that only reads longer than its time signature
C_SPLIT = 1.0         # reading a one-voice-looking staff as two voices
N_SOLS = 8            # readings the solver returns per bar (the best first)
N_READINGS = 3        # alternative readings kept per bar that SOUND different from the best
# time signatures: a digit the net is less sure of than TS_SURE leaves the
# meter to the notes; one seen at TS_SEEN marks that a time signature is
# printed there at all (fonts the net knows read 0.9+; a jazz font's 6 read
# as a 9 at 0.67, its 7 at 0.2)
TS_SURE = 0.75
TS_SEEN = 0.3
TS_WEAK = 0.15
# changing meter at a bar (_settle_meters, once time signatures go unread):
# to one the piece used before or a new one, where a time signature is seen
# and where none is
P_SEEN_KNOWN, P_SEEN_NEW = 0.5, 2.0
P_HIDDEN_KNOWN, P_HIDDEN_NEW = 3.0, 10.0
P_PRINTED_SAME = 1.0   # keeping the meter where a time signature is printed (it marks a change)
# a key signature on a staff whose clef went unread starts after the clef's
# room: up to this many spaces after the staff's start
KEY_REACH_NO_CLEF = 7.5


def bottom_diatonic(clef):
    sign, line, octv = clef
    return _BOTTOM.get((sign, line), _BOTTOM[("G", 2)]) + 7 * (octv or 0)


def key_alter(step_letter, fifths):
    if fifths > 0 and step_letter in "FCGDAEB"[:fifths]:
        return 1
    if fifths < 0 and step_letter in "BEADGCF"[:-fifths]:
        return -1
    return 0


def standard_ratio(n, compound=False):
    """(actual, normal) of a tuplet printed with number n."""
    if n == 2:
        return (2, 3)
    if n == 3:
        return (3, 2)
    if n == 4:
        return (4, 3) if compound else (4, 4)
    if n in (5, 6, 7):
        return (n, 4)
    if n == 9:
        return (9, 8)
    if n in (10, 11, 12, 13, 14, 15):
        return (n, 8)
    p = 1
    while p * 2 < n:
        p *= 2
    return (n, p)


def tuplet_options(n, compound=False):
    """[(actual, normal, cost)] a tuplet printed with number n may mean, the
    usual one first. A 4 is four in the time of three (of six in a slow
    compound beat); it is 4:4 only as a bare grouping mark."""
    a, b = standard_ratio(n, compound)
    if n == 4:
        return [(4, 3, 0.0), (4, 6, 1.5), (4, 4, 2.0)]
    out = [(a, b, 0.0)]
    if n in (5, 7):
        out += [(n, 8 if n == 7 else 6, 1.0), (n, 6 if n == 7 else 3, 1.5)]
    elif n == 6:
        out += [(6, 8, 1.5)]
    elif n == 2:
        out += [(2, 1, 2.0)]
    return out


# ----------------------------------------------------------------------------- small geometry
class Stem:
    __slots__ = ("x", "y0", "y1", "heads", "dir", "beam", "beams", "flags", "small", "id", "w", "flag_score", "stack")

    def __init__(self, x, y0, y1, w=1.0, sid=0):
        self.x, self.y0, self.y1, self.w = float(x), float(y0), float(y1), float(w)
        self.heads = []
        self.dir = None
        self.beam = None
        self.beams = 0
        self.flags = 0
        self.small = False
        self.id = sid
        self.flag_score = 0.0
        self.stack = None      # (y_min, y_max) of the beams stacked on its end

    @property
    def length(self):
        return self.y1 - self.y0

    def end_y(self):
        return self.y0 if self.dir == "up" else self.y1

    def __repr__(self):
        return f"<stem x={self.x:.1f} {self.y0:.0f}-{self.y1:.0f} {self.dir} b={self.beams} f={self.flags}>"


class Head:
    __slots__ = ("g", "kind", "small", "staff", "step", "stems", "acc", "dots", "note", "x", "y", "x0", "x1",
                 "tie_to", "tie_from", "chord", "id", "stepf", "dot_score")

    def __init__(self, g, kind, small, hid):
        self.g = g
        self.kind = kind          # black | half | whole | breve
        self.small = small
        self.staff = None
        self.step = None
        self.stepf = None
        self.stems = []
        self.acc = None
        self.dots = 0
        self.note = None
        self.x, self.y = g.cx, g.cy
        self.x0, self.x1 = g.x0, g.x1
        self.tie_to = None
        self.tie_from = None
        self.chord = None
        self.id = hid
        self.dot_score = 0.0

    def __repr__(self):
        return f"<head {self.kind} s{self.staff} step={self.step} x={self.x:.0f} y={self.y:.0f}>"


def pitch_conf(psrc, f):
    """A note's pitch confidence from its features (see Assembler._pitch_conf):
    a logistic fitted on the network's readings of the degraded bench systems
    (video + scan, 13k notes; train/eval_assembly.py prints its calibration).
    The bar's confidence weighs most: where the bar reads badly, heads are
    misplaced or misread; then a doubtful clef, then a printed accidental.
    (The head's own score says nothing more once those are known.)"""
    z = (5.487 - 0.481 * (psrc == "acc") - 0.812 * (1.0 - f["clef"])
         - 0.931 * (f["bar"] < 0.5) - 3.375 * (1.0 - f["bar"]))
    return float(1.0 / (1.0 + math.exp(-z)))


def _components(mask, min_area=2):
    """Connected components of a binary mask: list of (x0, y0, w, h, area, label) and the label image."""
    m = mask.astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= min_area:
            out.append((int(x), int(y), int(w), int(h), int(a), i))
    return out, lab


# ----------------------------------------------------------------------------- the assembler
class Assembler:
    def __init__(self, dets, system=None, state=None, opts=None):
        self.d = dets
        self.img = dets.image
        self.H, self.W = self.img.shape[:2]
        self.opts = dict(opts or {})
        if system is None:
            system = staffmod.find_staves(self.img, dets.mask("staff_line"))
        self.sys = system
        self.il = system.interline if system.staves else 20.0
        self.state = dict(state or {})
        self.log = []
        self.notes_info = []

    # ------------------------------------------------------------------ helpers
    def staff_of(self, x, y):
        return self.sys.staff_of_y(x, y)

    def bin(self, name, thr=0.5):
        return self.d.binary(name, thr)

    def glyphs(self, *prefixes, min_score=0.0):
        return [g for g in self.d.glyphs if g.cls.startswith(prefixes) and g.score >= min_score]

    # ------------------------------------------------------------------ run
    def run(self):
        st = self.sys.staves
        res = SystemResult(n_staves=len(st), interline=self.il)
        if not st:
            res.log.append("no staves found")
            return res
        self.n = len(st)
        self.cut_rows = self._band_cuts()
        self._barlines()
        self._stems()
        self._heads()
        self._clefs_keys_times()
        self._attach_heads_to_stems()
        self._beams()
        self._flags()
        self._dots()
        self._accidentals()
        self._rests()
        self._ties()
        self._ottavas()
        self._chords()
        self._tuplets()
        self._measures(res)
        return res

    # ------------------------------------------------------------------ barlines
    def _barlines(self):
        il = self.il
        thin, thick = self.bin("barline_thin"), self.bin("barline_thick")
        st = self.sys.staves
        top_all = min(s.top for s in st)
        bot_all = max(s.bottom for s in st)
        lines = []
        for m, kind in ((thin, "thin"), (thick, "thick")):
            if m is None:
                continue
            comps, lab = _components(m, 4)
            for x, y, w, h, a, i in comps:
                if h < 2.5 * il:
                    continue
                cols = np.nonzero((lab[y:y + h, x:x + w] == i).any(0))[0]
                xc = x + float(cols.mean()) + 0.5 if len(cols) else x + w / 2
                lines.append({"x": xc, "y0": y, "y1": y + h, "w": float(len(cols)), "kind": kind})
        # merge pieces of one line (a broken mask): same x, stacked
        lines.sort(key=lambda b: (round(b["x"] / (0.3 * il)), b["y0"]))
        merged = []
        for b in sorted(lines, key=lambda b: b["x"]):
            for m in merged:
                if abs(m["x"] - b["x"]) <= 0.3 * il and m["kind"] == b["kind"]:
                    m["y0"], m["y1"] = min(m["y0"], b["y0"]), max(m["y1"], b["y1"])
                    m["w"] = max(m["w"], b["w"])
                    break
            else:
                merged.append(dict(b))
        good = []
        for b in merged:
            # covers every staff it crosses from its top line to its bottom line
            covered = []
            for s in st:
                t, bo = s.top_at(b["x"]), s.bottom_at(b["x"])
                if b["y0"] <= t + 0.5 * il and b["y1"] >= bo - 0.5 * il:
                    covered.append(s.index)
            if not covered:
                continue
            # cursor ghosts run far past the system
            if b["y0"] < top_all - 1.5 * il or b["y1"] > bot_all + 1.5 * il:
                self.log.append(f"barline at x={b['x']:.0f} rejected (runs past the staves)")
                continue
            if len(covered) < self.n and self.n > 1:
                # a barline drawn on one staff only (cut-off system / vocal style): accept if
                # the other staves have one too at this x (handled by grouping) else keep
                pass
            b["staves"] = covered
            good.append(b)
        # group lines close together (double, final, repeat)
        good.sort(key=lambda b: b["x"])
        groups = []
        for b in good:
            if groups and b["x"] - groups[-1][-1]["x"] <= 1.3 * il:
                groups[-1].append(b)
            else:
                groups.append([b])
        bars = []
        for gr in groups:
            kinds = [b["kind"] for b in gr]
            x0, x1 = gr[0]["x"] - gr[0]["w"] / 2, gr[-1]["x"] + gr[-1]["w"] / 2
            if kinds == ["thin"]:
                style = "regular"
            elif kinds == ["thick"]:
                style = "heavy"
            elif kinds == ["thin", "thin"]:
                style = "light-light"
            elif kinds == ["thin", "thick"]:
                style = "light-heavy"
            elif kinds == ["thick", "thin"]:
                style = "heavy-light"
            elif kinds == ["thick", "thick"]:
                style = "heavy-heavy"
            else:
                style = "light-heavy" if kinds[-1] == "thick" else "heavy-light" if kinds[0] == "thick" else "regular"
            bars.append({"x": (x0 + x1) / 2, "x0": x0, "x1": x1, "style": style, "lines": gr,
                         "staves": sorted({s for b in gr for s in b["staves"]}),
                         "rep_left": False, "rep_right": False})
        # repeat dots
        for g in self.glyphs("repeat_dots", min_score=0.3):
            for b in bars:
                if b["x0"] - 1.6 * il <= g.cx < b["x0"]:
                    b["rep_left"] = True       # dots before the barline: end of a repeat
                elif b["x1"] < g.cx <= b["x1"] + 1.6 * il:
                    b["rep_right"] = True      # dots after: start of a repeat
        self.bars = bars

    # ------------------------------------------------------------------ stems
    def _stems(self):
        il = self.il
        m = self.bin("stem")
        stems = []
        if m is not None:
            comps, lab = _components(m, 3)
            raw = []
            for x, y, w, h, a, i in comps:
                if h < 0.7 * il:
                    continue
                sub = lab[y:y + h, x:x + w] == i
                if w <= 0.5 * il:
                    cols = np.nonzero(sub.any(0))[0]
                    xs = (np.nonzero(sub)[1]).astype(np.float32)
                    raw.append([x + float(xs.mean()) + 0.5, y, y + h, float(len(cols))])
                else:   # several stems merged: split by column runs
                    prof = sub.sum(0)
                    on = prof >= 0.5 * h
                    c = 0
                    while c < w:
                        if on[c]:
                            a0 = c
                            while c < w and on[c]:
                                c += 1
                            rows = np.nonzero(sub[:, a0:c].any(1))[0]
                            raw.append([x + (a0 + c) / 2.0, y + rows.min(), y + rows.max() + 1, float(c - a0)])
                        else:
                            c += 1
            # join pieces of one stem (holes in the mask), never across a beam:
            # two stems meeting at a beam from both sides (cross-staff, or a
            # stem of the other staff right below) are two stems
            beam = self.bin("beam")
            H, W = m.shape

            def beam_between(xc, ya, yb):
                if beam is None or yb - ya < 2:
                    return False
                x0, x1 = int(max(0, xc - 0.3 * il)), int(min(W, xc + 0.3 * il + 1))
                y0, y1 = int(max(0, ya - 0.25 * il)), int(min(H, yb + 0.25 * il + 1))
                return bool(beam[y0:y1, x0:x1].any())

            raw.sort(key=lambda r: (r[0], r[1]))
            for r in raw:
                for s in stems:
                    if abs(s[0] - r[0]) <= 0.2 * il and (r[1] - s[2] <= 0.6 * il and s[1] - r[2] <= 0.6 * il)                             and not beam_between(r[0], min(s[2], r[2]), max(s[1], r[1])):
                        s[1], s[2] = min(s[1], r[1]), max(s[2], r[2])
                        break
                else:
                    stems.append(list(r))
        self.stems = [Stem(x, y0, y1, w, k) for k, (x, y0, y1, w) in enumerate(stems) if y1 - y0 >= 1.0 * il]

    # ------------------------------------------------------------------ heads
    def _heads(self):
        heads = []
        k = 0
        for g in self.d.glyphs:
            if not g.cls.startswith("notehead_") or g.score < 0.3:
                continue
            small = g.cls.startswith("notehead_small")
            kind = g.cls.split("_")[-1]
            if kind == "x":
                kind = "black"
            heads.append(Head(g, kind, small, k))
            k += 1
        # suppress duplicates (same place, same size)
        heads.sort(key=lambda h: -h.g.score)
        keep = []
        for h in heads:
            if any(abs(h.x - o.x) < 0.35 * self.il and abs(h.y - o.y) < 0.3 * self.il for o in keep):
                continue
            keep.append(h)
        self.heads = sorted(keep, key=lambda h: (h.x, h.y))
        ledger = self.bin("ledger_line")
        for h in self.heads:
            self._head_staff(h, ledger)
        # a head sliced by the chunk's band edge (beyond the staves) whose
        # ledger lines do not run on from the staff is a note of the
        # neighbouring system cut off there (a high note of this system,
        # sliced by a tight crop, has its ledger lines: one may be missed)
        if self.sys.staves and self.cut_rows:
            top, bot = self.sys.staves[0].top, self.sys.staves[-1].bottom
            keep = []
            for h in self.heads:
                g = h.g
                if any((c < top and g.y0 <= c + 2) or (c > bot and g.y1 >= c - 2) for c in self.cut_rows):
                    found, need = self._ledger_count(ledger, h, self.sys.staves[h.staff], h.step)
                    if found < need - 1:
                        continue
                keep.append(h)
            self.heads = keep
        if ledger is not None:
            # a head two or more ledger lines off its staff with none drawn is
            # no note of it (the little notes of a tempo or swing marking)
            keep = []
            il = self.il
            for h in self.heads:
                s = self.sys.staves[h.staff]
                found, need = self._ledger_count(ledger, h, s, h.step)
                if need >= 2 and found == 0:
                    # (no ledger line anywhere between the staff and the head)
                    ya, yb = (s.bottom_at(h.x), h.y) if h.step < 0 else (h.y, s.top_at(h.x))
                    x0, x1 = int(max(0, h.x - 0.8 * il)), int(min(self.W, h.x + 0.8 * il))
                    y0, y1 = int(max(0, ya + 0.4 * il)), int(min(self.H, yb - 0.2 * il))
                    if not (y1 > y0 and x1 > x0 and (ledger[y0:y1, x0:x1].sum(1) >= 0.3 * (x1 - x0)).any()):
                        continue
                keep.append(h)
            self.heads = keep

    def _ledger_count(self, ledger, h, s, steps):
        """How many of the ledger lines expected for a head at `steps` of staff s are drawn."""
        if ledger is None:
            return 0, 0
        il = self.il
        need = []
        if steps <= -2:
            need = list(range(-2, steps - 1, -2))
        elif steps >= 10:
            need = list(range(10, steps + 1, 2))
        found = 0
        x0, x1 = int(max(0, h.x - 0.8 * il)), int(min(self.W, h.x + 0.8 * il))
        for st in need:
            y = s.y_of_step(h.x, st)
            y0, y1 = int(max(0, y - 0.2 * il)), int(min(self.H, y + 0.2 * il + 1))
            if y1 > y0 and x1 > x0 and ledger[y0:y1, x0:x1].any(0).mean() > 0.3:
                found += 1
        return found, len(need)

    def _head_staff(self, h, ledger):
        st = self.sys.staves
        il = self.il
        cands = []
        for s in st:
            sf = s.step_f(h.x, h.y)
            cands.append((s, sf))
        # inside a staff (or just outside, no ledger line needed): that staff
        for s, sf in cands:
            if -1.6 <= sf <= 9.6:
                h.staff, h.stepf, h.step = s.index, sf, int(round(sf))
                return
        # between / outside staves: ledger lines decide
        best = None
        for s, sf in cands:
            stp = int(round(sf))
            found, need = self._ledger_count(ledger, h, s, stp)
            dist = abs(sf - 4) / 2 * il
            score = (found - need) * 3 - (need - found == need and need > 0) * 2 - dist / (10 * il)
            if abs(sf) > 30:
                continue
            if best is None or score > best[0]:
                best = (score, s, sf)
        if best is None:
            s, sf = min(cands, key=lambda c: abs(c[1] - 4))
        else:
            _, s, sf = best
        h.staff, h.stepf, h.step = s.index, sf, int(round(sf))

    # ------------------------------------------------------------------ clefs, keys, times
    def _clefs_keys_times(self):
        self._clefs_keys_times_once()
        if self._drop_header_heads():
            self._clefs_keys_times_once()

    def _drop_header_heads(self):
        """Nothing before a system's opening key or time signature is a note:
        heads there are parts of a clef the net does not know (a jazz F
        clef's two dots read as a chord of small heads). True if any went."""
        il = self.il
        drop = set()
        for s in range(self.n):
            x_start = self.sys.staves[s].x0
            x_bar = min((b["x0"] for b in self.bars if b["x0"] > x_start + 2 * il), default=1e9)
            xs = [g.x0 for g in self.glyphs("acc_", min_score=0.35)
                  if id(g) in self.keysig_ids and self.staff_of(g.cx, g.cy) == s and g.cx < x_bar]
            xs += [x - 0.6 * il for (x, t, sym, x1, sure, c) in self.time_changes
                   if x < x_bar and (t is not None or sure is False)]
            # (the opening key or time signature starts right after the clef:
            # a time-digit look-alike further on is no header)
            if not xs or min(xs) > x_start + (KEY_REACH_NO_CLEF + 2) * il:
                continue
            x_hdr = min(xs)
            for h in self.heads:
                if h.staff == s and h.x < x_hdr:
                    drop.add(id(h))
        if not drop:
            return False
        self.heads = [h for h in self.heads if id(h) not in drop]
        return True

    def _clefs_keys_times_once(self):
        il = self.il
        st = self.sys.staves
        # first "musical" x of each staff: first head or rest
        self.first_x = {}
        for h in self.heads:
            self.first_x[h.staff] = min(self.first_x.get(h.staff, 1e9), h.x0)
        for g in self.glyphs("rest_", min_score=0.3):
            s = self.staff_of(g.cx, g.cy)
            self.first_x[s] = min(self.first_x.get(s, 1e9), g.x0)
        # clefs
        clefs = {s.index: [] for s in st}
        for g in self.glyphs("clef_", min_score=0.4):
            s = self.staff_of(g.cx, g.cy)
            c = CLEF_OF.get(g.cls, ("G", 2, 0))
            if c[0] == "C":
                sf = st[s].step_f(g.cx, g.cy)
                line = int(round(sf / 2)) + 1
                c = ("C", min(5, max(1, line)), 0)
            elif c[0] == "F":
                # the F clef's dots straddle line 4 (or line 3: baritone) -- the glyph centre
                # sits about half a space above it
                c = c
            clefs[s].append((g.cx, g.x0, c, g))
        for s in clefs:
            clefs[s].sort(key=lambda t: t[0])
        self.clef_list = clefs
        prev = self.state.get("clefs") or []
        self.init_clef = {}
        self.printed_clef = {}
        for s in range(self.n):
            lst = clefs.get(s, [])
            fx = self.first_x.get(s, 1e9)
            initial = [c for c in lst if c[0] < fx]
            if initial:
                self.init_clef[s] = initial[0][2]
                self.printed_clef[s] = True
            else:
                default = ("G", 2, 0) if s == 0 and self.n > 1 else ("F", 4, 0) if s == self.n - 1 and self.n > 1 \
                    else ("G", 2, 0)
                self.init_clef[s] = tuple(prev[s]) if s < len(prev) and prev[s] else default
                self.printed_clef[s] = False
        # key signatures: runs of accidentals right after a clef or a barline, before notes
        self.key_changes = []      # (x, fifths)
        accs = [g for g in self.glyphs("acc_", min_score=0.35)]
        self.keysig_ids = set()
        self.init_key = None
        anchors = []               # (x_after, staff, kind)
        for s in range(self.n):
            for (cx, x0, c, g) in clefs.get(s, []):
                anchors.append((g.x1, s, "clef"))
        for b in self.bars:
            for s in range(self.n):
                anchors.append((b["x1"], s, "bar"))
        for s in range(self.n):
            anchors.append((st[s].x0, s, "start"))
        found = {}
        for (xa, s, kind) in sorted(anchors):
            # a clef the net did not read still takes its room before the key
            reach = KEY_REACH_NO_CLEF if kind == "start" and not self.printed_clef[s] else 1.6
            run = self._key_run(accs, s, xa, reach)
            if run is None:
                continue
            fifths, ids, xend, nat, glyphs = run
            if not ids:
                continue
            found.setdefault(round(xa / (2 * il)), []).append((xa, s, fifths, ids, xend, nat, glyphs))
        # the system's key signature sits before its first note; a key change
        # further on is printed on every staff at a barline (and naturals
        # cancel exactly the accidentals of the key before). Accidentals of
        # the first notes after a barline or a clef change are not one.
        x_music = min(self.first_x.values()) if self.first_x else 1e9
        for k, lst in sorted(found.items()):
            xa, s, fifths, ids, xend, nat, glyphs = max(lst, key=lambda t: (len(t[3]), -t[1]))
            if xa < x_music - 0.5 * il and self.n > 1 and len({t[2] for t in lst}) > 1:
                # staves disagree on the system's key: the key is the same on
                # every staff, so an extra accidental on one is a note's
                from collections import Counter
                cnt = Counter(t[2] for t in lst)
                # (as many staves each way: the key the music was in, when one
                # staff lost a key accidental, else the shorter one)
                cur = self.key_changes[-1][1] if self.key_changes else self.state.get("fifths")
                fifths = max(cnt, key=lambda f: (cnt[f], f == cur, -abs(f)))
                keep = []
                for t in lst:
                    if t[2] == fifths:
                        keep.append(t)
                    elif t[2] * fifths > 0 and abs(t[2]) > abs(fifths):
                        gl = sorted(t[6], key=lambda g: g.cx)
                        gl = [g for g in gl if g.cls == "acc_natural"][:t[5]] +                             [g for g in gl if g.cls != "acc_natural"][:abs(fifths)]
                        keep.append((t[0], t[1], fifths, {id(g) for g in gl}, max([g.x1 for g in gl], default=t[0]),
                                     t[5], gl))
                self.log.append(f"key {fifths}: staves read {sorted(cnt.items())}")
                lst = keep
                xa, s, fifths, ids, xend, nat, glyphs = max(lst, key=lambda t: (len(t[3]), -t[1]))
            if xa >= x_music - 0.5 * il:
                prev = self.key_changes[-1][1] if self.key_changes else (self.state.get("fifths") or 0)
                why = None
                if self.n > 1 and (len({t[1] for t in lst}) < self.n or len({t[2] for t in lst}) > 1):
                    why = "not on every staff"
                elif fifths == prev and not nat:
                    why = "same key"
                elif nat and fifths == 0 and nat != abs(prev):
                    why = f"{nat} naturals do not cancel {prev}"
                elif self.n == 1 and self._note_accidentals(glyphs, s):
                    why = "accidentals of notes"
                if why:
                    self.log.append(f"key change to {fifths} at x={xa:.0f} rejected ({why})")
                    continue
            for t in lst:
                self.keysig_ids |= t[3]
            self.key_changes.append((xa, fifths, xend))
        self.key_changes.sort()
        # time signatures: digits stacked on each staff at one x. One the
        # net reads for sure sets the meter; one it reads weakly, or only
        # sees, is printed there but leaves the meter to the bars' notes
        # (_settle_meters)
        weak = sorted(self.glyphs("ts_", min_score=TS_WEAK), key=lambda g: -g.score)
        best = []                  # one glyph per spot: the class the net is surest of
        for g in weak:
            if not any(abs(g.cx - k.cx) < 0.5 * il and abs(g.cy - k.cy) < 0.5 * il for k in best):
                best.append(g)
        clusters = []
        for g in sorted(best, key=lambda g: g.cx):
            s = self.staff_of(g.cx, g.cy)
            for c in clusters:
                if c["staff"] == s and abs(c["x"] - g.cx) <= 1.6 * il:
                    c["g"].append(g)
                    c["x"] = np.mean([q.cx for q in c["g"]])
                    break
            else:
                clusters.append({"staff": s, "x": g.cx, "g": [g]})
        times = []                 # (x, staff, (num, den) or None, symbol, x end, score, readings)
        for c in clusters:
            s = st[c["staff"]]
            x_lo, x_hi = min(g.x0 for g in c["g"]), max(g.x1 for g in c["g"])
            # every digit the net considers anywhere in it: the readings to try
            alls = [g for g in weak if self.staff_of(g.cx, g.cy) == c["staff"] and x_lo <= g.cx <= x_hi
                    and g.cls[3:].isdigit()]
            ups = {int(g.cls[3:]) for g in alls if g.cy < s.mid_at(g.cx)}
            los = {int(g.cls[3:]) for g in alls if g.cy >= s.mid_at(g.cx)}
            cands = {(a, b) for a in ups for b in los if a > 0 and b in (2, 4, 8, 16)}
            seen = max(g.score for g in c["g"])
            strong = [g for g in c["g"] if g.score >= 0.4]
            t, sym, score = None, None, seen
            symg = [g for g in strong if g.cls in ("ts_common", "ts_cut")]
            if symg:
                g = max(symg, key=lambda g: g.score)
                t, sym = ((4, 4), "common") if g.cls == "ts_common" else ((2, 2), "cut")
                score = g.score
            else:
                up = [g for g in strong if g.cy < s.mid_at(g.cx) and g.cls[3:].isdigit()]
                lo = [g for g in strong if g.cy >= s.mid_at(g.cx) and g.cls[3:].isdigit()]
                if up and lo:
                    num = int("".join(g.cls[3:] for g in sorted(up, key=lambda g: g.cx)))
                    den = int("".join(g.cls[3:] for g in sorted(lo, key=lambda g: g.cx)))
                    if num > 0 and den in (1, 2, 4, 8, 16, 32):
                        t, score = (num, den), min(g.score for g in up + lo)
            if t is None and seen < TS_SEEN:
                continue
            times.append((float(c["x"]), c["staff"], t, sym, x_hi, score, cands))
        # one per x position (agree across staves)
        tchanges = {}
        for v in times:
            tchanges.setdefault(round(v[0] / (2 * il)), []).append(v)
        self.time_changes = []     # (x, (num, den) or None, symbol, x end, sure, readings to try)
        from collections import Counter
        for k, lst in sorted(tchanges.items()):
            x = float(np.mean([v[0] for v in lst]))
            x1 = max(v[4] for v in lst)
            cands = set().union(*(v[6] for v in lst))
            read = [v for v in lst if v[2] is not None]
            if read:
                cnt = Counter((v[2], v[3]) for v in read)
                (t, sym), _ = cnt.most_common(1)[0]
                # every staff that reads one reads the same, clearly
                sure = len(cnt) == 1 and min(v[5] for v in read) >= TS_SURE
                cands.add(t)
            else:
                t, sym, sure = None, None, False
            self.time_changes.append((x, t, sym, x1, sure, sorted(cands)))

    def _key_run(self, accs, s, xa, reach=1.6):
        """Key signature starting right after x = xa on staff s (its first
        accidental within `reach` spaces): (fifths, glyph ids, x end) or None."""
        il = self.il
        st = self.sys.staves[s]
        cand = sorted((g for g in accs if self.staff_of(g.cx, g.cy) == s
                       and xa - 0.3 * il < g.x0 < xa + (reach + 10.4) * il), key=lambda g: g.cx)
        if not cand or cand[0].x0 > xa + reach * il:
            return None
        clef = self.clef_at(s, xa + 1)
        shift = bottom_diatonic(clef) - bottom_diatonic(("G", 2, 0))   # bass: -12 -> steps +... (mod 7)
        # expected steps for this clef: treble steps shifted by the clef's offset (mod 7, kept in staff range)
        def expected(seq):
            out = []
            for v in seq:
                w = v - shift
                # keep it the octave that sits in the staff like the treble pattern does
                while w > v + 3:
                    w -= 7
                while w < v - 3:
                    w += 7
                out.append(w)
            return out
        sh, fl = expected(SHARP_STEPS_T), expected(FLAT_STEPS_T)
        ids, nat = set(), 0
        n_sh = n_fl = 0
        last_x = xa
        i = 0
        # naturals first (cancellation), then sharps or flats
        while (i < len(cand) and cand[i].cls == "acc_natural"
               and cand[i].x0 - last_x < (reach if last_x == xa else 1.6) * il):
            ids.add(id(cand[i]))
            last_x = cand[i].x1
            nat += 1
            i += 1
        kind = None

        def sf_as(g, cls):
            return st.step_f(g.cx, g.cy + ACC_YREF.get(cls, 0) * g.h)
        # "naturals" standing where the key's first flats (sharps) go, the
        # run going on with flats (sharps) where the next ones go: misread
        # accidentals of the key (cancelling naturals stand where the old
        # key's do, and the new key starts over)
        if nat and i < len(cand) and nat < 7:
            nxt = cand[i]
            for kk, seq, cls in (("f", fl, "acc_flat"), ("s", sh, "acc_sharp")):
                if nxt.cls == cls and nxt.x0 - last_x <= 0.8 * il                         and all(abs(sf_as(cand[j], cls) - seq[j]) <= 0.7 for j in range(nat))                         and abs(sf_as(nxt, cls) - seq[nat]) <= 0.7:
                    kind = kk
                    if kk == "f":
                        n_fl = nat
                    else:
                        n_sh = nat
                    nat = 0
                    break
        while i < len(cand):
            g = cand[i]
            # the first accidental may stand off from the clef, barline or
            # cancelling naturals; the key's own accidentals are packed (edge
            # gaps up to ~0.3 space): one further off is a note's accidental
            gap = g.x0 - last_x
            # one further off by an accidental's width, standing where the
            # key's accidental after next goes: the one between went unread
            far = gap > (reach if kind is None and last_x == xa else 1.6 if kind is None else 0.8) * il
            if far and (kind is None or gap > 2.2 * il):
                break
            sf = st.step_f(g.cx, g.cy + ACC_YREF.get(g.cls, 0) * g.h)
            if far:
                seq, n_k = (sh, n_sh) if kind == "s" else (fl, n_fl)
                if (g.cls == ("acc_sharp" if kind == "s" else "acc_flat") and n_k + 1 < 7
                        and abs(sf - seq[n_k + 1]) <= 0.7):
                    if kind == "s":
                        n_sh += 2
                    else:
                        n_fl += 2
                else:
                    break
            elif g.cls == "acc_sharp" and kind in (None, "s"):
                if n_sh < 7 and abs(sf - sh[n_sh]) <= 0.7:
                    n_sh += 1
                    kind = "s"
                else:
                    break
            elif g.cls == "acc_flat" and kind in (None, "f"):
                if n_fl < 7 and abs(sf - fl[n_fl]) <= 0.7:
                    n_fl += 1
                    kind = "f"
                else:
                    break
            elif kind == "f" and g.cls.startswith("acc_") and n_fl < 7 and abs(sf_as(g, "acc_flat") - fl[n_fl]) <= 0.7:
                n_fl += 1           # packed in the run where its next flat goes: a misread flat
            elif kind == "s" and g.cls.startswith("acc_") and n_sh < 7 and abs(sf_as(g, "acc_sharp") - sh[n_sh]) <= 0.7:
                n_sh += 1
            else:
                break
            ids.add(id(g))
            last_x = g.x1
            i += 1
        # the key signature is followed by a head only after some room; an accidental of the
        # first note sits right before it at its step
        if kind is None and not nat:
            return None
        # a lone accidental directly before a head of its step is the note's accidental
        if n_sh + n_fl + nat == 1:
            g = cand[0]
            sf = st.step_f(g.cx, g.cy + ACC_YREF.get(g.cls, 0) * g.h)
            for h in self.heads:
                if h.staff == s and 0 <= h.x0 - g.x1 <= 1.0 * il and abs(h.stepf - sf) <= 0.6:
                    return None
        fifths = n_sh if kind == "s" else -n_fl if kind == "f" else 0
        return fifths, ids, last_x, nat, [g for g in cand if id(g) in ids]

    def _note_accidentals(self, glyphs, s):
        """Every accidental has a head at its step just to its right (a chord's
        accidentals stand in columns up to ~3 spaces before it)."""
        il = self.il
        st = self.sys.staves[s]
        for g in glyphs:
            sf = st.step_f(g.cx, g.cy + ACC_YREF.get(g.cls, 0) * g.h)
            if not any(h.staff == s and -0.2 * il <= h.x0 - g.x1 <= 3.0 * il and abs(h.stepf - sf) <= 0.6
                       for h in self.heads):
                return False
        return True

    def clef_at(self, s, x):
        c = self.init_clef.get(s, ("G", 2, 0))
        for (cx, x0, cl, g) in self.clef_list.get(s, []):
            if cx < x:
                c = cl
        return c

    def key_at(self, x):
        k = self.state.get("fifths")
        k = 0 if k is None else k
        for xa, f, xe in self.key_changes:
            if xa < x:
                k = f
        return k

    # ------------------------------------------------------------------ heads <-> stems
    def _attach_heads_to_stems(self):
        il = self.il
        for s in self.stems:
            s.heads = []
        for h in self.heads:
            h.stems = []
        tol = 0.35 * il
        pairs = []
        for h in self.heads:
            if h.kind in ("whole", "breve"):
                continue
            for s in self.stems:
                if not (s.y0 - 0.6 * il <= h.y <= s.y1 + 0.6 * il):
                    continue
                dl = abs(h.x1 - s.x)    # head left of the stem
                dr = abs(h.x0 - s.x)    # head right of the stem
                d = min(dl, dr)
                if d <= tol:
                    pairs.append((d, h, s, "L" if dl <= dr else "R"))
        pairs.sort(key=lambda p: p[0])
        for d, h, s, side in pairs:
            if len(h.stems) >= 2:
                continue
            if h.stems:
                o = h.stems[0]
                # a second stem only on the other side (a head shared by two voices)
                if o[1] == side or abs(o[0].x - s.x) < 0.5 * il:
                    continue
            h.stems.append((s, side))
            s.heads.append((h, side))
        for s in self.stems:
            if not s.heads:
                continue
            ys = [h.y for h, _ in s.heads]
            lo, hi = min(ys), max(ys)
            up_ext = lo - s.y0          # stem above the highest head
            dn_ext = s.y1 - hi          # stem below the lowest head
            if abs(up_ext - dn_ext) < 0.5 * il:
                # a stem cut short to both sides alike (squeezed by a beam
                # past it): an up stem is at the heads' right, a down one at
                # their left
                nl = sum(side == "L" for _, side in s.heads)
                s.dir = "up" if 2 * nl > len(s.heads) else "down" if 2 * nl < len(s.heads) else (
                    "up" if up_ext >= dn_ext else "down")
            elif up_ext >= dn_ext:
                s.dir = "up"
            else:
                s.dir = "down"
            s.small = sum(h.small for h, _ in s.heads) * 2 > len(s.heads)
        self._stems_through_stacked_heads(tol)
        self._split_shared_stem_lines()
        # a head on two stems (opposite sides) is shared by two voices only if it
        # sits at the head end of both; a head that some stem merely passes (a
        # cross-staff stem running past it, beyond that stem's own chord) leaves it
        for h in self.heads:
            if len(h.stems) != 2:
                continue
            keep = []
            for s, side in h.stems:
                others = [o for o, _ in s.heads if o is not h]
                if not others or s.dir is None:
                    keep.append(True)
                    continue
                if s.dir == "down":     # head end is the top
                    beyond = [o for o in others if o.y < h.y]
                else:
                    beyond = [o for o in others if o.y > h.y]
                if not beyond:
                    keep.append(True)
                    continue
                gap = min(abs(o.y - h.y) for o in beyond)
                # h is the stem's last head towards the free end and far from its chord
                at_free_end = all((o.y < h.y) if s.dir == "down" else (o.y > h.y) for o in others)
                keep.append(not (at_free_end and gap >= 1.6 * il))
            if keep.count(True) == 1:
                drop = h.stems[keep.index(False)]
                h.stems.remove(drop)
                drop[0].heads = [p for p in drop[0].heads if p[0] is not h]
        self._part_crossed_voices()
        # a head on two stems going the same way keeps the nearer one
        for h in self.heads:
            if len(h.stems) == 2 and h.stems[0][0].dir == h.stems[1][0].dir:
                far = max(h.stems, key=lambda t: abs((h.x1 if t[1] == "L" else h.x0) - t[0].x))
                h.stems.remove(far)
                far[0].heads = [p for p in far[0].heads if p[0] is not h]
        self.stems = [s for s in self.stems if s.heads or s.length >= 2.5 * il]

    def _stems_through_stacked_heads(self, tol):
        """A cluster (seconds set either side of the stem) hides its stem: where
        heads stack at the head end of a stem, the stem runs on inside them
        unseen, and the line found stops at the first head. A head with no stem
        touching the stem's line a second or a third beyond the stem's
        head-end head is that chord's (repeatedly, up the stack)."""
        il = self.il
        free = [h for h in self.heads if not h.stems and h.kind not in ("whole", "breve")]
        if not free:
            return
        for s in self.stems:
            if not s.heads or s.dir is None:
                continue
            while True:
                ys = [h.y for h, _ in s.heads]
                end = min(ys) if s.dir == "down" else max(ys)
                best = None
                for h in free:
                    if h.stems:
                        continue
                    dy = (end - h.y) if s.dir == "down" else (h.y - end)
                    if not (0.3 * il <= dy <= 1.15 * il):
                        continue
                    dl, dr = abs(h.x1 - s.x), abs(h.x0 - s.x)
                    if min(dl, dr) > tol:
                        continue
                    if best is None or dy < best[0]:
                        best = (dy, h, "L" if dl <= dr else "R")
                if best is None:
                    break
                _, h, side = best
                h.stems.append((s, side))
                s.heads.append((h, side))
                if s.dir == "down":
                    s.y0 = min(s.y0, h.y)
                else:
                    s.y1 = max(s.y1, h.y)

    def _part_crossed_voices(self):
        """An up stem and a down stem both holding the same two or more heads:
        two voices close together (crossed, a third apart), each stem touching
        the other voice's head too. Voices sharing a whole chord are drawn with
        the heads in line; here they sit apart, each against its own stem:
        give every head to the stem it touches."""
        il = self.il
        seen = set()
        for s in self.stems:
            if s.dir is None or len(s.heads) < 2:
                continue
            hs = {id(h) for h, _ in s.heads}
            for o in self.stems:
                if o is s or o.dir is None or o.dir == s.dir or id(o) in seen:
                    continue
                if {id(h) for h, _ in o.heads} != hs:
                    continue
                up, dn = (s, o) if s.dir == "up" else (o, s)

                def dist(h, st):
                    side = [sd for t, sd in h.stems if t is st]
                    return abs((h.x1 if side and side[0] == "L" else h.x0) - st.x)
                to_up = [h for h, _ in up.heads if dist(h, dn) - dist(h, up) >= 0.12 * il]
                to_dn = [h for h, _ in up.heads if dist(h, up) - dist(h, dn) >= 0.12 * il]
                if not to_up or not to_dn or len(to_up) + len(to_dn) != len(up.heads):
                    continue
                for h in to_up:
                    h.stems = [t for t in h.stems if t[0] is up]
                for h in to_dn:
                    h.stems = [t for t in h.stems if t[0] is dn]
                up.heads = [p for p in up.heads if p[0] in to_up]
                dn.heads = [p for p in dn.heads if p[0] in to_dn]
                seen.add(id(s))
                seen.add(id(o))
                break

    def _split_shared_stem_lines(self):
        """Two voices a unison (or the upper voice above) apart, heads offset so
        the up stem of the left head and the down stem of the right head fall on
        one vertical line: one long line, heads on both sides, running well past
        the heads at both ends. Split it into the two stems it is."""
        il = self.il
        new = []
        for s in self.stems:
            L = [h for h, sd in s.heads if sd == "L"]
            R = [h for h, sd in s.heads if sd == "R"]
            if not L or not R:
                continue
            ys = [h.y for h, _ in s.heads]
            if min(ys) - s.y0 < 2.0 * il or s.y1 - max(ys) < 2.0 * il:
                continue
            if max(h.y for h in L) > min(h.y for h in R) + 0.25 * il:
                continue        # a second inside one chord, not two voices
            if any(len(h.stems) > 1 for h in L + R):
                continue
            yl, yr = max(h.y for h in L), min(h.y for h in R)
            dn = Stem(s.x, yr, s.y1, s.w, len(self.stems) + len(new))
            dn.heads = [(h, "R") for h in R]
            dn.dir, dn.small = "down", sum(h.small for h in R) * 2 > len(R)
            s.y1 = yl
            s.heads = [(h, "L") for h in L]
            s.dir, s.small = "up", sum(h.small for h in L) * 2 > len(L)
            for h in R:
                h.stems = [(dn, "R")]
            new.append(dn)
        self.stems.extend(new)

    # ------------------------------------------------------------------ beams
    def _beams(self):
        il = self.il
        m = self.bin("beam")
        self.beam_groups = []
        if m is None:
            return
        comps, lab = _components(m, 6)
        self.beam_lab = lab
        H, W = m.shape
        by_label = {}
        th = []
        # which stem directions end on each beam component (a beam of the
        # other voice or staff lying just beyond a stem's end is not stacked on it)
        self._touch_dirs = {}
        self._beam_span = {int(i): (x, x + w) for x, y, w, h, a, i in comps}
        cand = [s for s in self.stems if s.heads and s.dir is not None and any(h.kind == "black" for h, _ in s.heads)]
        for s in cand:
            t = self._stem_touch(lab, s)
            if t is not None:
                self._touch_dirs.setdefault(t, set()).add(s.dir)
        for s in cand:
            st = self._stem_stack(lab, s)
            if st is None:
                continue
            runs, outer, ya, yb = st
            s.stack = (outer, ya, yb)
            # the label of the outermost beam: the one every stem of the group reaches
            x0, x1 = int(max(0, s.x - 0.3 * il)), int(min(W, s.x + 0.3 * il + 1))
            v = lab[outer[0]:outer[1], x0:x1]
            v = v[v > 0]
            if v.size == 0:
                continue
            lbl = int(np.bincount(v).argmax())
            s.beam = lbl
            by_label.setdefault(lbl, []).append(s)
            th.extend(b - a for a, b in runs)
        # beam thickness: the typical run (two beams merged into one run are rarer)
        beam_th = float(np.median(th)) if th else 0.5 * il
        self.beam_th = beam_th
        # one beam group is one voice: two of its stems never share a column. Two
        # beams that touch (crowded staves) are split by stem direction.
        split = {}
        for lbl, ss in by_label.items():
            xs = sorted(float(np.median([h.x for h, _ in s.heads])) for s in ss)
            if any(b - a < 0.6 * il for a, b in zip(xs, xs[1:])) and len({s.dir for s in ss}) > 1:
                for s in ss:
                    key = (lbl, s.dir)
                    s.beam = key
                    split.setdefault(key, []).append(s)
            else:
                split[lbl] = ss
        # a lone stem split off another voice's beam only touches it
        for key in [k for k, ss in split.items() if isinstance(k, tuple) and len(ss) == 1]:
            split[key][0].beam = None
            del split[key]
        by_label = split
        for lbl, ss in by_label.items():
            ss.sort(key=lambda s: s.x)
            # a beam touching one stem: a beamlet of a stem whose partner was
            # missed, or a flag read as a beam -- counted anyway
            for k, s in enumerate(ss):
                w = max(2.0, 0.2 * il)
                # columns just past an end stem of the group, outward (no beam
                # of the group reaches there)
                out = ([(s.x - 0.9 * il, s.x - 0.5 * il)] if k == 0 else []) +                       ([(s.x + 0.5 * il, s.x + 0.9 * il)] if k == len(ss) - 1 else [])
                # (an end stem's beams past it, outward: a beam run on over
                # grace notes inside the group)
                left = self._count_runs(lab, s, s.x - w, s.x, beam_th, out)
                right = self._count_runs(lab, s, s.x, s.x + w, beam_th, out)
                if k == 0 and len(ss) > 1:
                    right = self._count_runs(lab, s, s.x, s.x + w + 0.15 * il, beam_th, out)
                if k == len(ss) - 1 and len(ss) > 1:
                    left = self._count_runs(lab, s, s.x - w - 0.15 * il, s.x, beam_th, out)
                s.beams = max(left, right, 1)
            self.beam_groups.append(ss)

    def _band_cuts(self):
        """Rows where the chunk's band edge slices the music: the image turns
        blank there for good (to its top or bottom) right after rows full of
        ink. Beams, stems and numbers beyond such a row are lost."""
        dark = self.img < 160
        ink = dark.mean(1)
        rows = np.nonzero(ink > 0)[0]
        out = []
        if len(rows) == 0:
            return out
        il = self.il

        def sliced(y, inner):
            """Ink at the edge row y does not taper off (rows further in are
            no darker) and lies in several separate objects."""
            if ink[y] < 0.01 or ink[y] < 0.5 * ink[inner]:
                return False
            xs = np.nonzero(dark[y])[0]
            if len(xs) == 0:
                return False
            n = 1 + int((np.diff(xs) > il).sum())
            return n >= 4
        a, b = int(rows[0]), int(rows[-1])
        if sliced(b, max(0, b - 3)):
            out.append(b + 1)
        if sliced(a, min(self.H - 1, a + 3)):
            out.append(a)
        return out

    def _at_cut(self, s):
        """The stem's beams touch a band cut."""
        if not self.cut_rows or s.stack is None:
            return False
        (oa, ob), _, _ = s.stack
        return any(oa - 2 <= y <= ob + 2 for y in self.cut_rows)

    def _stem_cut(self, s):
        """The stem's free end runs into a band cut or the image edge: its
        beams or flags, if any, are beyond it."""
        if s is None or s.dir is None:
            return False
        y = s.y0 if s.dir == "up" else s.y1
        if y <= 2 or y >= self.H - 3:
            return True
        return any(abs(y - c) <= 3 for c in (self.cut_rows or []))

    def _runs(self, lab, xa, xb, ya, yb, frac=0.5):
        """Vertical runs of beam pixels in columns [xa, xb), rows [ya, yb)
        (a row counts when at least `frac` of its columns are beam)."""
        H, W = lab.shape
        a, b = int(max(0, math.floor(xa))), int(min(W, math.ceil(xb)))
        if b <= a:
            a = int(min(W - 1, max(0, xa)))
            b = a + 1
        y0, y1 = int(max(0, ya)), int(min(H, yb))
        if y1 <= y0:
            return []
        prof = (lab[y0:y1, a:b] > 0).mean(1) >= frac - 1e-9
        runs = []
        y, n = 0, len(prof)
        while y < n:
            if prof[y]:
                st = y
                while y < n and prof[y]:
                    y += 1
                runs.append((y0 + st, y0 + y))
            else:
                y += 1
        return runs

    def _stem_stack(self, lab, s):
        """The beams stacked on a stem's free end, measured on its column:
        the run that touches the end (it may end on the outer or on an inner
        beam of the stack: engravers stop inner stems anywhere in it) and the
        runs stacked on it a beam gap apart. Returns (runs, outermost run) or
        None."""
        il = self.il
        ye = s.end_y()
        hy = [h.y for h, _ in s.heads]
        # (down to the heads: a short stem's inner beams may sit on its top head)
        if s.dir == "up":
            ya = ye - 3.5 * il
            yb = min(min(hy) - 0.3 * il, ye + 4.5 * il) if hy else ye + 4.5 * il
        else:
            ya = max(max(hy) + 0.3 * il, ye - 4.5 * il) if hy else ye - 4.5 * il
            yb = ye + 3.5 * il
        # the stem's column, either side: a beam ends at the centre of its last stem
        hw = max(2.0, 0.15 * il)
        runs = self._runs(lab, s.x - hw, s.x + hw + 1, ya, yb, frac=0.25)
        runs = [r for r in runs if r[1] - r[0] >= 2]
        if not runs:
            return None
        # touching the end, on its inner side (a beam just beyond the end belongs to something else)
        if s.dir == "up":
            lo, hi = ye - 0.25 * il, ye + 0.45 * il
        else:
            lo, hi = ye - 0.45 * il, ye + 0.25 * il
        # ... and reaching past the end into the stem's side by a little (a
        # beam whose edge only meets the stem's tip lies beyond it)
        dip = 0.1 * il
        if s.dir == "up":
            touch = [k for k, (a, b) in enumerate(runs) if a <= hi and b >= lo and b >= ye + dip]
        else:
            touch = [k for k, (a, b) in enumerate(runs) if a <= hi and b >= lo and a <= ye - dip]
        if not touch:
            return None
        k0 = min(touch, key=lambda k: abs((runs[k][0] + runs[k][1]) / 2 - ye))
        gap = 0.45 * il
        H, W = lab.shape
        cx0, cx1 = int(max(0, s.x - hw)), int(min(W, s.x + hw + 1))
        other = "down" if s.dir == "up" else "up"

        def label(k):
            v = lab[runs[k][0]:runs[k][1], cx0:cx1]
            v = v[v > 0]
            return int(np.bincount(v).argmax()) if v.size else None

        def foreign(k, k_in):
            """Run k lies beyond run k_in: not of this stack when only stems
            of the other direction end on it, or when it does not span the
            beam it would cover (an outer beam spans every beam inside it)."""
            d, c = label(k), label(k_in)
            if d is None:
                return False
            if self._touch_dirs.get(d, set()) == {other}:
                return True
            if c is not None and d != c:
                (a0, a1), (b0, b1) = self._beam_span.get(d, (0, 0)), self._beam_span.get(c, (0, 0))
                if a0 > b0 + 0.3 * il or a1 < b1 - 0.3 * il:
                    return True
            return False
        a = b = k0
        if s.dir == "up":      # outward = upwards (lower indices)
            while a > 0 and runs[a][0] - runs[a - 1][1] <= gap and not foreign(a - 1, a):
                a -= 1
            while b < len(runs) - 1 and runs[b + 1][0] - runs[b][1] <= gap:
                b += 1
        else:
            while a > 0 and runs[a][0] - runs[a - 1][1] <= gap:
                a -= 1
            while b < len(runs) - 1 and runs[b + 1][0] - runs[b][1] <= gap and not foreign(b + 1, b):
                b += 1
        stack = runs[a:b + 1]
        outer = stack[0] if s.dir == "up" else stack[-1]
        return stack, outer, ya, yb

    def _stem_touch(self, lab, s):
        """Label of the beam run the stem's free end touches (or None)."""
        il = self.il
        ye = s.end_y()
        hw = max(2.0, 0.15 * il)
        if s.dir == "up":
            lo, hi = ye - 0.25 * il, ye + 0.45 * il
        else:
            lo, hi = ye - 0.45 * il, ye + 0.25 * il
        H, W = lab.shape
        if s.dir == "up":
            lo = max(lo, ye + 0.1 * il)
        else:
            hi = min(hi, ye - 0.1 * il)
        y0, y1 = int(max(0, lo)), int(min(H, hi + 1))
        x0, x1 = int(max(0, s.x - hw)), int(min(W, s.x + hw + 1))
        v = lab[y0:y1, x0:x1]
        v = v[v > 0]
        return int(np.bincount(v).argmax()) if v.size else None

    def _chain(self, runs, seed, inward=None):
        """The runs stacked on run `seed` (index) a beam gap apart; with
        inward="up"/"down" (the stem direction) only those on the heads' side
        of the seed (the seed being the stem's outermost beam)."""
        gap = 0.45 * self.il
        a = b = seed
        if inward != "up":
            while a > 0 and runs[a][0] - runs[a - 1][1] <= gap:
                a -= 1
        if inward != "down":
            while b < len(runs) - 1 and runs[b + 1][0] - runs[b][1] <= gap:
                b += 1
        return runs[a:b + 1]

    def _stack_runs(self, lab, s, xa, xb):
        """The runs of the stem's stack in columns [xa, xb): those chained to
        the outermost beam of the stem."""
        il = self.il
        if s.stack is None:
            return []
        (oa, ob), ya, yb = s.stack
        runs = [r for r in self._runs(lab, xa, xb, ya, yb) if r[1] - r[0] >= 2]
        ov = [(min(b, ob) - max(a, oa), k) for k, (a, b) in enumerate(runs)]
        ov = [(o, k) for o, k in ov if o > -0.2 * il]
        if not ov:
            return []
        return self._chain(runs, max(ov)[1], inward=s.dir)

    def _count_runs(self, lab, s, xa, xb, beam_th, outside=()):
        """Beams of the stem's stack in columns [xa, xb) (a beamlet or the
        end of a beam may reach only one side of the stem)."""
        runs = self._stack_runs(lab, s, xa, xb)
        if not runs:
            return 0
        gap = 0.5 * beam_th
        # a thin run stacked on a full beam that runs on past the group's end
        # stem is a slur or tie arriving on the beam, read as beam where it
        # touches it (a beam ends at its end stems; a beam thinned by the
        # crop or a small notes' group is thin along the whole group)
        w = max(2.0, 0.2 * self.il)
        full = bool(outside) and any(
            b - a >= 0.85 * beam_th
            for rr in (runs, self._stack_runs(lab, s, s.x - w, s.x), self._stack_runs(lab, s, s.x, s.x + w))
            for a, b in rr)
        n = 0
        for a, b in runs:
            h = b - a
            if h < 0.4 * beam_th:
                continue
            if full and h < 0.6 * beam_th and any(self._run_goes_on(lab, s, a, b, o) for o in outside):
                continue
            n += max(1, int(round((h + gap) / (beam_th + gap))))
        return n

    def _run_goes_on(self, lab, s, a, b, cols):
        """Whether the beam component of run [a, b) at the stem also covers
        rows a..b (a little slack: a slur curves) in columns `cols`."""
        H, W = lab.shape
        w = max(2.0, 0.2 * self.il)
        x0, x1 = int(max(0, s.x - w)), int(min(W, s.x + w + 1))
        v = lab[a:b, x0:x1]
        v = v[v > 0]
        if v.size == 0:
            return False
        lbl = int(np.bincount(v).argmax())
        c0, c1 = int(max(0, math.floor(cols[0]))), int(min(W, math.ceil(cols[1])))
        if c1 <= c0:
            return False
        r0, r1 = int(max(0, a - 2)), int(min(H, b + 2))
        hit = (lab[r0:r1, c0:c1] == lbl).any(0)
        return hit.mean() >= 0.6

    # ------------------------------------------------------------------ flags
    def _flags(self):
        il = self.il
        for g in self.glyphs("flag_", min_score=0.35):
            n = FLAG_N.get("_".join(g.cls.split("_")[:2]), 1)
            up = g.cls.endswith("_up")
            best = None
            for s in self.stems:
                if not s.heads:
                    continue
                if abs(g.x0 - s.x) > 0.6 * il:
                    continue
                ye = s.y0 if up else s.y1
                if not (g.y0 - 0.8 * il <= ye <= g.y1 + 0.8 * il):
                    continue
                d = abs(g.x0 - s.x) + abs((g.y0 if up else g.y1) - ye) * 0.5
                if best is None or d < best[0]:
                    best = (d, s)
            if best is not None:
                s = best[1]
                s.flags = max(s.flags, n)
                s.flag_score = max(getattr(s, "flag_score", 0.0), g.score)

    # ------------------------------------------------------------------ dots
    def _dots(self):
        il = self.il
        dots = sorted(self.glyphs("dot_augmentation", min_score=0.35), key=lambda g: g.cx)
        self.dot_owner = {}
        self._rest_dots = {}
        self._rest_dot_score = {}
        rests = self.glyphs("rest_", min_score=0.3)
        for g in dots:
            # a dot just right of another dot on its row: a double dot
            prev = [(id(o), o) for o in dots if o is not g and 0.25 * il < g.cx - o.cx <= 1.0 * il
                    and abs(o.cy - g.cy) < 0.3 * il and id(o) in self.dot_owner]
            if prev:
                owner = self.dot_owner[prev[0][0]]
                self.dot_owner[id(g)] = owner
                kind, obj, row = owner
                if kind == "head":
                    obj.dots = max(obj.dots, 2)
                else:
                    self._rest_dots[id(obj)] = 2
                continue
            best = None
            for h in self.heads:
                dx = g.cx - h.x1
                if not (0.0 <= dx <= 3.0 * il):
                    continue
                dy = h.y - g.cy
                if not (-0.75 * il <= dy <= 0.85 * il):
                    continue
                # a head in a space has its dot on its row; a head on a line
                # in the space above (below for a lower voice)
                on_line = h.staff is not None and h.step % 2 == 0
                err = min(abs(dy - 0.5 * il), abs(dy + 0.5 * il)) if on_line else abs(dy)
                d = dx / il + 4 * err / il
                if best is None or d < best[0]:
                    best = (d, "head", h)
            for r in rests:
                dx = g.cx - r.x1
                if not (0.0 <= dx <= 1.5 * il) or not (r.y0 - 0.5 * il <= g.cy <= r.y1 + 0.3 * il):
                    continue
                # a rest's dot sits within its height
                out = max(0.0, min(r.y0 + 0.2 * il, r.cy) - g.cy, g.cy - max(r.y1 - 0.2 * il, r.cy))
                d = dx / il + 0.5 + 4 * out / il
                if best is None or d < best[0]:
                    best = (d, "rest", r)
            if best is None:
                continue
            _, kind, obj = best
            self.dot_owner[id(g)] = (kind, obj, g.cy)
            if kind == "head":
                obj.dots = max(obj.dots, 1)
                obj.dot_score = max(getattr(obj, "dot_score", 0.0), g.score)
            else:
                self._rest_dots[id(obj)] = max(1, self._rest_dots.get(id(obj), 0))
                self._rest_dot_score[id(obj)] = max(self._rest_dot_score.get(id(obj), 0.0), g.score)
        # a head of a chord whose dot sits by another head in the chord (dots of a
        # chord are drawn by each head; the chord is dotted if any head is)

    # ------------------------------------------------------------------ accidentals
    def _accidentals(self):
        il = self.il
        for g in self.glyphs("acc_", min_score=0.35):
            if id(g) in self.keysig_ids:
                continue
            s = self.staff_of(g.cx, g.cy)
            cy, gh = g.cy, g.h
            # an accidental sliced by the band edge: its box is only the part
            # left in the image; restore its usual height on the cut side
            full = ACC_H.get(g.cls, 2.6) * il
            if gh < 0.9 * full:
                if any(abs(g.y1 - y) <= 2 for y in self.cut_rows) or g.y1 >= self.H - 2:
                    cy, gh = g.y0 + full / 2, full
                elif any(abs(g.y0 - y) <= 2 for y in self.cut_rows) or g.y0 <= 1:
                    cy, gh = g.y1 - full / 2, full
            yref = cy + ACC_YREF.get(g.cls, 0) * gh
            best = None
            for h in self.heads:
                if h.staff is None:
                    continue
                dx = h.x0 - g.x1
                if not (-0.35 * il <= dx <= 4.0 * il):
                    continue
                sf = self.sys.staves[h.staff].step_f(g.cx, yref)
                if abs(sf - h.stepf) > 0.6:
                    continue
                if h.small != (g.h < 1.6 * il and g.cls != "acc_sharp" and False):
                    pass
                d = dx + 4 * abs(sf - h.stepf)
                if best is None or d < best[0]:
                    best = (d, h)
            if best is None:
                continue
            h = best[1]
            if h.acc is None or best[0] < h.acc[1]:
                h.acc = (g.cls, best[0], g.score)

    # ------------------------------------------------------------------ rests
    def _rests(self):
        il = self.il
        self.rest_objs = []
        for g in self.glyphs("rest_", min_score=0.35):
            s = self.staff_of(g.cx, g.cy)
            if s is None:
                continue
            typ = REST_TYPE.get(g.cls, "quarter")
            if g.cls == "rest_whole" and g.h >= 0.8 * il and g.w <= 0.75 * il:
                # a block filling a space, taller than wide: a breve rest
                typ = "breve"
            stf = self.sys.staves[s]
            if g.cls in ("rest_whole", "rest_half"):
                # whole rest hangs from a line, half rest sits on one
                sf = stf.step_f(g.cx, g.cy)
                frac = sf - math.floor(sf)
                # centre of a whole rest is ~0.25 il below a line: step frac ~0.5 below an even step
                # (rely on the class unless the position is unambiguous)
                pass
            self.rest_objs.append({"g": g, "staff": s, "type": typ, "dots": self._rest_dots.get(id(g), 0), "dot_score": self._rest_dot_score.get(id(g), 0.0),
                                   "x": g.cx, "y": g.cy, "x0": g.x0, "multi": g.cls == "rest_multi"})
        # duplicates
        self.rest_objs.sort(key=lambda r: -r["g"].score)
        keep = []
        for r in self.rest_objs:
            if any(abs(r["x"] - o["x"]) < 0.5 * il and abs(r["y"] - o["y"]) < 0.5 * il for o in keep):
                continue
            keep.append(r)
        self.rest_objs = sorted(keep, key=lambda r: r["x"])

    # ------------------------------------------------------------------ ties
    def _ties(self):
        il = self.il
        mt = self.bin("tie")
        ms_ = self.bin("slur")
        self.pending_ties_out = []
        if mt is None and ms_ is None:
            return
        # The barline (or a stem) that cuts a tie is bridged. A tie across a
        # barline often comes out part slur, part tie: an arc made of both
        # joins two notes when they are neighbours of one pitch, end to end
        # (an arc read all slur stays a slur: slurs over two repeated notes
        # are common).
        shape = self.img.shape[:2]
        tie_m = mt if mt is not None and mt.shape == shape else np.zeros(shape, bool)
        slur_m = ms_ if ms_ is not None and ms_.shape == shape else np.zeros(shape, bool)
        k = max(3, int(round(0.45 * il)))
        ker = np.ones((3, k), np.uint8)
        arcs = []
        comps, lab = _components(cv2.morphologyEx(tie_m.astype(np.uint8), cv2.MORPH_CLOSE, ker) > 0, 8)
        for (x, y, w, h, a, i) in comps:
            arcs.append((x, y, w, h, (lab[y:y + h, x:x + w] == i) & tie_m[y:y + h, x:x + w], False))
        if slur_m.any() and tie_m.any():
            both = tie_m | slur_m
            comps, lab = _components(cv2.morphologyEx(both.astype(np.uint8), cv2.MORPH_CLOSE, ker) > 0, 8)
            for (x, y, w, h, a, i) in comps:
                sub = (lab[y:y + h, x:x + w] == i) & both[y:y + h, x:x + w]
                nt = int((sub & tie_m[y:y + h, x:x + w]).sum())
                ns = int((sub & slur_m[y:y + h, x:x + w]).sum())
                if nt >= 0.15 * (nt + ns) and ns >= 0.15 * (nt + ns):
                    arcs.append((x, y, w, h, sub, True))
        if slur_m.any():
            # an arc read all slur from a note over the barline to the next
            # note of its pitch: a tie (a slur would not join two repeated notes
            # across a barline end to end)
            comps, lab = _components(cv2.morphologyEx(slur_m.astype(np.uint8), cv2.MORPH_CLOSE, ker) > 0, 8)
            for (x, y, w, h, a, i) in comps:
                if w <= 12 * il:
                    arcs.append((x, y, w, h, (lab[y:y + h, x:x + w] == i) & slur_m[y:y + h, x:x + w], "bar"))
        bar_xs = [b["x"] for b in self.bars]
        cands, loose = [], []
        for ci, (x, y, w, h, sub, slurish) in enumerate(arcs):
            if w < 0.6 * il or not sub.any():
                continue
            cols = np.nonzero(sub.any(0))[0]
            c0, c1 = cols.min(), cols.max()
            ys0 = np.nonzero(sub[:, c0])[0]
            ys1 = np.nonzero(sub[:, c1])[0]
            lx, ly = x + c0, y + float(ys0.mean())
            rx, ry = x + c1 + 1, y + float(ys1.mean())
            left = self._tie_end(lx, ly, "left")
            right = self._tie_end(rx, ry, "right")
            n = 0
            for hl in left:
                for hr in right:
                    if hl is hr or hl.staff != hr.staff or hl.step != hr.step or hr.x <= hl.x:
                        continue
                    # a tie's ends sit from the head's centre (placed over or
                    # under it) to just past its edge (placed beside it); a
                    # tie spanning less than the gap between two heads joins
                    # nearer ones
                    ml = [q for st, _ in hl.stems for q, _ in st.heads] or [hl]
                    mr = [q for st, _ in hr.stems for q, _ in st.heads] or [hr]
                    dl = max(0.0, hl.x - 0.2 * il - lx, lx - max(q.x1 for q in ml) - 0.4 * il)
                    dr = max(0.0, min(q.x0 for q in mr) - 0.4 * il - rx, rx - hr.x - 0.2 * il)
                    d = (dl + dr + abs(hl.y - ly) + abs(hr.y - ry)
                         + 0.1 * (abs(hl.x1 - lx) + abs(hr.x0 - rx)))
                    if slurish:
                        # taken for a slur: a tie only from a note to the
                        # next one of its pitch, end to end
                        if dl > 0.5 * il or dr > 0.5 * il:
                            continue
                        if any(h.staff == hl.staff and hl.x1 < h.x < hr.x0 and h not in ml and h not in mr
                               and abs(h.y - hl.y) <= 2.0 * il for h in self.heads):
                            continue
                        if slurish == "bar":
                            if not any(hl.x1 < bx < hr.x0 for bx in bar_xs):
                                continue
                            d += 0.5 * il
                    cands.append((d, ci, hl, hr, (x, y, w, sub)))
                    n += 1
            if not n and not slurish:
                loose.append((left, right, lx, ly, rx, ry))
        # one tie per head end: the ties of a chord lie close together, so a
        # tie takes its nearest same-pitch pair among the heads still free
        used = set()
        for d, ci, hl, hr, (x, y, w, sub) in sorted(cands, key=lambda t: t[0]):
            if ci in used or hl.tie_to is not None or hr.tie_from is not None:
                continue
            used.add(ci)
            # consecutive ties touching at the heads between them form
            # one component: the same-pitch heads it passes split it
            mid = []
            dirs = {st.dir for st, _ in hl.stems + hr.stems if st.dir}
            # the arc's sag from the chord joining its ends, per column: two
            # ties meeting at a head dip back to it there; one tie passing
            # another voice's head keeps sagging
            colsum = sub.sum(0)
            rowm = np.where(colsum > 0, (sub * np.arange(sub.shape[0])[:, None]).sum(0) / np.maximum(colsum, 1), np.nan)
            cc = np.nonzero(colsum)[0]
            sag = None
            if cc.size >= 3:
                c0_, c1_ = cc[0], cc[-1]
                base = rowm[c0_] + (rowm[c1_] - rowm[c0_]) * (np.arange(sub.shape[1]) - c0_) / max(1, c1_ - c0_)
                sag = np.abs(rowm - base)

            def _mx(a):
                a = a[~np.isnan(a)]
                return float(a.max()) if a.size else 0.0

            def cusp(c):
                if sag is None:
                    return True
                lm, rm_ = _mx(sag[:max(0, c - 2)]), _mx(sag[c + 3:])
                if not (lm >= 0.3 * il and rm_ >= 0.3 * il):
                    return True         # flat: cannot tell, split
                near = sag[max(0, c - 2):c + 3]
                near = near[~np.isnan(near)]
                return near.size == 0 or float(near.min()) <= 0.5 * min(lm, rm_)
            for h in self.heads:
                if h is hl or h is hr or h.staff != hl.staff or h.step != hl.step:
                    continue
                if not (hl.x < h.x < hr.x):
                    continue
                if len(dirs) == 1 and any(st.dir and st.dir not in dirs for st, _ in h.stems):
                    continue        # another voice's note of that pitch: the tie passes it
                c = int(round(h.x)) - x
                if not (0 <= c < w):
                    continue
                rows = np.nonzero(sub[:, c])[0]
                if not rows.size:
                    # two ties meeting at a head often leave a gap right over
                    # it, which the closing bridged: the arc on either side of
                    # the gap is where they meet. Regression (The Name of Life,
                    # Hisaishi: an eighth tied to a quarter tied to a half, a
                    # 4-pixel gap over the quarter; the eighth was tied to the
                    # half and the quarter played again)
                    lc = next((j for j in range(c - 1, max(-1, c - k - 1), -1) if colsum[j]), None)
                    rc = next((j for j in range(c + 1, min(w, c + k + 1)) if colsum[j]), None)
                    if lc is not None and rc is not None:
                        rows = np.concatenate([np.nonzero(sub[:, lc])[0], np.nonzero(sub[:, rc])[0]])
                if rows.size and abs(y + float(rows.mean()) - h.y) <= 1.2 * il and cusp(c):
                    mid.append(h)
            chain = [hl] + sorted(mid, key=lambda h: h.x) + [hr]
            for ha, hb in zip(chain, chain[1:]):
                ha.tie_to, hb.tie_from = hb, ha
        # the two ends of one tie whose middle was lost (over a barline): a
        # piece leaving a note, another reaching the next note of its pitch
        outs = [t for t in loose if t[0] and not t[1]]
        ins = [t for t in loose if t[1] and not t[0]]
        paired = set()
        for a in outs:
            best = None
            for b in ins:
                if id(b) in paired or not (0 < b[2] - a[4] <= 6.0 * il) or abs(a[5] - b[3]) > 1.0 * il:
                    continue
                for hl in a[0]:
                    for hr in b[1]:
                        if (hl.staff != hr.staff or hl.step != hr.step or hr.x <= hl.x
                                or isinstance(hl.tie_to, Head) or isinstance(hr.tie_from, Head)):
                            continue
                        if any(h.staff == hl.staff and h.step == hl.step and hl.x < h.x < hr.x for h in self.heads):
                            continue
                        d = abs(hl.x1 - a[2]) + abs(hr.x0 - b[4]) + abs(hl.y - a[3]) + abs(hr.y - b[5])
                        if best is None or d < best[0]:
                            best = (d, b, hl, hr)
            if best is not None:
                _, b, hl, hr = best
                hl.tie_to, hr.tie_from = hr, hl
                paired |= {id(a), id(b)}
        loose = [t for t in loose if id(t) not in paired]
        self._complete_chord_ties()
        for left, right, lx, ly, rx, ry in loose:
            if left and not right and rx >= self._sys_right() - 1.5 * il:
                hl = min(left, key=lambda q: abs(q.x1 - lx) + abs(q.y - ly))
                if hl.tie_to is None:
                    hl.tie_to = "out"
            elif right and not left and lx <= self._first_music_x(right[0].staff) + 0.5 * il:
                hr = min(right, key=lambda q: abs(q.x0 - rx) + abs(q.y - ry))
                if hr.tie_from is None:
                    hr.tie_from = "in"

    def _complete_chord_ties(self):
        """A chord tied to the same chord ties every note: when two or more of
        its notes (at least half) are tied to the next chord with the same
        notes, the note whose tie was missed (a short tie squeezed between
        close chords, merged with its neighbour's) is tied too."""
        def mates(h):
            return [q for st, _ in h.stems for q, _ in st.heads]
        done = set()
        for h in self.heads:
            if not isinstance(h.tie_to, Head):
                continue
            A, B = mates(h), mates(h.tie_to)
            if not A or not B or id(A[0]) in done:
                continue
            done.add(id(A[0]))
            if len(A) != len(B) or sorted(q.step for q in A) != sorted(q.step for q in B):
                continue
            pairs = [q for q in A if isinstance(q.tie_to, Head) and q.tie_to in B]
            if len(pairs) < 2 or 2 * len(pairs) < len(A):
                continue
            for q in A:
                if q.tie_to is None:
                    r = [b for b in B if b.step == q.step and b.tie_from is None and b.staff == q.staff]
                    if len(r) == 1:
                        q.tie_to, r[0].tie_from = r[0], q

    def _sys_right(self):
        return max(s.x1 for s in self.sys.staves)

    def _first_music_x(self, s):
        return self.first_x.get(s, 0)

    def _tie_end(self, tx, ty, side):
        il = self.il
        out = []
        for h in self.heads:
            # a head set aside in a chord (a second) has its tie start past
            # the chord's other heads
            mates = [q for st, _ in h.stems for q, _ in st.heads] or [h]
            if side == "left":
                if not (h.x - 0.2 * il <= tx <= max(q.x1 for q in mates) + 1.2 * il):
                    continue
            else:
                if not (min(q.x0 for q in mates) - 1.2 * il <= tx <= h.x + 0.2 * il):
                    continue
            # a flat tie over (or under) a head ends up to ~2.5 spaces from (past
            # a stem or ledger lines); the pairing takes the nearest same-step pair
            if abs(h.y - ty) > 2.5 * il:
                continue
            out.append(h)
        return out

    # ------------------------------------------------------------------ ottava
    def _ottavas(self):
        il = self.il
        self.ottava_spans = []     # (staff, x0, x1, shift)
        m = self.bin("ottava_line")
        segs = []
        if m is not None:
            comps, lab = _components(m, 3)
            for x, y, w, h, a, i in comps:
                # the line's row; a hook at its end points to the staff (down: the
                # staff is below, an 8va/15ma; up: above, a bassa)
                sub = lab[y:y + h, x:x + w] == i
                row = y + int(np.argmax(sub.sum(1)))
                hook = 0
                if h >= 0.6 * il:
                    below, above = y + h - 1 - row, row - y
                    hook = 1 if below >= 0.5 * il and below > above else -1 if above >= 0.5 * il and above > below else 0
                segs.append([x, float(row), x + w, h, hook])
        segs.sort()
        lines = []
        for sg in segs:
            for ln in lines:
                if abs(ln[1] - sg[1]) <= 0.6 * il and 0 <= sg[0] - ln[2] <= 2.5 * il:
                    ln[2] = max(ln[2], sg[2])
                    ln[4] = sg[4] or ln[4]
                    break
            else:
                lines.append(list(sg))
        used = set()

        def placed(sign, gx, gy):
            """The staff a mark at (gx, gy) belongs to when it is above (sign > 0)
            or below (sign < 0) it: (staff index, distance) or (None, inf)."""
            best, bd = None, 1e9
            for s in self.sys.staves:
                d = (s.top_at(gx) - gy) if sign > 0 else (gy - s.bottom_at(gx))
                if -1.0 * il <= d < bd:
                    best, bd = s.index, d
            return best, bd

        for g in self.glyphs("ottava_", min_score=0.4):
            shift = OTTAVA[g.cls]
            x_end, hook = g.x1, 0
            for k, ln in enumerate(lines):
                if k in used:
                    continue
                if abs(ln[1] - g.cy) <= 1.2 * il and -0.5 * il <= ln[0] - g.x1 <= 2.0 * il:
                    x_end = max(x_end, ln[2])
                    hook = ln[4] or hook
                    used.add(k)
            if x_end <= g.x1:
                # no line found in the mask: follow its dashes in the image
                dl = self._ottava_dashes(g)
                if dl is not None:
                    x_end, hook = dl
            # the mark's text ("8", "(8)", "8va") does not always say which way:
            # the end hook does, else where the mark sits (nothing goes 8va
            # below the bottom staff or 8vb above the top one)
            if hook and hook * shift < 0:
                shift = -shift
            best, bd = placed(shift, g.cx, g.cy)
            if best is None:
                alt, ad = placed(-shift, g.cx, g.cy)
                if alt is not None and not hook:
                    best, shift = alt, -shift
                    self.log.append(f"ottava mark at x={g.cx:.0f} read as {'8va' if shift > 0 else '8vb'} from its place")
                else:
                    best = self.staff_of(g.cx, g.cy)
            self.ottava_spans.append((best, g.x0, x_end + 0.5 * il, shift))
        # a line continuing from the previous system (no number at its start)
        for s, shift in (self.state.get("ottava") or {}).items():
            s = int(s)
            if s >= self.n or not shift:
                continue
            x_end = None
            for k, ln in enumerate(lines):
                if k in used:
                    continue
                stf = self.sys.staves[s]
                near = (stf.top_at(ln[0]) - ln[1]) if shift > 0 else (ln[1] - stf.bottom_at(ln[0]))
                if -1.0 * il <= near <= 8 * il and ln[0] <= self._first_music_x(s) + 2 * il:
                    x_end = ln[2] if x_end is None else max(x_end, ln[2])
                    used.add(k)
            if x_end is not None:
                self.ottava_spans.append((s, 0.0, x_end + 0.5 * il, shift))
        self.ottava_out = {}
        for s, x0, x1, shift in self.ottava_spans:
            if x1 >= self._sys_right() - 1.0 * il:
                self.ottava_out[s] = shift

    def _ottava_dashes(self, g):
        """The dashed line running right from an ottava mark, read from the
        image (the line mask may miss it): (x_end, hook) or None. The line
        runs along a row level with the mark: short dark runs a dash apart,
        until a gap of more than an interline; a hook at its end points to
        the staff (+1 down, -1 up)."""
        il = self.il
        H, W = self.img.shape[:2]
        dark = self.img < 160
        xa = int(g.x1 + 0.15 * il)
        xb = int(min(W, xa + 4 * il))
        if xb - xa < 2 * il:
            return None

        def runs(v):
            d = np.diff(np.concatenate(([0], v.astype(np.int8), [0])))
            return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))

        best = None
        for r in range(int(max(1, g.y0 - 0.4 * il)), int(min(H - 1, g.y1 + 0.4 * il))):
            band = dark[r - 1:r + 2, xa:xb].any(0)
            cov = float(band.mean())
            rr = runs(band)
            if not (0.25 <= cov <= 0.85) or len(rr) < 3:
                continue
            ln = sorted(b - a for a, b in rr)
            if ln[len(ln) // 2] > 1.0 * il:
                continue
            # a thin line: the rows a little above and below it are light
            off = max(3, int(0.3 * il))
            if any(0 <= y < H and dark[y, xa:xb].mean() > 0.5 * cov for y in (r - off, r + off)):
                continue
            if best is None or len(rr) > best[0]:
                best = (len(rr), r)
        if best is None:
            return None
        r = best[1]
        x, last = xa, xa
        while x < W:
            if dark[r - 1:r + 2, x].any():
                last = x
            elif x - last > 1.0 * il:
                break
            x += 1
        if last - g.x1 < 3 * il:
            return None
        x0 = int(max(0, last - 2))
        col = dark[:, x0:last + 1].any(1)
        down = up = 0
        while r + 2 + down < H and col[r + 2 + down]:
            down += 1
        while r - 2 - up >= 0 and col[r - 2 - up]:
            up += 1
        hook = 1 if down >= 0.5 * il and down > up else -1 if up >= 0.5 * il and up > down else 0
        return float(last), hook

    def ottava_at(self, s, x):
        for st, x0, x1, shift in self.ottava_spans:
            if st == s and x0 <= x <= x1:
                return shift
        return 0

    # ------------------------------------------------------------------ chords
    def _chords(self):
        """Chords (heads on a stem; stemless heads grouped by x), graces apart."""
        il = self.il
        chords = []
        for s in self.stems:
            if not s.heads:
                continue
            hs = [h for h, _ in s.heads]
            chords.append({"heads": hs, "stem": s, "small": s.small})
        loose = [h for h in self.heads if not h.stems]
        loose.sort(key=lambda h: (h.staff, h.x))
        groups = []
        for h in loose:
            for gr in groups:
                if gr[0].staff != h.staff or gr[0].small != h.small:
                    continue
                # a second sets one head beside the other, a head's width away
                # (a whole or breve head is wider than a black one)
                if any(abs(o.x - h.x) < 0.6 * il or (abs(o.step - h.step) == 1 and
                                                     abs(o.x - h.x) < max(1.5 * il, 1.2 * max(o.x1 - o.x0, h.x1 - h.x0)))
                       for o in gr):
                    gr.append(h)
                    break
            else:
                groups.append([h])
        # stemless heads drawn together but of different values belong to
        # different voices: a breve beside a whole, or a dotted whole beside
        # one with no dot anywhere it could sit (a dotted chord dots every head)
        dots = self.glyphs("dot_augmentation", min_score=0.35)

        def dot_near(h):
            return h.dots > 0 or any(0.0 <= g.cx - h.x1 <= 3.0 * il and -0.75 * il <= h.y - g.cy <= 0.85 * il
                                     for g in dots)
        split = []
        for gr in groups:
            keys = {}
            for h in gr:
                keys.setdefault((h.kind, dot_near(h)), []).append(h)
            split.extend(keys.values() if len(keys) > 1 else [gr])
        for gr in split:
            chords.append({"heads": gr, "stem": None, "small": gr[0].small})
        for c in chords:
            for h in c["heads"]:
                h.chord = c
        self.chords = chords

    # ------------------------------------------------------------------ tuplets
    def _tuplets(self):
        il = self.il
        self.tuplet_glyphs = []
        brm = self.bin("tuplet_bracket")
        brackets = []
        if brm is not None:
            comps, lab = _components(brm, 4)
            boxes = [[x, y, x + w, y + h] for x, y, w, h, a, i in comps]
            # a bracket is drawn in pieces (two halves around the number, end hooks): merge
            # pieces lying on one line
            boxes.sort()
            merged = True
            while merged:
                merged = False
                out = []
                for b in boxes:
                    for o in out:
                        if b[0] - o[2] <= 3.0 * il and o[0] - b[2] <= 3.0 * il and                                 b[1] - o[3] <= 0.5 * il and o[1] - b[3] <= 0.5 * il:
                            o[0], o[1], o[2], o[3] = min(o[0], b[0]), min(o[1], b[1]), max(o[2], b[2]), max(o[3], b[3])
                            merged = True
                            break
                    else:
                        out.append(list(b))
                boxes = out
            brackets = [tuple(b) for b in boxes if b[2] - b[0] >= 1.5 * il]
        for g in self.glyphs("tuplet_", min_score=0.4):
            n = TUPLET_N.get(g.cls)
            if n is None:
                continue
            br = None
            for b in brackets:
                if b[0] - 0.5 * il <= g.cx <= b[2] + 0.5 * il and b[1] - 1.0 * il <= g.cy <= b[3] + 1.0 * il:
                    br = b
                    break
            self.tuplet_glyphs.append((g, n, br))
        # a bracket whose number is gone (cut by the band edge, missed):
        # still a tuplet of the notes under it
        used = {id(br) for _, _, br in self.tuplet_glyphs if br is not None}
        self.free_brackets = [b for b in brackets if id(b) not in used]

    # ------------------------------------------------------------------ measures
    def _measure_bounds(self):
        """[(x0, x1, left bar dict or None, right bar dict or None)]"""
        il = self.il
        sx0 = min(s.x0 for s in self.sys.staves)
        sx1 = max(s.x1 for s in self.sys.staves)
        bars = [b for b in self.bars if b["x"] > sx0 + 0.8 * il or b["rep_right"]]
        # a barline before any music (system start line, start repeat after the clef/key)
        fx = min(self.first_x.values()) if self.first_x else sx1
        bounds = []
        left = None
        x = sx0
        lead = [b for b in bars if b["x1"] < fx]
        for b in lead:
            left = b
            x = b["x"]
        rest = [b for b in bars if b["x1"] >= fx]
        for b in rest:
            bounds.append((x, b["x"], left, b))
            left, x = b, b["x"]
        if sx1 - x > 2 * il:
            bounds.append((x, sx1, left, None))
        return bounds

    def _measures(self, res):
        il = self.il
        st = self.sys.staves
        state = self.state
        res.clefs = [self.init_clef[s] for s in range(self.n)]
        res.printed_clefs = [self.printed_clef[s] for s in range(self.n)]
        x_first = min(self.first_x.values()) if self.first_x else 1e9
        k0 = [kc for kc in self.key_changes if kc[0] < x_first]
        res.key = k0[-1][1] if k0 else state.get("fifths")
        res.printed_key = bool(k0)
        t0 = [tc for tc in self.time_changes if tc[0] < x_first and tc[1] is not None]
        if t0:
            res.time, res.time_symbol, res.printed_time = t0[-1][1], t0[-1][2], True
        else:
            res.time = tuple(state["time"]) if state.get("time") else None
            res.time_symbol = state.get("time_symbol")
        cur_time = res.time
        cur_key = res.key if res.key is not None else 0
        bounds = self._measure_bounds()
        pend_ties = {(int(s), int(d)): a for s, d, a in (state.get("ties") or [])}
        ottava_in = {int(k): v for k, v in (state.get("ottava") or {}).items()}
        endings_open = state.get("ending")
        measures = []
        for mi, (x0, x1, lb, rb) in enumerate(bounds):
            m = Measure(x0=x0, x1=x1)
            # time / key changes at the start of this measure
            for (xt, t, sym, xe, sure, cands) in self.time_changes:
                if (mi == 0 and xt < x1 and xt < x_first) or (mi > 0 and x0 - 0.5 * il <= xt < x1
                                                                and xt < self._first_x_in(x0, x1)):
                    if t is not None:
                        m.time, m.time_symbol = t, sym
                        cur_time = t
                    m.ts_unsure = None if sure else (t, cands)
            for (xa, f, xe) in self.key_changes:
                if mi > 0 and x0 - 0.5 * il <= xa < x1 and xa < self._first_x_in(x0, x1):
                    m.key = f
                    cur_key = f
            if mi == 0:
                m.time = m.time if res.printed_time else None
            m.nominal = F(4 * cur_time[0], cur_time[1]) if cur_time else None
            m.cur_time = tuple(cur_time) if cur_time else None
            if lb is not None:
                if lb["rep_right"]:
                    m.rep_start = True
                    m.left_bar = "heavy-light" if lb["style"] in ("heavy-light", "heavy") else None
            if rb is not None:
                m.right_bar = rb["style"]
                if rb["rep_left"]:
                    m.rep_end = True
            # clef changes inside (and courtesy clefs at the end)
            for s in range(self.n):
                for (cx, cx0, cl, g) in self.clef_list.get(s, []):
                    if x0 < cx <= x1 + 0.5 * il and not (mi == 0 and cx < self.first_x.get(s, 1e9)):
                        if mi == 0 and cx < x_first:
                            continue
                        m.clefs.append((s + 1, cx, cl))
            measures.append(m)
        # ---- events per measure
        chord_events = []
        for c in self.chords:
            e = self._chord_event(c)
            if e is not None:
                chord_events.append(e)
        rest_events = [self._rest_event(r) for r in self.rest_objs]
        self._rest_staff_by_column(chord_events, rest_events)
        all_events = chord_events + rest_events
        for e in all_events:
            mi = self._measure_index(bounds, e.x)
            if mi is None:
                continue
            m = measures[mi]
            if e.grace:
                m.graces.append(e)
            else:
                m.events.append(e)
        # ---- pitches, measure by measure (accidentals carry through the bar)
        ties_out = []
        for mi, m in enumerate(measures):
            carry = {}
            evs = sorted(m.events + m.graces, key=lambda e: e.x)
            # one accidental before a unison of two voices (heads side by side)
            # serves both heads
            uni = {}
            hs = [n.gid for e in evs if e.kind == "chord" for n in e.notes]
            for h in hs:
                if h.acc is None:
                    continue
                for o in hs:
                    if o is not h and o.acc is None and o.staff == h.staff and o.step == h.step                             and 0 < o.x - h.x <= 1.6 * self.il and bool(o.small) == bool(h.small):
                        uni[id(o)] = h.acc
            for e in evs:
                if e.kind != "chord":
                    continue
                for n in e.notes:
                    h = n.gid
                    s = h.staff
                    clef = self.clef_at(s, h.x)
                    dia = bottom_diatonic(clef) + h.step
                    step, octave = STEPS[dia % 7], dia // 7
                    key = self.key_at(h.x)
                    if h.acc is not None:
                        alter = ACC_ALTER[h.acc[0]]
                        n.acc = ACC_XML[h.acc[0]]
                        carry[(s, dia)] = alter
                        n.psrc = "acc"
                    elif id(h) in uni:
                        alter = ACC_ALTER[uni[id(h)][0]]
                        carry[(s, dia)] = alter
                        n.psrc = "unison"
                    elif (s, dia) in carry:
                        alter = carry[(s, dia)]
                        n.psrc = "carry"
                    elif isinstance(h.tie_from, Head) and h.tie_from.note is not None:
                        alter = h.tie_from.note.alter
                        n.psrc = "tie"
                    elif h.tie_from == "in" and (s, dia) in pend_ties:
                        alter = pend_ties[(s, dia)]
                        n.psrc = "tie"
                    elif mi == 0 and (s, dia) in pend_ties and h.tie_from is None and self._is_first_on_staff(e, m):
                        alter = pend_ties[(s, dia)]
                        h.tie_from = "in"
                        n.psrc = "tie"
                    else:
                        alter = key_alter(step, key)
                        n.psrc = "key"
                    sh = self.ottava_at(s, h.x)
                    n.step, n.octave, n.alter = step, octave + sh, alter
                    n.ottava = sh
                    n.sstep = h.step
                    h.note = n
                    n.tie_start = h.tie_to is not None
                    n.tie_stop = h.tie_from is not None
                    if h.tie_to == "out":
                        ties_out.append((s, dia, alter))
        # ---- voices, candidates, solve
        for m in measures:
            m.all_events = list(m.events)
        for mi, m in enumerate(measures):
            self._solve_measure(m, mi, len(measures), res)
        # no time signature printed or carried: the bars of a system share
        # one, so the length most of them read is the meter; solve again
        if measures and all(m.nominal is None for m in measures):
            t_inf = self._infer_meter(measures)
            if t_inf:
                L = F(4 * t_inf[0], t_inf[1])
                res.time, res.time_inferred = t_inf, True
                res.log.append(f"time signature inferred from the bars: {t_inf[0]}/{t_inf[1]}")
                for mi, m in enumerate(measures):
                    m.nominal, m.cur_time = L, t_inf
                    m.events = list(m.all_events)
                    self._solve_measure(m, mi, len(measures), res)
        self._settle_meters(measures, res)
        # graces: attach to principals; MusicXML beam tags per beam group
        for m in measures:
            self._attach_graces(m)
            self._beam_tags(m)
        # drop empty measures (between a prefix and the system's own start)
        measures = [m for m in measures if m.events or m.graces]
        # endings (volta brackets)
        self._endings(measures, endings_open)
        res.measures = measures
        self._pitch_conf(measures)
        # ---- the state for the next system
        last_clefs = []
        for s in range(self.n):
            last_clefs.append(self.clef_at(s, 1e9))
        fx = res.key
        for (xa, f, xe) in self.key_changes:
            fx = f
        # the meter in force at the system's end (or a courtesy time
        # signature after its last bar)
        tm, tsym = res.time, res.time_symbol
        for m in measures:
            if m.time:
                tsym = m.time_symbol
            if m.cur_time:
                tm = tuple(m.cur_time)
        x_end = measures[-1].x1 if measures else -1e9
        for (xt, t, sym, xe, sure, cands) in self.time_changes:
            if t is not None and xt >= x_end - 0.5 * self.il:
                tm, tsym = t, sym
        self.state_out = {"clefs": last_clefs, "fifths": fx, "time": tm, "time_symbol": tsym,
                          "ties": ties_out, "ottava": self.ottava_out,
                          "ending": getattr(self, "ending_out", None),
                          "meters": getattr(self, "meters_out", []),
                          "meter_unsure": getattr(self, "meter_unsure_out", False)}
        return res

    def clef_score_at(self, s, x):
        """How sure the clef in force at x on staff s is: its glyph's score
        (a clef carried from the previous system: 0.9; none known: 0.5)."""
        g = None
        lst = self.clef_list.get(s, [])
        fx = self.first_x.get(s, 1e9)
        for (cx, x0, cl, gg) in lst:
            if cx < x or (cx < fx and g is None):
                g = gg
        if g is not None:
            return float(g.score)
        return 0.9 if (self.state.get("clefs") or []) else 0.5

    def _pitch_conf(self, measures):
        """Each note's pitch confidence (Note.pconf, see pitch_conf): how
        likely its sounding pitch is right. Its features stay in Note.pfeat."""
        for m in measures:
            notes = [n for e in m.events if e.kind == "chord" for n in e.notes]
            notes += [n for e in m.events for g in e.graces for n in g.notes]
            notes += [n for g in m.graces for n in getattr(g, "notes", [])]
            for n in notes:
                h = n.gid
                if not isinstance(h, Head):
                    continue
                f = {"head": float(h.g.score),
                     "frac": abs(h.stepf - h.step) if h.stepf is not None else 0.0,
                     "acc": float(h.acc[2]) if n.psrc == "acc" and h.acc is not None and len(h.acc) > 2 else None,
                     "clef": self.clef_score_at(h.staff, h.x),
                     "out": h.stepf is not None and not (-1.6 <= h.stepf <= 9.6),
                     "bar": float(m.conf)}
                n.pfeat = f
                n.pconf = pitch_conf(n.psrc, f)

    def _settle_meters(self, measures, res):
        """A time signature the net did not read for sure (a font it does not
        know: Hiromi's "Delusion" changes 7/8, 6/8, 3/8, 4/8, 3/4, 4/4 bar by
        bar in a jazz hand, its 6 read as a 9, its 7 not seen at all) leaves
        the meter to the notes. From the first such system on, a bar that does
        not fit the meter carried in takes the one its notes read best in: the
        digits' readings, a meter the piece used before, or the length its
        notes add up to. Changing costs little where a time signature is seen
        and more where none is (a bar short of the meter stays short)."""
        unsure = bool(self.state.get("meter_unsure")) or any(m.ts_unsure is not None for m in measures)
        vocab = [tuple(t) for t in (self.state.get("meters") or [])]

        def learn(t):
            if t and tuple(t) not in vocab:
                vocab.append(tuple(t))
        self.meters_out, self.meter_unsure_out = vocab, unsure
        if not unsure:
            for m in measures:
                learn(m.cur_time)
            return
        carry = tuple(self.state["time"]) if self.state.get("time") else None
        if carry is None and measures and measures[0].cur_time:
            carry = tuple(measures[0].cur_time)       # read at the piece's start, or inferred
        for i, m in enumerate(measures):
            if m.time and m.ts_unsure is None:          # read for sure
                carry = tuple(m.time)
                learn(carry)
                continue
            seen = m.ts_unsure is not None
            t_read, cands = m.ts_unsure if seen else (None, [])
            if carry and tuple(m.cur_time or ()) != carry:
                self._solve_span(measures, [i], res, carry)
            # a bar that reads in the meter only by bending its rhythm more
            # than a short bar would cost may take another meter: unless a
            # time signature inside the system marks a change, only one it
            # reads in flawlessly (bar 32 of Delusion: a 7/8 bar whose 7 went
            # unseen read in 6/8 with a dot dropped and two eighths halved)
            bent = carry and self._fits(m, seen) and m.cost > rhythm.C_SHORT
            # a time signature printed inside a system marks a change of meter
            # (bar 33 of Delusion: a 6/8, its 6 read as a 9, where the bar
            # also read in the 7/8 before it); one at a system's start may
            # restate the courtesy one at the end of the system before
            change = seen and i > 0
            if carry and self._fits(m, seen) and not bent and not change:
                if m.time and tuple(m.time) != carry:
                    m.time, m.time_symbol = None, None     # a reading the bar does not bear out
                learn(carry)
                continue
            pk, pn = (P_SEEN_KNOWN, P_SEEN_NEW) if seen else (P_HIDDEN_KNOWN, P_HIDDEN_NEW)
            opts = []

            def add(t, pen):
                if t and F(1, 2) <= F(4 * t[0], t[1]) <= 8 and all(o[0] != tuple(t) for o in opts):
                    opts.append((tuple(t), pen))
            stay = m.cost if carry and m.status != "unsolved" else None
            stay_status = m.status
            add(carry, P_PRINTED_SAME if change else 0.0)
            add(t_read, pk)
            for t in vocab:
                add(t, pk)
            for t in cands:
                add(t, pk if tuple(t) in vocab else pn)
            # the length the bar's notes add up to
            self._solve_span(measures, [i], res, None)
            L = F(m.length) if m.status != "unsolved" and m.length else None
            if L is not None and F(1, 2) <= L <= 8 and all(F(4 * o[0][0], o[0][1]) != L for o in opts):
                t = self._meter_of(L, cands, vocab)
                add(t, pk if t in vocab else pn)
            best, last = None, None
            for t, pen in opts:
                if t == carry and stay is not None:
                    cost, status = stay, stay_status
                else:
                    cost = self._solve_span(measures, [i], res, t)
                    last, status = t, m.status
                    if bent and not change and status:
                        continue
                if seen and "gap" in status:
                    # where a time signature stands, a voice skipping time
                    # says the meter is wrong (bar 86 of Delusion: a 6/8 read
                    # as 8/8 with a gap)
                    cost += rhythm.C_GAP
                if best is None or cost + pen < best[0] - 1e-9:
                    best = (cost + pen, t)
            if best is None:
                if carry:
                    self._solve_span(measures, [i], res, carry)
                continue
            t = best[1]
            if t != last:
                self._solve_span(measures, [i], res, t)
            if t != carry:
                m.time, m.time_symbol = t, (m.time_symbol if t == t_read else None)
                res.log.append(f"bar {i + 1}: " + (f"time signature read {t_read[0]}/{t_read[1]}" if t_read
                               else "time signature unread" if seen else "no time signature seen")
                               + f"; it reads best in {t[0]}/{t[1]}")
            elif m.time and tuple(m.time) != t:
                m.time, m.time_symbol = None, None
            carry = t
            learn(t)
        if measures and measures[0].cur_time:
            res.time = tuple(measures[0].cur_time)

    def _solve_span(self, measures, span, res, t):
        """Solve bars `span` in meter t (None: free); their total cost."""
        cost = 0.0
        for k in span:
            m = measures[k]
            m.nominal = F(4 * t[0], t[1]) if t else None
            m.cur_time = tuple(t) if t else None
            m.events = list(m.all_events)
            self._solve_measure(m, k, len(measures), res)
            cost += m.cost
        return cost

    @staticmethod
    def _fits(m, seen=False):
        """The bar reads in its meter. A voice skipping time is a misread
        rest, not another meter, unless a time signature stands there."""
        bad = ("short bar", "overfull", "gap") if seen else ("short bar", "overfull")
        return m.status != "unsolved" and not any(w in m.status for w in bad)

    @staticmethod
    def _meter_of(L, cands, vocab=()):
        """A plausible time signature for a bar of L quarters: one of the
        digits' readings if it fits, else in eighths (odd, or the digits or
        the piece's meters say eighths), else in quarters; None for a length
        no common meter has."""
        for a, b in cands:
            if F(4 * a, b) == L:
                return (a, b)
        e = 2 * L
        if e.denominator != 1 or e < 1:
            return None
        e = int(e)
        if e > 12:
            return None              # longer bars are read from their digits only
        if e % 2 or any(b == 8 for _, b in list(cands) + list(vocab)):
            return (e, 8)
        return (e // 2, 4)

    def _infer_meter(self, measures):
        """(num, den) from the lengths the bars of the system read freely, or
        None. The first bar of a piece may be a pickup."""
        from collections import Counter
        lens = []
        for mi, m in enumerate(measures):
            if m.status == "unsolved" or m.length is None or not m.events:
                continue
            if mi == 0 and not self.state.get("seen") and len(measures) > 1:
                continue
            L = F(m.length)
            if 1 <= L <= 8 and (2 * L).denominator == 1:
                lens.append((L, m.cost))
        if not lens:
            return None
        cnt = Counter(L for L, _ in lens)
        best = max(cnt, key=lambda L: (cnt[L], -sum(c for L2, c in lens if L2 == L), L))
        if 2 * cnt[best] < len(lens) and len(lens) > 2:
            return None
        if best.denominator == 2:
            return (int(2 * best), 8)
        L = int(best)
        if L in (3, 6) and self._compound_beaming(measures):
            return (2 * L, 8)
        return (L, 4)

    def _compound_beaming(self, measures):
        """Eighth-note beam groups mostly of 3: a compound meter."""
        from collections import Counter
        sizes = Counter()
        for m in measures:
            groups = {}
            for e in m.events:
                if e.kind == "chord" and e.beam_group is not None and e.beams == 1 and not e.tuplet:
                    groups.setdefault(e.beam_group, []).append(e)
            for g in groups.values():
                sizes[len(g)] += 1
        return sizes[3] + sizes[6] > sizes[2] + sizes[4]

    def _first_x_in(self, x0, x1):
        xs = [h.x0 for h in self.heads if x0 < h.x < x1] + [r["x0"] for r in self.rest_objs if x0 < r["x"] < x1]
        return min(xs) if xs else x1

    def _is_first_on_staff(self, e, m):
        s = e.staff
        xs = [o.x for o in m.events if o.staff == s]
        return xs and e.x <= min(xs) + 0.5 * self.il

    def _measure_index(self, bounds, x):
        for i, (x0, x1, _, _) in enumerate(bounds):
            if x0 <= x < x1:
                return i
        return None

    # ------------------------------------------------------------------ events
    def _chord_event(self, c):
        il = self.il
        heads = c["heads"]
        s = c["stem"]
        e = Event(kind="chord")
        e.grace = bool(c["small"])
        kinds = [h.kind for h in heads]
        head = max(set(kinds), key=kinds.count)
        if s is not None:
            e.stem = s.dir
            e.stem_x = s.x
            e.stem_y = (s.y0, s.y1)
            e.beams = s.beams if s.beam is not None else 0
            e.flags = s.flags
            e.beam_group = s.beam if s.beam is not None and s.beams > 0 else None
            # the normally placed heads: left of an up stem, right of a down stem
            normal = [h for h in heads if (h.x < s.x) == (s.dir == "up")] or heads
        else:
            normal = heads
        e.x = float(np.median([h.x for h in normal]))
        e.x_left = float(min(h.x0 for h in normal))
        e.y = float(np.mean([h.y for h in heads]))
        staves = [h.staff for h in heads]
        top = max(staves.count(k) for k in set(staves))
        best = sorted(k for k in set(staves) if staves.count(k) == top)
        # a chord with as many heads on two staves: the staff its stem runs to
        e.staff = (best[-1] if s is not None and s.dir == "down" else best[0]) + 1
        e.dots = max(h.dots for h in heads)
        for h in heads:
            n = Note(staff=h.staff + 1, x=h.x, y=h.y, head=h.kind, gid=h, conf=h.g.score)
            e.notes.append(n)
        e.conf = float(min(h.g.score for h in heads))
        e.gid = [h.g.gid for h in heads]
        # written duration candidates
        nb = max(e.beams, e.flags)
        if head in ("black",):
            base_t = type_of_beams(nb)
        elif head == "half":
            base_t = "half"
        elif head == "whole":
            base_t = "whole"
        else:
            base_t = "breve"
        e.head = head
        ev = {"beamed": e.beams > 0, "flags": e.flags, "flag_score": s.flag_score if s is not None else 0.0,
              "beam_cut": bool(s is not None and e.beams > 0 and self._at_cut(s)),
              "stem_cut": bool(s is not None and self._stem_cut(s)),
              "head_score": float(np.mean([h.g.score for h in heads])),
              "dot_score": max([h.dot_score for h in heads] + [0.0])}
        if e.dots == 0:
            ev["dot_room_blank"] = all(self._dot_room_blank(h.x1, h.y) for h in heads)
        e.cands = self._cands(base_t, e.dots, head, ev)
        if e.grace:
            e.grace_slash = self._grace_slash(e)
        return e

    def _cands(self, base_t, dots, head, ev):
        """[Cand]: the reading as detected (cost 0) and its plausible misreads,
        each costed by what it would take the detector to have missed:
        a secondary beam miscounted (3), a flag missed on a plain stem (5) or a
        flag read where there is none (2 + 3 x its score), a hollow/filled
        head confusion (4-4.5, x the head's score), a dot missed (2.5) or a
        dot read where there is none (1 + 2.5 x its score)."""
        out = [Cand(TYPE_DUR[base_t], dots, 0.0, "read")]
        i = TYPES.index(base_t)
        hs = min(1.0, max(0.3, ev.get("head_score", 1.0)))
        alt = []
        if head == "black":
            nb = TYPES.index(base_t) - 3
            if ev.get("stem_cut") and not ev.get("beam_cut"):
                # the stem runs off the chunk (band cut / image edge): its beams
                # or flags may all be beyond the edge
                for k, c in ((1, 0.2), (2, 0.3), (3, 0.5)):
                    if i + k < len(TYPES):
                        alt.append((TYPES[i + k], dots, c, f"beam+{k} (stem cut)"))
                if nb >= 1:
                    alt.append((TYPES[i - 1], dots, 3.0, "beam-1"))
                if nb == 0:
                    alt.append(("half", dots, 1.0 + 3.0 * hs, "head half"))
            elif ev.get("beamed") and ev.get("beam_cut"):
                # the beams run into the chunk's band edge: more may be cut away
                for k, c in ((1, 0.5), (2, 1.0)):
                    if i + k < len(TYPES):
                        alt.append((TYPES[i + k], dots, c, f"beam+{k} (cut)"))
                if nb >= 2:
                    alt.append((TYPES[i - 1], dots, 3.0, "beam-1"))
            elif ev.get("beamed"):
                if i + 1 < len(TYPES):
                    alt.append((TYPES[i + 1], dots, 3.0, "beam+1"))
                if nb >= 2:
                    alt.append((TYPES[i - 1], dots, 3.0, "beam-1"))
            elif nb >= 1:          # flagged
                if i + 1 < len(TYPES):
                    alt.append((TYPES[i + 1], dots, 3.0, "flag+1"))
                fs = min(1.0, max(0.3, ev.get("flag_score", 1.0)))
                alt.append((TYPES[i - 1], dots, 3.0 if nb >= 2 else 2.0 + 3.0 * fs, "flag-1"))
            else:                  # a plain stem (or no stem): quarter
                alt.append(("eighth", dots, 5.0, "flag missed"))
                alt.append(("half", dots, 1.0 + 3.0 * hs, "head half"))
        elif head == "rest":
            # whole and half rests differ only by the side of their line;
            # the other rest shapes are distinct glyphs
            def rc(t1, t2):
                return 1.0 + 2.0 * hs if {t1, t2} == {"whole", "half"} else 1.5 + 2.5 * hs
            if i + 1 < len(TYPES):
                alt.append((TYPES[i + 1], dots, rc(base_t, TYPES[i + 1]), "rest+1"))
            if i - 1 >= 1:
                alt.append((TYPES[i - 1], dots, rc(base_t, TYPES[i - 1]), "rest-1"))
        elif head == "half":
            alt.append(("quarter", dots, 1.0 + 3.0 * hs, "head black"))
            alt.append(("whole", dots, 1.5 + 3.0 * hs, "head whole"))
        elif head == "whole":
            alt.append(("half", dots, 1.0 + 3.0 * hs, "head half"))
        if dots < 2:
            # a dot the detector missed leaves its ink; none where it would sit
            alt.append((base_t, dots + 1, 6.0 if ev.get("dot_room_blank") else 2.5, "dot+1"))
        if dots > 0:
            ds = min(1.0, max(0.3, ev.get("dot_score", 1.0)))
            alt.append((base_t, dots - 1, 1.0 + 2.5 * ds, "dot-1"))
        for t, d, c, why in alt:
            out.append(Cand(TYPE_DUR[t], d, c, why))
        return out

    def _dot_room_blank(self, x1, y):
        """No ink where an augmentation dot right of a head (or rest) ending at
        x1, centred on row y, would sit (its own space or the one above or
        below), staff and ledger lines aside."""
        il = self.il
        img = self.d.image
        if img is None:
            return False
        H, W = img.shape[:2]
        xa, xb = int(round(x1 + 0.15 * il)), int(round(x1 + 1.6 * il))
        ya, yb = int(round(y - 0.8 * il)), int(round(y + 0.8 * il))
        xa, xb, ya, yb = max(0, xa), min(W, xb), max(0, ya), min(H, yb)
        if xb - xa < 3 or yb - ya < 3:
            return False
        dark = img[ya:yb, xa:xb] < 128
        for name in ("staff_line", "ledger_line", "slur", "tie"):
            m = self.bin(name, 0.3)
            if m is not None and m.shape == img.shape[:2]:
                lm = m[ya:yb, xa:xb]
                lm = cv2.dilate(lm.astype(np.uint8), np.ones((3, 1), np.uint8)) > 0
                dark &= ~lm
        # ink another symbol explains (the next note's accidental or head)
        for g in self.d.glyphs:
            if g.score < 0.35 or g.cls.startswith("dot") or g.x1 < xa or g.x0 > xb or g.y1 < ya or g.y0 > yb:
                continue
            ga, gb = int(max(xa, math.floor(g.x0))), int(min(xb, math.ceil(g.x1)))
            gc, gd = int(max(ya, math.floor(g.y0))), int(min(yb, math.ceil(g.y1)))
            if gb > ga and gd > gc:
                dark[gc - ya:gd - ya, ga - xa:gb - xa] = False
        if self.bin("staff_line", 0.3) is None:
            return False
        return int(dark.sum()) < 0.06 * il * il

    def _grace_slash(self, e):
        il = self.il
        for g in self.glyphs("grace_slash", min_score=0.3):
            if e.stem_x is not None and abs(g.cx - e.stem_x) < 1.0 * il and \
                    e.stem_y[0] - 0.5 * il <= g.cy <= e.stem_y[1] + 0.5 * il:
                return True
        return False

    def _rest_staff_by_column(self, chords, rests):
        """A rest between two staves belongs to the one whose voice on that
        side is free in its column: above a staff it would be the upper voice,
        below one the lower. When the nearer staff's chord in the column takes
        that voice (stem up for a rest above, down for one below) and the
        other staff's voice on the rest's side is free, the rest is the other
        staff's (a lower voice's rest pushed far below its staff)."""
        il = self.il
        st = self.sys.staves
        for r in rests:
            s = r.staff - 1
            if st[s].top_at(r.x) - 0.5 * il < r.y < st[s].bottom_at(r.x) + 0.5 * il:
                continue
            # (a rest drawn over its staff's lines is that staff's)
            hh = getattr(r, "h", 0.0) / 2
            if r.y - hh < st[s].bottom_at(r.x) - 0.2 * il and r.y + hh > st[s].top_at(r.x) + 0.2 * il:
                continue
            above = r.y < st[s].top_at(r.x)
            n = s - 1 if above else s + 1
            if not (0 <= n < len(st)):
                continue

            def col(k, d):
                return any(c.staff == k + 1 and c.stem == d and not c.grace and abs(c.x - r.x) <= 0.8 * il
                           for c in chords)
            if col(s, "up" if above else "down") and not col(n, "down" if above else "up"):
                r.staff = n + 1

    def _rest_event(self, r):
        e = Event(kind="rest")
        g = r["g"]
        e.staff = r["staff"] + 1
        e.x = g.cx
        e.x_left = g.x0
        e.y = g.cy
        e.h = g.h
        e.dots = r["dots"]
        e.conf = g.score
        e.gid = [g.gid]
        e.rest_type = r["type"]
        e.multi = r["multi"]
        # how far it sits outside the system (above the top staff, below the
        # bottom one), in spaces: past ~3 it may be a neighbour system's rest
        st = self.sys.staves
        e.outside = max(0.0, st[0].top_at(g.cx) - g.cy, g.cy - st[-1].bottom_at(g.cx)) / self.il
        ev = {"head_score": g.score, "dot_score": r.get("dot_score", 1.0)}
        if e.dots == 0:
            ev["dot_room_blank"] = self._dot_room_blank(g.x1, g.cy)
        e.cands = self._cands(r["type"], e.dots, "rest", ev)
        return e

    # ------------------------------------------------------------------ graces
    def _attach_graces(self, m):
        il = self.il
        for g in sorted(m.graces, key=lambda e: e.x):
            best = None
            for e in m.events:
                if e.kind != "chord" or e.staff != g.staff:
                    continue
                dx = e.x - g.x
                if 0 < dx <= 6 * il and (best is None or dx < best[0]):
                    best = (dx, e)
            if best is None:
                for e in m.events:
                    if e.staff != g.staff:
                        continue
                    dx = e.x - g.x
                    if 0 < dx and (best is None or dx < best[0]):
                        best = (dx, e)
            if best is None:
                continue
            p = best[1]
            g.principal = p
            g.voice = p.voice
            g.onset = p.onset
            g.dur = F(0)
            g.cand = g.cands[0]
            p.graces.append(g)
        for e in m.events:
            e.graces.sort(key=lambda g: g.x)

    def _beam_tags(self, m):
        from .musicxml import beam_tags
        groups = {}
        for e in m.events:
            e.beam_tags = []
            if e.kind == "chord" and e.beam_group is not None and e.beams > 0:
                groups.setdefault(e.beam_group, []).append(e)
            for g in e.graces:
                g.beam_tags = []
        for b, es in groups.items():
            es.sort(key=lambda e: e.x)
            if len(es) > 1:
                beam_tags(es)
        gg = {}
        for e in m.events:
            for g in e.graces:
                if g.beam_group is not None and g.beams > 0:
                    gg.setdefault(g.beam_group, []).append(g)
        for b, es in gg.items():
            es.sort(key=lambda e: e.x)
            if len(es) > 1:
                beam_tags(es)

    # ------------------------------------------------------------------ endings
    def _endings(self, measures, open_in):
        """Volta brackets: a bracket over bars, its left hook where the ending
        starts (none: it continues from the previous system), its right hook
        where it stops (none: discontinue, or it runs on into the next system).
        Its number: the ending closed by a backward repeat is the first, the
        one after it the second (the printed digit is not read)."""
        il = self.il
        brm = self.bin("ending_bracket")
        spans = []
        if brm is not None:
            comps, lab = _components(brm, 6)
            for x, y, w, h, a, i in comps:
                if w < 2 * il:
                    continue
                sub = lab[y:y + h, x:x + w] == i
                k = max(1, int(0.35 * il))
                lh = np.nonzero(sub[:, :k].any(1))[0]
                rh = np.nonzero(sub[:, -k:].any(1))[0]
                left = len(lh) > 0 and lh.max() - lh.min() >= 0.8 * il
                right = len(rh) > 0 and rh.max() - rh.min() >= 0.8 * il
                spans.append((x, x + w, y, left, right))
        spans.sort()
        self.ending_out = None
        prev_num = int(open_in) if open_in else None
        sys_r = self._sys_right()
        for k, (bx0, bx1, by, lhook, rhook) in enumerate(spans):
            ms = [m for m in measures if m.x1 > bx0 + 0.5 * il and m.x0 < bx1 - 0.5 * il]
            if not ms:
                continue
            cont = not lhook and k == 0 and open_in and ms[0] is measures[0]
            if cont:
                num = int(open_in)
            elif any(m.rep_end for m in ms):
                num = 1
            elif prev_num == 1:
                num = 2
            elif prev_num is not None:
                num = prev_num + 1
            else:
                num = 1 if any(m.rep_end for m in ms) else 2
            prev_num = num
            last = ms[-1]
            if rhook or last.rep_end:
                stop = "stop"
            elif bx1 >= sys_r - 1.0 * il and last is measures[-1]:
                stop = None
                self.ending_out = num
            else:
                stop = "discontinue"
            if ms[0] is last:
                last.ending = (str(num), not cont, stop)
            else:
                ms[0].ending = (str(num), not cont, None)
                last.ending = (str(num), False, stop)

    # ------------------------------------------------------------------ voices + solving
    def _solve_measure(self, m, mi, n_meas, res):
        il = self.il
        evs = m.events
        # measure rests: a whole rest alone in its staff, or a multi-rest
        for e in evs:
            e.measure_rest = False
        by_staff = {}
        for e in evs:
            by_staff.setdefault(e.staff, []).append(e)
        for s, es in by_staff.items():
            for e in es:
                if e.kind == "rest" and (getattr(e, "multi", False) or e.rest_type in ("whole", "breve")):
                    others = [o for o in es if o is not e and abs(o.x - e.x) > 0.5 * il]
                    # alone, or other events belong to another voice (overlap in x with it)
                    if not others:
                        e.measure_rest = True
                    elif getattr(e, "multi", False):
                        e.measure_rest = True
                    elif e.rest_type == "breve" and m.nominal is not None and m.nominal <= 8:
                        # a breve rest is a whole bar's rest of its voice (4/2, 2/1, ...)
                        e.measure_rest = True
        solvable = [e for e in evs if not e.measure_rest]
        L_nom = m.nominal
        # short-bar allowance
        first_piece = (mi == 0 and not self.state.get("seen"))
        last_sys = (mi == n_meas - 1)
        short_cost = rhythm.C_SHORT_PICKUP if first_piece else rhythm.C_SHORT_EDGE if (
            last_sys or m.rep_start or m.rep_end or m.right_bar in ("light-light", "light-heavy")) else rhythm.C_SHORT
        Lt = rhythm.ticks(L_nom) if L_nom else None
        beat = self._beat_ticks(m)

        def attempt(split, flip=frozenset()):
            chains = self._voice_chains(m, split, flip)
            sev, groups = self._solver_input(m, solvable, chains)
            chain_staff = {e.chain: e.staff for e in solvable}
            sols = rhythm.solve(sev, len(chains), groups, Lt, il, short_cost=short_cost, chain_staff=chain_staff,
                                anchored=self._anchored(solvable), beat=beat, n_alt=N_SOLS) if sev else []
            if sols and Lt is not None and sols[0].cost > C_OVERFULL:
                # fitting the time signature takes more changes than a bar
                # longer than it costs (a meter not in force, a missed change)
                free = rhythm.solve(sev, len(chains), groups, None, il, chain_staff=chain_staff,
                                    anchored=self._anchored(solvable), max_len=rhythm.ticks(32), beat=beat,
                                    n_alt=N_SOLS)
                free = [s_ for s_ in free if s_.length > Lt]
                for s_ in free:
                    s_.cost += C_OVERFULL
                    s_.details.append("overfull")
                if free and free[0].cost < sols[0].cost:
                    sols = sorted(sols + free, key=lambda s_: s_.cost)
            if not sols and sev:
                # nothing consistent within the time signature: let the bar be as long as it reads
                sols = rhythm.solve(sev, len(chains), groups, None, il, chain_staff=chain_staff,
                                    anchored=self._anchored(solvable), max_len=rhythm.ticks(32), beat=beat,
                                    n_alt=N_SOLS)
                for s_ in sols:
                    s_.cost += C_OVERFULL
                    s_.details.append("overfull")
            return sols, sev, groups

        sols, sev, groups = attempt(())
        best_split = ()
        # a second voice that never shares a column with the first (it enters
        # late, after a hidden rest) reads as one voice; when that reading
        # needs changes, try the staff as an up-stem and a down-stem voice.
        cost0 = sols[0].cost if sols else 1e9
        if cost0 > C_SPLIT + rhythm.C_LATE:
            for st in self._splittable(m):
                sols2, sev2, groups2 = attempt((st,))
                if sols2:
                    for s_ in sols2:
                        s_.cost += C_SPLIT
                        s_.details.append("split voices")
                    if sols2[0].cost < cost0 - 1e-9:
                        sols, sev, groups, cost0, best_split = sols2, sev2, groups2, sols2[0].cost, (st,)
            if best_split:
                sols = sorted(sols, key=lambda s_: s_.cost)
        # a stemless note (or rest) with nothing in its column was put in the
        # upper voice by guess: when the reading needs changes, try it in the
        # lower voice (one at a time, keeping what helps)
        best_flip = frozenset()
        if cost0 > 1.0:
            # best improvement first: a guess flipped on its own may fix the
            # bar where flipping another one first only helps a little
            self._voice_chains(m, best_split)
            todo = [id(e) for e in list(self._vc_guess)[:4]]
            while todo and cost0 > 1e-9:
                found = None
                for k in todo:
                    fl = best_flip | {k}
                    sols2, sev2, groups2 = attempt(best_split, fl)
                    if sols2 and sols2[0].cost < cost0 - 0.5 and (found is None or sols2[0].cost < found[0]):
                        found = (sols2[0].cost, k, sols2, sev2, groups2)
                if found is None:
                    break
                cost0, k, sols, sev, groups = found
                best_flip = best_flip | {k}
                todo.remove(k)
        self._voice_chains(m, best_split, best_flip)
        if sols:
            best = sols[0]
            self._apply(m, sev, best, groups)
            m.cost = best.cost
            gap = (sols[1].cost - best.cost) if len(sols) > 1 else 20.0
            m.conf = float(1 - math.exp(-max(0.0, gap) / 3.0)) * (1.0 if best.cost < 3 else math.exp(-(best.cost - 3) / 6))
            m.status = ";".join(sorted(set(best.details)))
            m.alternatives = [self._alt_summary(m, sev, s_, groups) for s_ in sols[1:4]]
            m.readings, m.solver_input = distinct_readings(sev, sols), (sev, groups)
            m.length = F(best.length, rhythm.TPQ)
        else:
            m.readings, m.solver_input = [], None
            m.length = L_nom if L_nom else F(4)
            m.cost = 0.0 if not sev else 30.0
            m.conf = 1.0 if not sev else 0.0
            if sev:
                self._fallback_timing(m, sev)
                m.status = "unsolved"
        if L_nom and not sev:
            m.length = L_nom
        if m.length is None or m.length == 0:
            m.length = L_nom or F(4)
        if L_nom and m.length < L_nom and mi == 0 and not self.state.get("seen"):
            m.pickup = True
        for e in evs:
            if e.measure_rest:
                e.onset = F(0)
                e.dur = m.length
                e.cand = Cand(TYPE_DUR["whole"], 0, 0.0, "measure rest")
        self._number_voices(m)

    def _splittable(self, m):
        """Staves read as one voice whose chords have stems both ways."""
        meta = getattr(self, "_chain_meta", None) or []
        out = []
        for name, s, ch in meta:
            if name != "single":
                continue
            dirs = {e.stem for e in ch if e.kind == "chord" and e.stem}
            if len(dirs) == 2:
                out.append(s)
        return out

    def _fallback_timing(self, m, sev):
        """No consistent reading at all: each chain plays its events one after
        the other as read (never leaves an event without a time)."""
        cur = {}
        for se in sorted(sev, key=lambda se: se.x):
            e = se.ev
            t = cur.get(se.chain, F(0))
            e.cand = e.cands[0]
            e.onset, e.dur = t, e.cands[0].written
            e.tuplet, e.ratio, e.tuplet_pos = None, F(1), None
            cur[se.chain] = t + e.dur
        m.length = max([m.length or F(0)] + list(cur.values()))

    def _anchored(self, evs):
        il = self.il
        if not evs:
            return {}
        x_first = min(e.x for e in evs)
        lim = x_first + 0.6 * il
        # a head pushed aside by the first one (or pushing it) is in the first
        # column too, and so is whatever lines up with it on the other staves
        for e in evs:
            if e.x <= x_first + 3.0 * il and e.x + 0.6 * il > lim:
                xa = self._pushed_x(e, evs)
                if xa is not None and xa <= x_first + 0.6 * il:
                    lim = e.x + 0.6 * il
        out = {}
        for e in sorted(evs, key=lambda e: e.x):
            if e.chain not in out:
                out[e.chain] = e.x <= lim
        return out

    def _solver_input(self, m, evs, chains):
        sev = []
        groups = {}
        gid_of = {}
        ts = m.nominal
        compound = False
        ct = self._cur_time(m)
        if ct and ct[1] >= 8 and ct[0] % 3 == 0 and ct[0] > 3:
            compound = True
        # detected tuplet numbers -> groups of events
        hints = self._tuplet_hints(m, evs)
        for k, hint in enumerate(hints):
            gkey = ("t", k)
            if hint.num is None:
                # a bracket without its number: the units under it tell the ratio
                ws = [c.written for e in hint.events for c in e.cands[:1]]
                units = sum(ws) / min(ws)
                opts = [rhythm.GroupOpt(1, None, 2.5)]
                if units.denominator == 1:
                    nu = int(units)
                    if nu % 3 == 0:
                        opts.append(rhythm.GroupOpt(F(2, 3), (3, 2), 0.5))
                    if nu in (5, 10):
                        opts.append(rhythm.GroupOpt(F(4, 5), (5, 4), 1.0))
                    if nu == 7:
                        opts.append(rhythm.GroupOpt(F(4, 7), (7, 4), 1.0))
                    if nu in (2, 4) and compound:
                        opts.append(rhythm.GroupOpt(F(3, 2), (2, 3), 1.0))
                if len(opts) == 1:
                    continue
            else:
                opts = [rhythm.GroupOpt(F(b, a), (a, b) if a != b else None, c)
                        for a, b, c in tuplet_options(hint.num, compound)]
                if not any(o.tuplet is None for o in opts):
                    opts.append(rhythm.GroupOpt(1, None, 5.0))
            groups[gkey] = opts
            for e in hint.events:
                gid_of[id(e)] = gkey
        # beam groups that might be unmarked tuplets
        bg = {}
        for e in evs:
            if e.beam_group is not None and id(e) not in gid_of:
                bg.setdefault(e.beam_group, []).append(e)
        digits = self.glyphs("fingering", "tuplet_", min_score=0.3)
        for b, es in bg.items():
            if len(es) < 2 or len({e.chain for e in es}) > 1:
                continue
            es = sorted(es, key=lambda e: e.x)
            ws = [c.written for e in es for c in e.cands[:1]]
            u = min(ws)
            tot = sum(ws)
            units = tot / u
            extra = 0.0
            if units.denominator == 1 and int(units) % 3:
                # a rest of the voice just before or after the group can be
                # part of an unmarked triplet (8th rest + two beamed 8ths)
                r = self._group_rest(es, evs, gid_of, u, tot)
                if r is not None:
                    es = sorted(es + [r], key=lambda e: e.x)
                    tot += r.cands[0].written
                    units = tot / u
                    extra = 0.5
            # a digit over the middle of the group, past its beam (a tuplet
            # number the network took for a fingering, or scored low)
            hint = 2.0 if self._digit_over(es, digits) else 0.0
            opts = [rhythm.GroupOpt(1, None, 0.0)]
            if units.denominator == 1:
                nu = int(units)
                if nu % 3 == 0:
                    opts.append(rhythm.GroupOpt(F(2, 3), (3, 2), 3.5 + extra - hint))
                if nu in (5, 10):
                    opts.append(rhythm.GroupOpt(F(4, 5), (5, 4), 4.5 + extra - hint))
                if nu == 7:
                    opts.append(rhythm.GroupOpt(F(4, 7), (7, 4), 5.0 + extra - hint))
                if nu in (2, 4) and compound:
                    opts.append(rhythm.GroupOpt(F(3, 2), (2, 3), 5.0 + extra))
            if len(opts) > 1:
                gkey = ("b", b)
                groups[gkey] = opts
                for e in es:
                    gid_of[id(e)] = gkey
        for i, e in enumerate(evs):
            cands = [(rhythm.ticks(c.written), c.cost) for c in e.cands]
            drop = 8.0 if e.conf >= 0.9 else 4.0 + 4.0 * e.conf
            if self.d.source in ("truth", "toy"):
                drop = None
            if e.kind == "rest" and getattr(e, "outside", 0.0) > 3.0:
                # far outside the system: a neighbour system's rest let in by
                # the chunk layout, unless the rhythm needs it
                drop = 3.0 if drop is None else min(drop, 3.0)
            sev.append(rhythm.SEvent(i, e.chain, e.x, cands, gid_of.get(id(e)), e.staff, e, e.kind == "rest", drop,
                                     x_alt=self._pushed_x(e, evs)))
        return sev, groups

    def _group_rest(self, es, evs, gid_of, u, tot):
        """The rest of the group's voice right before (or after) a beam group
        whose units are no multiple of 3 when adding it makes them one."""
        il = self.il
        ch = es[0].chain
        xs = [e.x for e in es]
        reach = max(2.5 * il, 1.5 * (xs[-1] - xs[0]) / (len(xs) - 1))
        voice = sorted((e for e in evs if e.chain == ch and not e.grace), key=lambda e: e.x)
        i0, i1 = voice.index(es[0]), voice.index(es[-1])
        for k, ok in ((i0 - 1, lambda r: 0 < es[0].x - r.x <= reach), (i1 + 1, lambda r: 0 < r.x - es[-1].x <= reach)):
            if not (0 <= k < len(voice)):
                continue
            r = voice[k]
            if (r.kind != "rest" or id(r) in gid_of or getattr(r, "measure_rest", False) or not r.cands
                    or not ok(r)):
                continue
            w = r.cands[0].written
            t = (tot + w) / u
            if w >= u and t.denominator == 1 and int(t) % 3 == 0:
                return r
        return None

    def _digit_over(self, es, digits):
        """A digit-sized glyph centred over the group, past the beam on the
        stem side: where a tuplet number is printed."""
        il = self.il
        ch = [e for e in es if e.kind == "chord" and e.stem_y and e.stem in ("up", "down")]
        if len(ch) < 2:
            return False
        x0, x1 = min(e.x for e in es), max(e.x for e in es)
        up = sum(e.stem == "up" for e in ch) >= len(ch) / 2
        ys = [e.stem_y[0] if e.stem == "up" else e.stem_y[1] for e in ch]
        for g in digits:
            if g.h > 2.2 * il or g.w > 2.0 * il:
                continue
            if abs(g.cx - (x0 + x1) / 2) > 0.5 * il + 0.2 * (x1 - x0):
                continue
            # the beam's end y under the digit
            yb = float(np.interp(g.cx, [e.x for e in ch], ys))
            if (up and 0.2 * il <= yb - g.cy <= 3.0 * il) or (not up and 0.2 * il <= g.cy - yb <= 3.0 * il):
                return True
        return False

    def _pushed_x(self, e, evs):
        """x of the head that pushed e's head aside, if any: a chord of another
        voice on the same staff just left of it (a head width, maybe a dot)
        with a head a second or a unison away. The two sound together."""
        if e.kind != "chord" or e.grace or not e.notes:
            return None
        il = self.il
        steps = [getattr(n.gid, "step", None) for n in e.notes]
        steps = [v for v in steps if v is not None]
        if not steps:
            return None
        best = None
        for o in evs:
            if o is e or o.kind != "chord" or o.grace or o.staff != e.staff or o.chain == e.chain:
                continue
            dx = e.x - o.x
            if not (0.6 * il <= dx <= 3.0 * il):
                continue
            if e.stem is not None and o.stem is not None and e.stem == o.stem:
                continue
            os_ = [getattr(n.gid, "step", None) for n in o.notes]
            if any(a is not None and abs(a - b) <= 1 for a in os_ for b in steps):
                if best is None or o.x > best:
                    best = o.x
        if best is not None:
            return best
        # the other way round: e's head set left of the head of another
        # voice's chord (a unison or second, stems opposite, the heads
        # touching), e.g. a half note beside an eighth of the same pitch
        for o in evs:
            if o is e or o.kind != "chord" or o.grace or o.staff != e.staff or o.chain == e.chain:
                continue
            if not (0.6 * il <= o.x - e.x <= 2.2 * il) or e.stem is None or o.stem is None or e.stem == o.stem:
                continue
            if any(a.gid is not None and b.gid is not None and a.gid.step is not None and b.gid.step is not None
                   and abs(a.gid.step - b.gid.step) <= 1 and -0.2 * il <= b.gid.x0 - a.gid.x1 <= 0.35 * il
                   for a in e.notes for b in o.notes):
                if best is None or o.x < best:
                    best = o.x
        return best

    def _cur_time(self, m):
        return getattr(m, "cur_time", None)

    def _beat_ticks(self, m):
        """The beat in solver ticks: a dotted quarter (etc.) in compound
        meters, a half in 2/2 and 3/2, else the denominator's note."""
        t = self._cur_time(m)
        if not t:
            return rhythm.TPQ
        num, den = t
        if den >= 8 and num % 3 == 0 and num > 3:
            return rhythm.ticks(F(4 * 3, den))
        return rhythm.ticks(F(4, den))

    def _tuplet_hints(self, m, evs):
        il = self.il
        hints = []
        used = set()
        for g, n, br in self.tuplet_glyphs:
            if not (m.x0 <= g.cx < m.x1 + 0.5 * il):
                continue
            # candidate events: near the number horizontally, on its side
            if br is not None:
                xa, xb = br[0] - 0.3 * il, br[2] + 0.3 * il
                pool = [e for e in evs if xa <= e.x <= xb]
            else:
                pool = None
                # beam group under/over the number
                best = None
                for e in evs:
                    if e.beam_group is None or e.kind != "chord":
                        continue
                    grp = [o for o in evs if o.beam_group == e.beam_group]
                    gx0, gx1 = min(o.x for o in grp), max(o.x for o in grp)
                    if not (gx0 - 1.0 * il <= g.cx <= gx1 + 1.0 * il):
                        continue
                    ys = [o.stem_y[0] if o.stem == "up" else o.stem_y[1] for o in grp if o.stem_y]
                    dy = min(abs(g.cy - y) for y in ys) if ys else 1e9
                    if best is None or dy < best[0]:
                        best = (dy, grp)
                if best is not None and best[0] <= 4 * il:
                    pool = self._with_rests(best[1], evs, n)
                else:
                    # unbeamed notes under a bare number: the run of n units
                    # centred on it is chosen below
                    pool = [e for e in evs if abs(e.x - g.cx) <= 3 * il * max(2, n)]
            if not pool:
                continue
            # choose the staff/voice: nearest events vertically
            pool.sort(key=lambda e: e.x)
            chains = {}
            for e in pool:
                chains.setdefault(e.chain, []).append(e)
            def vdist(es):
                return min(abs(g.cy - (e.stem_y[0] if e.stem == "up" else e.stem_y[1]) if e.stem_y else
                               abs(g.cy - e.y)) for e in es)
            ch = min(chains.values(), key=vdist)
            ch = [e for e in ch if id(e) not in used]
            if not ch:
                continue
            # without a bracket and with more events than the number spans, keep the run
            # centred on the number whose written length is n units
            if br is None and len(ch) > n:
                ch = self._tuplet_run(ch, n, g.cx) or ch
            for e in ch:
                used.add(id(e))
            hints.append(TupletHint(num=n, x=g.cx, y=g.cy, staff=ch[0].staff, events=ch, bracket=br is not None,
                                    score=g.score))
        for b in getattr(self, "free_brackets", []):
            bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if not (m.x0 <= bx < m.x1):
                continue
            pool = [e for e in evs if b[0] - 0.3 * il <= e.x <= b[2] + 0.3 * il and id(e) not in used]
            if len(pool) < 2:
                continue
            chains = {}
            for e in pool:
                chains.setdefault(e.chain, []).append(e)

            def vd(es):
                return min(abs(by - (e.stem_y[0] if e.stem == "up" else e.stem_y[1])) if e.stem_y else abs(by - e.y)
                           for e in es)
            ch = sorted(min(chains.values(), key=vd), key=lambda e: e.x)
            if len(ch) < 2:
                continue
            for e in ch:
                used.add(id(e))
            hints.append(TupletHint(num=None, x=bx, y=by, staff=ch[0].staff, events=ch, bracket=True, score=0.8))
        return hints

    def _with_rests(self, grp, evs, n):
        """A beam group under a tuplet number plus the rests of its staff
        inside it (and one just before or after it when that makes the n
        units the number counts)."""
        il = self.il
        st = grp[0].staff
        gx0, gx1 = min(e.x for e in grp), max(e.x for e in grp)
        rests = [e for e in evs if e.kind == "rest" and e.staff == st and not getattr(e, "measure_rest", False)]
        out = list(grp) + [r for r in rests if gx0 < r.x < gx1]

        def units_ok(es):
            ws = [e.cands[0].written for e in es]
            return sum(ws) == n * min(ws)
        if not units_ok(out):
            # (as far off as the group's notes are spaced)
            xs = sorted(e.x for e in grp)
            reach = max(2.5 * il, 1.5 * (xs[-1] - xs[0]) / (len(xs) - 1)) if len(xs) > 1 else 2.5 * il
            for r in sorted(rests, key=lambda r: min(abs(r.x - gx0), abs(r.x - gx1))):
                between = [e for e in evs if e.kind == "chord" and e.chain == grp[0].chain and e not in grp
                           and min(r.x, gx0) < e.x < max(r.x, gx1) and not (gx0 <= e.x <= gx1)]
                if (0 < gx0 - r.x <= reach or 0 < r.x - gx1 <= reach) and not between and units_ok(out + [r]):
                    out.append(r)
                    break
        return sorted(out, key=lambda e: e.x)

    def _tuplet_run(self, es, n, x):
        best = None
        for i in range(len(es)):
            for j in range(i + 1, len(es) + 1):
                run = es[i:j]
                ws = [e.cands[0].written for e in run]
                u = min(ws)
                if sum(ws) != n * u:
                    continue
                cx = (run[0].x + run[-1].x) / 2
                d = abs(cx - x)
                if best is None or d < best[0]:
                    best = (d, run)
        return best[1] if best else None

    def _voice_chains(self, m, force_split=(), flip=frozenset()):
        """Assign every event of the measure to a voice chain; returns the list
        of chains (each a list of events in x order). Staves in force_split
        are split into an up-stem and a down-stem voice even when no column
        shows two voices at once (a voice that enters late). A stemless note
        or a mid-staff rest alone in its column goes to the upper voice by
        guess (listed in self._vc_guess); those in flip go to the lower."""
        il = self.il
        self._vc_guess = []
        evs = [e for e in m.events if not e.measure_rest]
        # units: beam groups move together
        unit_of = {}
        units = []
        for e in evs:
            if e.kind == "chord" and e.beam_group is not None:
                key = ("b", e.beam_group)
                if key not in unit_of:
                    unit_of[key] = len(units)
                    units.append([])
                units[unit_of[key]].append(e)
            else:
                units.append([e])
        chains = []
        for s in sorted({e.staff for e in evs} | set()):
            pass
        # home staff of a unit: the staff of most of its heads (rests: their own)
        def home(u):
            st = [n.staff for e in u for n in e.notes] or [e.staff for e in u]
            top = max(st.count(k) for k in set(st))
            best = sorted(k for k in set(st) if st.count(k) == top)
            if len(best) > 1:
                # as many heads on two staves: the staff of the chords' stems
                es = [e.staff for e in u if e.staff in best]
                if es:
                    return max(sorted(set(es)), key=es.count)
            return best[0]
        staff_units = {}
        for u in units:
            staff_units.setdefault(home(u), []).append(u)
        out = []
        for s, us in sorted(staff_units.items()):
            # layered if two units share a column
            layered = False
            xs = [(e.x, k) for k, u in enumerate(us) for e in u]
            xs.sort()
            for (xa, ka), (xb, kb) in zip(xs, xs[1:]):
                if ka != kb and xb - xa <= 0.55 * il:
                    layered = True
                    break
            if not layered:
                # heads of two units overlapping across: notes of one voice
                # follow each other, so these sound together (a second pushed aside)
                # (or touching, a unison or second apart, stems differing: a
                # head set beside another voice's)
                hb = [(n.gid.x0, n.gid.x1, k, n.gid.step, e.stem) for k, u in enumerate(us) for e in u
                      if e.kind == "chord" and not e.grace for n in e.notes if n.gid is not None]
                hb.sort(key=lambda t: t[0])
                for i, (a0, a1, ka, sa, da) in enumerate(hb):
                    for b0, b1, kb, sb, db in hb[i + 1:]:
                        if b0 >= a1 + 0.35 * il:
                            break
                        if kb == ka:
                            continue
                        if min(a1, b1) - b0 > 0.2 * il or (da != db and sa is not None and sb is not None
                                                           and abs(sa - sb) <= 1 and b0 - a1 <= 0.15 * il):
                            layered = True
                            break
                    if layered:
                        break
            if not layered and s not in force_split:
                ch = sorted([e for u in us for e in u], key=lambda e: e.x)
                out.append(("single", s, ch))
                continue
            upper, lower = [], []
            stf = self.sys.staves[s - 1]
            for u in us:
                dirs = [e.stem for e in u if e.kind == "chord" and e.stem]
                if dirs:
                    d = max(set(dirs), key=dirs.count)
                    (upper if d == "up" else lower).extend(u)
                    continue
                e = u[0]
                if e.kind == "rest":
                    mid = stf.mid_at(e.x)
                    if e.y < mid - 0.6 * il:
                        upper.append(e)
                    elif e.y > mid + 0.6 * il:
                        lower.append(e)
                    else:
                        # the voice that has nothing in this column
                        col = [o for o in evs if o is not e and abs(o.x - e.x) <= 0.55 * il and o.staff == e.staff]
                        if any(o.stem == "up" for o in col):
                            lower.append(e)
                        elif any(o.stem == "down" for o in col):
                            upper.append(e)
                        else:
                            self._vc_guess.append(e)
                            (lower if id(e) in flip else upper).append(e)
                else:   # stemless chord: by height against what shares its column (chords or rests)
                    def touching(o):
                        # a head of o set right beside one of e's, a unison or second away
                        return o.kind == "chord" and any(
                            a.gid is not None and b.gid is not None and a.gid.step is not None and b.gid.step is not None
                            and abs(a.gid.step - b.gid.step) <= 1
                            and max(a.gid.x0, b.gid.x0) - min(a.gid.x1, b.gid.x1) <= 0.35 * il
                            for a in e.notes for b in o.notes)
                    col = [o for o in evs if o is not e and o.staff == e.staff and o.kind in ("chord", "rest")
                           and (abs(o.x - e.x) <= 1.2 * il or touching(o))]
                    ys = [n.y for o in col for n in o.notes] + [o.y for o in col if o.kind == "rest"]
                    cd = {o.stem for o in col if o.kind == "chord" and o.stem}
                    if cd == {"up"}:
                        # beside an up-stem voice: the other one, whatever its height
                        lower.append(e)
                    elif cd == {"down"}:
                        upper.append(e)
                    elif ys and np.mean([n.y for n in e.notes]) > np.mean(ys):
                        lower.append(e)
                    elif ys:
                        upper.append(e)
                    else:
                        self._vc_guess.append(e)
                        (lower if id(e) in flip else upper).append(e)
            # a rest placed by its height in the column of a chord of that same
            # voice sounds with it: it is the other voice's (both voices
            # written with their stems the other way, cross-staff chords)
            guess = {id(o) for o in self._vc_guess}
            for a, b in ((upper, lower), (lower, upper)):
                for e in [e for e in a if e.kind == "rest" and id(e) not in guess]:
                    def shares(lst):
                        return any(o is not e and o.kind == "chord" and not o.grace and abs(o.x - e.x) <= 0.55 * il
                                   for o in lst)
                    if shares(a) and not shares(b):
                        a[:] = [o for o in a if o is not e]
                        b.append(e)
            for name, ch in (("upper", upper), ("lower", lower)):
                if ch:
                    out.append((name, s, sorted(ch, key=lambda e: e.x)))
        chains = []
        for k, (name, s, ch) in enumerate(out):
            for e in ch:
                e.chain = k
            chains.append(ch)
        self._chain_meta = out
        return chains

    def _apply(self, m, sev, sol, groups):
        for se in sev:
            e = se.ev
            e.dropped, e.onset, e.dur, e.cand, tup, ratio = _timing(se, sol, groups)
            if not e.dropped:
                e.tuplet, e.ratio, e.tuplet_pos = tup, ratio, None
        m.events = [e for e in m.events if not getattr(e, "dropped", False)]
        _tuplet_ends([(se, se.ev) for se in sev if not se.ev.dropped])
        # confidence per event: its candidate cost
        for se in sev:
            e = se.ev
            qi = sol.choice.get(se.idx, 0)
            if qi is not None and qi >= 0:
                e.conf = min(e.conf, math.exp(-e.cands[qi].cost / 3.0))

    def _alt_summary(self, m, sev, sol, groups):
        T = rhythm.TPQ
        evs = []
        for se in sev:
            e = se.ev
            qi = sol.choice.get(se.idx, 0)
            d = sol.durs.get(se.idx, 0)
            evs.append({"staff": e.staff, "chain": e.chain, "x": round(e.x, 1),
                        "onset": str(F(sol.onsets.get(se.idx, 0), T)), "dur": str(F(d, T)),
                        "pitches": [n.midi for n in e.notes] if e.kind == "chord" else [],
                        "dropped": qi is not None and qi < 0,
                        "why": e.cands[qi].why if qi is not None and qi >= 0 else "dropped"})
        return {"cost": round(sol.cost, 3), "length": str(F(sol.length, T)), "events": evs,
                "details": sorted(set(sol.details))}

    def _number_voices(self, m):
        """Audiveris-style voice numbers: staff 1 -> 1..4, staff 2 -> 5..8 (upper chain first)."""
        meta = getattr(self, "_chain_meta", [])
        per_staff = {}
        num = {}
        order = {"upper": 0, "single": 0, "lower": 1}
        for k, (name, s, ch) in sorted(enumerate(meta), key=lambda t: (t[1][1], order.get(t[1][0], 2))):
            j = per_staff.get(s, 0)
            per_staff[s] = j + 1
            num[k] = 4 * (s - 1) + 1 + j
        for e in m.events:
            if e.measure_rest:
                # its own voice unless its staff has none
                s = e.staff
                used = {num[c] for c, (nm, ss, ch) in enumerate(meta) if ss == s}
                v = 4 * (s - 1) + 1
                while v in used:
                    v += 1
                e.voice = v
            else:
                e.voice = num.get(e.chain, 4 * (e.staff - 1) + 1)


def seam_stripes(gray, system):
    """Blank stripes the chunk layout inserted between two staves' bands.
    Each staff's band is cut from the frame half-way between it and its
    neighbour and pasted at its normalized place; when the source staves sit
    closer than the layout's, a stripe of blank rows opens there, centred on
    the layout's midpoint between the two staves, while the music (stems,
    beams, barlines, ledger notes between the staves) runs on unbroken in the
    source. Returns [(first_row, last_row)]."""
    st = system.staves if system is not None else []
    if len(st) < 2:
        return []
    H, W = gray.shape[:2]
    il = system.interline or 20.0
    ink = (gray < 160).sum(1)
    blank = ink <= max(2, int(0.002 * W))
    out = []
    for k in range(len(st) - 1):
        ym = (st[k].bottom + st[k + 1].top) / 2.0
        y = int(round(ym))
        cand = [r for r in (y, y - 1, y + 1) if 0 <= r < H and blank[r]]
        if not cand:
            continue
        ya = yb = cand[0]
        while ya - 1 >= 0 and blank[ya - 1]:
            ya -= 1
        while yb + 1 < H and blank[yb + 1]:
            yb += 1
        if abs((ya + yb) / 2.0 - ym) <= 1.5 and yb - ya + 1 <= 2.5 * il and ya > st[k].bottom and yb < st[k + 1].top:
            out.append((ya, yb))
    return out


def close_seams(dets, system):
    """Remove the layout's seam stripes (see seam_stripes) so the music runs
    on as in the source: a stem, beam or ledger note crossing between the
    staves is whole again and keeps its place against its own staff. Columns
    are untouched (every x the reader reports stays the chunk's x).
    Returns (dets, system, stripes)."""
    from . import detections as _d
    g = dets.image if dets.image.ndim == 2 else cv2.cvtColor(dets.image, cv2.COLOR_BGR2GRAY)
    stripes = seam_stripes(g, system)
    if not stripes:
        return dets, system, []
    H = g.shape[0]
    drop = np.zeros(H, bool)
    for ya, yb in stripes:
        drop[ya:yb + 1] = True
    keep = ~drop
    before = np.concatenate([[0], np.cumsum(drop)])          # rows removed above row y

    def map_y(y):
        yi = int(min(max(math.floor(y), 0), H))
        return y - before[yi]

    img = dets.image[keep]
    masks = {k: (m[keep] if m is not None and m.shape[0] == H else m) for k, m in dets.masks.items()}
    glyphs = []
    for gl in dets.glyphs:
        y0, y1 = map_y(gl.y0), map_y(gl.y1)
        glyphs.append(_d.Glyph(gl.cls, gl.cx, (y0 + y1) / 2.0, gl.w, max(1.0, y1 - y0), gl.score, gl.gid, gl.flags))
    nd = _d.Detections(img, glyphs, masks, source=dets.source, truth=dets.truth, interline=dets.interline)
    staves = []
    for s in system.staves:
        ys = s.ys - before[np.clip(np.floor(s.ys).astype(int), 0, H)]
        t = staffmod.Staff(ys, s.x0, s.x1, s.thickness, s.index)
        t.support, t.cut = s.support, s.cut
        staves.append(t)
    ns = staffmod.System(staves, system.width, int(keep.sum()), system.interline)
    return nd, ns, stripes


def _timing(se, sol, groups):
    """(dropped, onset, duration, candidate, tuplet, ratio) of solver event se
    in solution sol (quarters)."""
    T = rhythm.TPQ
    e = se.ev
    qi = sol.choice.get(se.idx, 0)
    if qi is None or qi < 0:
        return True, F(sol.onsets.get(se.idx, 0), T), F(0), e.cands[0], None, F(1)
    tup, ratio = None, F(1)
    if se.group is not None:
        go = groups[se.group][sol.ratios[se.group]]
        if go.tuplet:
            tup, ratio = go.tuplet, go.ratio
    return False, F(sol.onsets[se.idx], T), F(sol.durs[se.idx], T), e.cands[qi], tup, ratio


def _tuplet_ends(pairs):
    """Tuplet start/stop per tuplet group: pairs of (solver event, the event
    written for it), the dropped ones left out."""
    by = {}
    for se, e in pairs:
        if e.tuplet and se.group is not None:
            by.setdefault(se.group, []).append(e)
    for es in by.values():
        es.sort(key=lambda e: e.onset)
        es[0].tuplet_pos = "start"
        if len(es) > 1:
            es[-1].tuplet_pos = "stop"


def _sound(sev, sol):
    """What a reading of a bar sounds like: (onset, duration, pitches) of each
    chord it keeps (rests and dropped chords sound nothing)."""
    out = []
    for se in sev:
        if se.ev.kind != "chord":
            continue
        qi = sol.choice.get(se.idx, 0)
        if qi is not None and qi < 0:
            continue
        out.append((sol.onsets.get(se.idx, 0), sol.durs.get(se.idx, 0),
                    tuple(sorted(n.midi for n in se.ev.notes))))
    return tuple(sorted(out))


def distinct_readings(sev, sols, n=N_READINGS):
    """The next solutions after the best (sols[0]) that sound different from
    it and from each other, at most n, cheapest first. Readings that differ
    only in their rests sound the same: the recording cannot tell them apart."""
    seen = {_sound(sev, sols[0])} if sols else set()
    out = []
    for s_ in sols[1:]:
        k = _sound(sev, s_)
        if k in seen:
            continue
        seen.add(k)
        out.append(s_)
        if len(out) >= n:
            break
    return out


def reading_measure(m, k):
    """Measure m read its k-th alternative way (1-based, m.readings), as a
    copy: its events carry that reading's onsets, durations and tuplets (the
    events' notes and grace notes are shared with m). None if m has no k-th
    reading."""
    if not 1 <= k <= len(m.readings) or m.solver_input is None:
        return None
    sev, groups = m.solver_input
    sol = m.readings[k - 1]
    L = F(sol.length, rhythm.TPQ)
    in_sev = {id(se.ev) for se in sev}
    kept = {id(e) for e in m.events}
    voice_of = {}
    for e in m.events:
        voice_of.setdefault(e.chain, e.voice)
    pairs = []
    for se in sev:
        e = copy.copy(se.ev)
        dropped, e.onset, e.dur, e.cand, tup, ratio = _timing(se, sol, groups)
        if dropped:
            continue
        e.dropped = False
        e.tuplet, e.ratio, e.tuplet_pos = tup, ratio, None
        if id(se.ev) not in kept:
            # dropped by the chosen reading: its voice was not numbered, its
            # chain's was; and it has no beams or graces of its own written
            e.voice = voice_of.get(e.chain, 4 * (e.staff - 1) + 1)
            e.beam_tags, e.graces = [], []
        pairs.append((se, e))
    _tuplet_ends(pairs)
    evs = [e for _, e in pairs]
    for e in m.events:
        if id(e) not in in_sev:          # a whole-bar rest: as long as the bar
            r = copy.copy(e)
            if r.measure_rest:
                r.onset, r.dur = F(0), L
            evs.append(r)
    out = copy.copy(m)
    out.events = evs
    out.length = L
    out.cost = float(sol.cost)
    out.status = ";".join(sorted(set(sol.details)))
    out.alternatives, out.readings, out.solver_input = [], [], None
    return out


def reading_result(res, k):
    """The system read with every bar that has a k-th alternative reading
    (Measure.readings) read that way, the others as chosen: (SystemResult,
    indices of the bars read the other way), or None if no bar has one."""
    ms, alt = [], []
    for i, m in enumerate(res.measures):
        r = reading_measure(m, k)
        if r is not None:
            alt.append(i)
        ms.append(r or m)
    if not alt:
        return None
    out = copy.copy(res)
    out.measures = ms
    return out, alt


def assemble(dets, state=None, system=None, opts=None):
    """Read one system. Returns (SystemResult, state_out, info)."""
    if system is None:
        system = staffmod.find_staves(dets.image, dets.mask("staff_line"))
    dets, system, stripes = close_seams(dets, system)
    a = Assembler(dets, system, state, opts)
    a.stripes = stripes
    res = a.run()
    st = getattr(a, "state_out", dict(state or {}))
    st = dict(st)
    st["seen"] = True
    return res, st, a
