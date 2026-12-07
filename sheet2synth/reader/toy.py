"""A small engraver of synthetic systems with exact ground truth, for the
assembly's tests (pytest) and robustness runs: it draws the glyph boxes and
the line masks a perfect detector would return, plus a rough image.

    dets = engrave(spec)              # detections.Detections, dets.truth = truth
    truth = dets.truth                # {"measures": [{"len", "notes": [...]}], ...}

spec = {"staves": 2, "clefs": [("G",2,0), ("F",4,0)], "fifths": 0, "time": (4, 4),
        "print_time": True, "measures": [M, ...]}
M = {"voices": [(staff, "tokens"), ...], "rep_start": False, "rep_end": False,
     "ending": None | (num, "start"|"stop"|"both"|"open"|"discontinue"),
     "key": fifths (change at start), "time": (n, d) (change at start)}

Tokens (whitespace separated) of one voice:
  C5/4  Bb3/8.  F#4/16~  [C4,E4,G4]/2   pitch: letter, accidentals (# b x bb n),
        octave; /type (1 2 4 8 16 32), dots, ~ tie to the next event.  "!"
        after the pitch forces a shown accidental; "@2" puts a head on staff 2.
  r/4  r/8.   rest;  R  whole-bar rest;  s/4  invisible space (a late voice)
  3( ... )    tuplet 3:2 (number shown, beamed or bracketed);  3n( unmarked;
              5:4( ratio;  3b( forced bracket
  g:C5/8  gs:C5/8   grace (gs: slashed), before its principal
  8va( ... 8va)   8vb( ... 8vb)   ottava (pitches are SOUNDING)
  clef:F4  clef:G2  clef change for the voice's staff (before the next event)
Pitches are sounding pitches; the engraver spells key-signature and in-bar
accidentals like a score does.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction as F

import numpy as np
import cv2

from .detections import Detections, Glyph, MASK_NAMES
from .model import STEPS, SEMI

IL = 20.0
TOP0 = 170.0
GAP = 9.0          # interlines between staves (bottom of one to top of next; Verovio spreads crowded staves)
HW = 1.18          # black head width (il)
HW_WHOLE = 1.69
TYPE_Q = {"1": F(4), "2": F(2), "4": F(1), "8": F(1, 2), "16": F(1, 4), "32": F(1, 8), "64": F(1, 16)}
TYPE_BEAMS = {"1": 0, "2": 0, "4": 0, "8": 1, "16": 2, "32": 3, "64": 4}
CLEF_BOTTOM = {("G", 2): 30, ("F", 4): 18, ("C", 3): 24, ("C", 4): 22}
ACC_SHOW = {1: "acc_sharp", -1: "acc_flat", 0: "acc_natural", 2: "acc_double_sharp", -2: "acc_double_flat"}
SHARP_ORDER = "FCGDAEB"
FLAT_ORDER = "BEADGCF"
SHARP_STEPS_T = [8, 5, 9, 6, 3, 7, 4]
FLAT_STEPS_T = [4, 7, 3, 6, 2, 5, 1]


def clef_bottom(c):
    return CLEF_BOTTOM.get((c[0], c[1]), 30) + 7 * (c[2] if len(c) > 2 else 0)


def key_alter(letter, fifths):
    if fifths > 0 and letter in SHARP_ORDER[:fifths]:
        return 1
    if fifths < 0 and letter in FLAT_ORDER[:-fifths]:
        return -1
    return 0


_PITCH = re.compile(r"^([A-G])(bb|b|##|#|x|n)?(-?\d)(!)?(@\d)?$")


def parse_pitch(tok):
    m = _PITCH.match(tok)
    if not m:
        raise ValueError(f"bad pitch {tok!r}")
    letter, acc, octv, force, st = m.groups()
    alter = {"bb": -2, "b": -1, "##": 2, "#": 1, "x": 2, "n": 0, None: 0}[acc]
    return {"letter": letter, "alter": alter, "octave": int(octv), "force": bool(force) or acc == "n",
            "staff": int(st[1:]) if st else None}


def midi_of(p):
    return 12 * (p["octave"] + 1) + SEMI[STEPS.index(p["letter"])] + p["alter"]


# ----------------------------------------------------------------------------- tokens -> events
class TEv:
    def __init__(self, kind, pitches=None, typ="4", dots=0, tie=False):
        self.kind = kind            # n | r | R | s
        self.pitches = pitches or []
        self.typ, self.dots, self.tie = typ, dots, tie
        self.tuplet = None          # (actual, normal, shown, bracket, group id)
        self.graces = []            # [(pitches, typ, slash)]
        self.ottava = 0
        self.clef = None            # clef change before this event
        self.onset = None
        self.dur = None
        self.staff = 1
        self.voice = 0
        # layout
        self.x = None
        self.heads = []
        self.stem = None

    @property
    def written(self):
        q = TYPE_Q[self.typ]
        return q * (2 - F(1, 2 ** self.dots))


def parse_voice(text):
    evs = []
    tup = None
    gid = 0
    graces = []
    ott = 0
    clef = None
    for tok in text.split():
        m = re.match(r"^(\d+)(?::(\d+))?([nb]?)\($", tok)
        if m:
            a = int(m.group(1))
            b = int(m.group(2)) if m.group(2) else {2: 3, 3: 2, 4: 3, 5: 4, 6: 4, 7: 4, 9: 8}.get(a, 2)
            gid += 1
            tup = (a, b, m.group(3) != "n", m.group(3) == "b", gid)
            continue
        if tok == ")":
            tup = None
            continue
        if tok in ("8va(", "8vb(", "15ma("):
            ott = {"8va(": 1, "8vb(": -1, "15ma(": 2}[tok]
            continue
        if tok in ("8va)", "8vb)", "15ma)"):
            ott = 0
            continue
        if tok.startswith("clef:"):
            v = tok[5:]
            clef = (v[0], int(v[1]), 0)
            continue
        if tok.startswith(("g:", "gs:")):
            slash = tok.startswith("gs:")
            body = tok.split(":", 1)[1]
            ps, typ, dots, tie = _parse_note(body)
            graces.append((ps, typ, slash))
            continue
        if tok == "R":
            e = TEv("R")
        else:
            if tok.startswith("r/"):
                typ, dots, tie = _parse_dur(tok[1:])
                e = TEv("r", typ=typ, dots=dots)
            elif tok.startswith("s/"):
                typ, dots, tie = _parse_dur(tok[1:])
                e = TEv("s", typ=typ, dots=dots)
            else:
                ps, typ, dots, tie = _parse_note(tok)
                e = TEv("n", ps, typ, dots, tie)
        e.tuplet = tup
        e.graces, graces = graces, []
        e.ottava = ott
        e.clef, clef = clef, None
        evs.append(e)
    return evs


def _parse_dur(s):
    m = re.match(r"^/(\d+)(\.*)(~?)$", s)
    if not m:
        raise ValueError(f"bad duration {s!r}")
    return m.group(1), len(m.group(2)), bool(m.group(3))


def _parse_note(tok):
    i = tok.index("/")
    head, dur = tok[:i], tok[i:]
    typ, dots, tie = _parse_dur(dur)
    if head.startswith("["):
        ps = [parse_pitch(p) for p in head[1:-1].split(",")]
    else:
        ps = [parse_pitch(head)]
    return ps, typ, dots, tie


# ----------------------------------------------------------------------------- the engraver
class Engraver:
    def __init__(self, spec):
        self.spec = spec
        self.n = spec.get("staves", 2)
        self.clefs = [tuple(c) for c in spec.get("clefs", [("G", 2, 0), ("F", 4, 0)][:self.n])]
        self.fifths = spec.get("fifths", 0)
        self.time = tuple(spec.get("time", (4, 4)))
        self.glyphs = []
        self.lines = {k: [] for k in MASK_NAMES}     # name -> [(kind, params)]
        self.tops = [TOP0 + k * (4 + GAP) * IL for k in range(self.n)]
        self.gid = 0

    # geometry
    def y_step(self, s, step):
        return self.tops[s] + 4 * IL - step * IL / 2

    def add(self, cls, cx, cy, w, h, **flags):
        self.gid += 1
        g = Glyph(cls, cx, cy, w, h, 1.0, self.gid, flags)
        self.glyphs.append(g)
        return g

    def hline(self, name, x0, x1, y, th=2.0):
        self.lines[name].append(("rect", x0, y - th / 2, x1, y + th / 2))

    def vline(self, name, x, y0, y1, w=2.0):
        self.lines[name].append(("rect", x - w / 2, y0, x + w / 2, y1))

    def rect(self, name, x0, y0, x1, y1):
        self.lines[name].append(("rect", x0, y0, x1, y1))

    def poly(self, name, pts, th=2):
        self.lines[name].append(("poly", pts, th))

    # ------------------------------------------------------------------ build
    def build(self):
        sp = self.spec
        x = 40.0
        self.sys_x0 = x
        # system start line + clefs + key + time
        x += 0.8 * IL
        for s in range(self.n):
            self._clef(s, x + 1.4 * IL, self.clefs[s], small=False)
        x += 3.2 * IL
        if self.fifths:
            x = self._keysig(x, 0, self.fifths)
        if sp.get("print_time", True):
            x = self._timesig(x, self.time)
        x += 1.0 * IL
        truth = {"measures": [], "fifths": self.fifths, "time": self.time, "clefs": list(self.clefs),
                 "n_staves": self.n}
        clefs = list(self.clefs)
        fifths = self.fifths
        time = self.time
        pending_ties = {}
        for mi, M in enumerate(sp["measures"]):
            bar_x0 = x
            if mi > 0 or M.get("rep_start"):
                pass
            # changes at the bar start
            if M.get("key") is not None and M["key"] != fifths:
                x = self._keysig(x + 0.5 * IL, fifths, M["key"])
                fifths = M["key"]
            if M.get("time") is not None and tuple(M["time"]) != time:
                time = tuple(M["time"])
                x = self._timesig(x + 0.5 * IL, time)
            if M.get("rep_start"):
                bx = x + 0.6 * IL
                self._barline(bx, ("thick", "thin"))
                self.add("repeat_dots", bx + 1.3 * IL, 0, 0.5 * IL, 1.6 * IL) if False else None
                for s in range(self.n):
                    self.add("repeat_dots", bx + 1.4 * IL, self.y_step(s, 4), 0.5 * IL, 1.5 * IL)
                x = bx + 2.0 * IL
            x, mt = self._measure(M, x + 1.2 * IL, clefs, fifths, time, pending_ties, mi)
            mt["rep_start"] = bool(M.get("rep_start"))
            mt["rep_end"] = bool(M.get("rep_end"))
            mt["ending"] = M.get("ending")
            # right barline
            last = mi == len(sp["measures"]) - 1
            if M.get("rep_end"):
                for s in range(self.n):
                    self.add("repeat_dots", x + 0.3 * IL, self.y_step(s, 4), 0.5 * IL, 1.5 * IL)
                x += 1.2 * IL
                self._barline(x, ("thin", "thick"))
                x += 1.0 * IL
            elif last and sp.get("final", False):
                self._barline(x, ("thin", "thick"))
                x += 1.0 * IL
            else:
                self._barline(x, ("thin",))
            if M.get("ending"):
                num, kind = M["ending"]
                y = self.tops[0] - 3.5 * IL
                self.hline("ending_bracket", bar_x0 + 0.3 * IL, x - 0.3 * IL, y)
                if kind in ("start", "both"):
                    self.vline("ending_bracket", bar_x0 + 0.3 * IL, y, y + 1.5 * IL)
                    self.add("ending_number", bar_x0 + 1.0 * IL, y + 0.9 * IL, 0.7 * IL, 1.2 * IL)
                if kind in ("stop", "both"):
                    self.vline("ending_bracket", x - 0.3 * IL, y, y + 1.5 * IL)
            truth["measures"].append(mt)
        self.sys_x1 = x
        truth["pending_ties"] = sorted(pending_ties)
        self.truth = truth
        return self

    def _barline(self, x, kinds):
        y0, y1 = self.tops[0], self.tops[-1] + 4 * IL
        off = 0.0
        for k in kinds:
            if k == "thin":
                self.vline("barline_thin", x + off, y0, y1, 2.0)
                off += 0.6 * IL
            else:
                self.vline("barline_thick", x + off + 0.1 * IL, y0, y1, 0.5 * IL)
                off += 0.8 * IL

    def _clef(self, s, cx, clef, small=False):
        k = 0.75 if small else 1.0
        if clef[0] == "G":
            self.add("clef_G" if not clef[2] else ("clef_G8vb" if clef[2] < 0 else "clef_G8va"),
                     cx, self.y_step(s, 3.5), 2.6 * IL * k, 7.0 * IL * k)
        elif clef[0] == "F":
            self.add("clef_F", cx, self.y_step(s, 5.5), 2.6 * IL * k, 3.2 * IL * k)
        else:
            self.add("clef_C", cx, self.y_step(s, 2 * (clef[1] - 1)), 2.4 * IL * k, 4.0 * IL * k)

    def _keysig(self, x, old, new):
        for s in range(self.n):
            shift = clef_bottom(self.clefs[s]) - 30
            xx = x

            def stp(v):
                w = v - shift
                while w > v + 3:
                    w -= 7
                while w < v - 3:
                    w += 7
                return w
            # cancellation naturals
            if old and (new == 0 or (old > 0) != (new > 0) or abs(new) < abs(old)):
                seq = SHARP_STEPS_T if old > 0 else FLAT_STEPS_T
                keep = abs(new) if (old > 0) == (new > 0) else 0
                for i in range(keep, abs(old)):
                    self.add("acc_natural", xx + 0.4 * IL, self.y_step(s, stp(seq[i])), 0.6 * IL, 2.7 * IL,
                             keysig=True)
                    xx += 0.9 * IL
            if new:
                seq = SHARP_STEPS_T if new > 0 else FLAT_STEPS_T
                for i in range(abs(new)):
                    y = self.y_step(s, stp(seq[i]))
                    if new > 0:
                        self.add("acc_sharp", xx + 0.5 * IL, y, 0.9 * IL, 2.7 * IL, keysig=True)
                    else:
                        h = 2.3 * IL
                        self.add("acc_flat", xx + 0.4 * IL, y - 0.22 * h, 0.8 * IL, h, keysig=True)
                    xx += 1.0 * IL
            xs = xx
        return xs + 0.6 * IL

    def _timesig(self, x, t):
        for s in range(self.n):
            for row, val in ((6, t[0]), (2, t[1])):
                digs = str(val)
                w = 1.5 * IL
                x0 = x + 0.9 * IL - (len(digs) - 1) * w / 2
                for i, d in enumerate(digs):
                    self.add(f"ts_{d}", x0 + i * w, self.y_step(s, row), 1.4 * IL, 2.0 * IL)
        return x + 2.4 * IL

    # ------------------------------------------------------------------ a measure
    def _measure(self, M, x, clefs, fifths, time, pending_ties, mi):
        L = F(4 * time[0], time[1])
        voices = []
        per_staff = {}
        for vi, (staff, text) in enumerate(M["voices"]):
            evs = parse_voice(text)
            per_staff.setdefault(staff, []).append(vi)
            t = F(0)
            for e in evs:
                e.staff = staff
                e.voice = vi
                e.layer = len(per_staff[staff]) - 1
                e.onset = t
                if e.kind == "R":
                    e.dur = L
                else:
                    r = F(e.tuplet[1], e.tuplet[0]) if e.tuplet else F(1)
                    e.dur = e.written * r
                t += e.dur
            voices.append(evs)
        n_layers = {s: len(v) for s, v in per_staff.items()}
        # columns
        onsets = sorted({e.onset for evs in voices for e in evs if e.kind != "R"} | {F(0)})
        acc_cols, grace_cols, clef_cols = set(), {}, set()
        # spelling (needed for accidental room)
        carry = {}
        bar_clefs = {s: clefs[s - 1] for s in range(1, self.n + 1)}
        notes_truth = []
        allev = sorted([e for evs in voices for e in evs], key=lambda e: (e.onset, e.voice))
        # clef per staff over time
        clef_changes = []
        for e in allev:
            if e.clef:
                clef_changes.append((e.onset, e.staff, e.clef))
                clef_cols.add(e.onset)
        for e in allev:
            for (ps, typ, slash) in e.graces:
                grace_cols[e.onset] = max(grace_cols.get(e.onset, 0), 1)
        # x positions of columns
        colx = {}
        xx = x
        for i, t in enumerate(onsets):
            if t in clef_cols:
                xx += 2.6 * IL
            if t in grace_cols:
                ng = max(len(e.graces) for e in allev if e.onset == t)
                xx += 2.4 * IL * ng + 0.6 * IL
            xx += 1.6 * IL      # room for an accidental (always: simpler, stable)
            colx[t] = xx
            nxt = onsets[i + 1] if i + 1 < len(onsets) else L
            d = max(F(1, 8), nxt - t)
            xx += IL * (1.4 + 2.0 * math.sqrt(float(d)))
        x_end = max(xx, x + 4 * IL)
        # clef glyphs
        for (t, s, c) in clef_changes:
            self._clef(s - 1, colx[t] - 2.6 * IL, c, small=True)
        # events
        tie_prev = {}
        for e in sorted(allev, key=lambda e: (e.onset, e.voice)):
            s = e.staff
            for (t, ss, c) in clef_changes:
                if ss == s and t <= e.onset:
                    bar_clefs[s] = c
            if e.kind == "s":
                continue
            if e.kind == "R":
                cx = (x + x_end) / 2
                self.add("rest_whole", cx, self.y_step(s - 1, 5.5), 1.2 * IL, 0.5 * IL)
                continue
            cx = colx[e.onset]
            e.x = cx
            layers = n_layers[s]
            if e.kind == "r":
                self._rest(e, cx, layers)
                continue
            # graces first (they sound before the principal; their accidentals carry)
            e.grace_acc = []
            for (ps, typ, slash) in e.graces:
                accs = []
                for p in ps:
                    wdia = p["octave"] * 7 + STEPS.index(p["letter"])
                    key = (s, wdia)
                    exp = carry.get(key, key_alter(p["letter"], fifths))
                    accs.append(p["alter"] if (p["alter"] != exp or p["force"]) else None)
                    carry[key] = p["alter"]
                e.grace_acc.append(accs)
            # heads
            e.heads = []
            for p in e.pitches:
                hs = (p["staff"] or s)
                clef = bar_clefs.get(hs, clefs[hs - 1])
                wdia = p["octave"] * 7 + STEPS.index(p["letter"]) - 7 * e.ottava
                step = wdia - clef_bottom(clef)
                key = (hs, wdia)
                exp = carry.get(key, key_alter(p["letter"], fifths))
                first_of_voice = e.voice not in tie_prev
                tie_stop = (hs, midi_of(p)) in tie_prev.get(e.voice, set()) or \
                    (first_of_voice and pending_ties.get((hs, midi_of(p))) == "prev")
                if tie_stop and first_of_voice:
                    pending_ties.pop((hs, midi_of(p)), None)
                show = None
                if tie_stop:
                    show = None
                elif p["alter"] != exp or p["force"]:
                    show = p["alter"]
                if not tie_stop:
                    carry[key] = p["alter"]
                e.heads.append({"p": p, "staff": hs, "step": step, "acc": show, "tie_stop": tie_stop})
            e.gclef = bar_clefs.get(s, clefs[s - 1])
            self._chord(e, cx, layers)
            sounding = [midi_of(p) for p in e.pitches]
            notes_truth.append({"onset": e.onset, "dur": e.dur, "midis": sorted(sounding),
                                "staff": s, "voice": e.voice, "grace": False,
                                "ties": [h["tie_stop"] for h in e.heads], "tie_start": e.tie,
                                "staves": [h["staff"] for h in e.heads]})
            tie_prev[e.voice] = {(h["staff"], midi_of(h["p"])) for h in e.heads} if e.tie else set()
            for (ps, typ, slash) in e.graces:
                notes_truth.append({"onset": e.onset, "dur": F(0), "midis": sorted(midi_of(p) for p in ps),
                                    "staff": s, "voice": e.voice, "grace": True})
        for (t, ss, c) in clef_changes:
            clefs[ss - 1] = c
        # beams / flags / tuplets per voice
        for evs in voices:
            self._beam_voice(evs, time, n_layers)
        # ties: to the next event of the voice; out of the bar if last
        for evs in voices:
            real = [e for e in evs if e.kind == "n"]
            for a, b in zip(real, real[1:] + [None]):
                if not a.tie:
                    continue
                for h in a.heads:
                    hx, hy = h["x"], h["y"]
                    if b is not None:
                        tgt = [g for g in b.heads if g["staff"] == h["staff"] and g["step"] == h["step"]]
                        if not tgt:
                            continue
                        x2 = tgt[0]["x"] - HW * IL / 2 - 0.2 * IL
                    else:
                        x2 = x_end + 2.0 * IL     # into the next bar (drawn to its first note later)
                        pending_ties[(h["staff"], midi_of(h["p"]))] = "prev"
                    self._tie(hx + HW * IL / 2 + 0.2 * IL, x2, hy, a.stem)
        # ties from the previous bar are drawn by it (ending in this bar's first column)
        ends = [e.onset + e.dur for evs in voices for e in evs]
        mt = {"len": max(ends) if ends else L, "notes": notes_truth, "x0": x, "x1": x_end}
        return x_end, mt

    def _tie(self, x1, x2, y, stem):
        dy = 0.55 * IL if stem != "down" else -0.55 * IL
        pts = []
        for i in range(13):
            u = i / 12
            pts.append((x1 + (x2 - x1) * u, y + dy + (0.5 * IL if dy > 0 else -0.5 * IL) * math.sin(math.pi * u)))
        self.poly("tie", pts, 3)

    def _rest(self, e, cx, layers):
        s = e.staff - 1
        step = 4
        if layers > 1:
            step = 6 if e.layer == 0 else 2
        cls = {"1": "rest_whole", "2": "rest_half", "4": "rest_quarter", "8": "rest_8th", "16": "rest_16th",
               "32": "rest_32nd", "64": "rest_64th"}[e.typ]
        size = {"rest_whole": (1.2, 0.5, 1.5), "rest_half": (1.2, 0.5, -0.5), "rest_quarter": (1.1, 3.0, 0),
                "rest_8th": (1.0, 2.0, 0), "rest_16th": (1.3, 3.0, -1), "rest_32nd": (1.5, 4.0, 0),
                "rest_64th": (1.7, 5.0, -1)}[cls]
        w, h, dstep = size
        cy = self.y_step(s, step + dstep * 0.5 + (0.5 if cls == "rest_whole" else 0))
        if cls == "rest_whole":
            cy = self.y_step(s, step + 2) + 0.25 * IL
        elif cls == "rest_half":
            cy = self.y_step(s, step) - 0.25 * IL
        g = self.add(cls, cx, cy, w * IL, h * IL)
        for k in range(e.dots):
            self.add("dot_augmentation", g.x1 + 0.5 * IL + k * 0.6 * IL, cy - 0.3 * IL, 0.4 * IL, 0.4 * IL)
        e.stem = None

    def _chord(self, e, cx, layers):
        heads = e.heads
        s = e.staff - 1
        for h in heads:
            hs = h["staff"] - 1
            h["y"] = self.y_step(hs, h["step"])
            h["yabs"] = h["y"]
        head_cls = {"1": "notehead_whole", "2": "notehead_half"}.get(e.typ, "notehead_black")
        hw = (HW_WHOLE if e.typ == "1" else HW) * IL
        # stem direction
        if e.typ == "1":
            stem = None
        elif len({h["staff"] for h in heads}) > 1:
            stem = "down" if min(h["staff"] for h in heads) == e.staff else "up"
        elif layers > 1:
            stem = "up" if e.layer == 0 else "down"
        else:
            mean = np.mean([h["step"] + (4 + GAP) * 2 * (h["staff"] - e.staff) * -1 for h in heads])
            stem = "down" if mean >= 4 else "up"
        e.stem_force = None
        e.layers = layers
        e.stem = stem
        e.hw = hw
        self._place_heads(e, cx, stem, hw)
        for h in heads:
            self.add(head_cls, h["x"], h["y"], hw, 1.0 * IL)
            self._ledgers(h, hw)
            if h["acc"] is not None:
                cls = ACC_SHOW[h["acc"]]
                ax = cx - hw / 2 - 0.35 * IL
                if cls in ("acc_flat", "acc_double_flat"):
                    hh = 2.3 * IL
                    self.add(cls, ax - 0.4 * IL, h["y"] - 0.22 * hh, 0.8 * IL, hh)
                elif cls == "acc_natural":
                    self.add(cls, ax - 0.3 * IL, h["y"], 0.6 * IL, 2.7 * IL)
                else:
                    self.add(cls, ax - 0.45 * IL, h["y"], 0.9 * IL, 2.7 * IL)
        # dots: one per head, in the space
        for h in heads:
            for k in range(e.dots):
                dy = -0.5 * IL if h["step"] % 2 == 0 else 0.0
                xd = max(hh["x"] for hh in heads) + hw / 2 + 0.5 * IL + k * 0.6 * IL
                self.add("dot_augmentation", xd, h["y"] + dy, 0.4 * IL, 0.4 * IL)
        # graces (before the column)
        for gi, (ps, typ, slash) in enumerate(e.graces):
            gx = cx - hw / 2 - 2.0 * IL - 2.4 * IL * (len(e.graces) - gi - 1) - 0.2 * IL
            ghs = []
            for pk, p in enumerate(ps):
                clef = e.gclef
                wdia = p["octave"] * 7 + STEPS.index(p["letter"])
                step = wdia - clef_bottom(clef)
                gy = self.y_step(s, step)
                self.add("notehead_small_black", gx, gy, 0.75 * hw, 0.75 * IL)
                acc = e.grace_acc[gi][pk] if getattr(e, "grace_acc", None) else None
                if acc is not None:
                    cls = ACC_SHOW[acc]
                    k = 0.75
                    ax = gx - 0.75 * hw / 2 - 0.25 * IL
                    if cls in ("acc_flat", "acc_double_flat"):
                        hh = 2.3 * IL * k
                        self.add(cls, ax - 0.3 * IL, gy - 0.22 * hh, 0.6 * IL, hh)
                    else:
                        self.add(cls, ax - 0.35 * IL, gy, 0.7 * IL * (0.8 if cls == "acc_natural" else 1),
                                 2.7 * IL * k)
                ghs.append(gy)
                self._ledgers({"staff": s + 1, "step": step, "x": gx, "y": gy}, 0.75 * hw)
            sx = gx + 0.75 * hw / 2 - 1
            top = min(ghs) - 2.6 * IL
            self.vline("stem", sx, top, max(ghs), 1.6)
            self.vline("grace", sx, top, max(ghs), 1.6)
            self.add("flag_8th_up", sx + 0.4 * IL, top + 1.0 * IL, 0.8 * IL, 2.0 * IL)
            if slash:
                self.add("grace_slash", sx, top + 1.1 * IL, 1.2 * IL, 1.0 * IL)

    def _place_heads(self, e, cx, stem, hw):
        heads = e.heads
        for h in heads:
            h["x"] = cx
        if stem is None:
            e.stem_x = None
            return
        if stem == "up":
            sx = cx + hw / 2 - 1.0
            order = sorted(heads, key=lambda h: (h["staff"], -h["step"]))[::-1]   # bottom first
        else:
            sx = cx - hw / 2 + 1.0
            order = sorted(heads, key=lambda h: (h["staff"], -h["step"]))          # top first
        prev = None
        for h in order:
            if prev is not None and prev["staff"] == h["staff"] and abs(prev["step"] - h["step"]) == 1 \
                    and not prev.get("disp"):
                h["disp"] = True
                h["x"] = sx + hw / 2 - 1.0 if stem == "up" else sx - hw / 2 + 1.0
            prev = h
        e.stem_x = sx

    def _ledgers(self, h, hw):
        s = h["staff"] - 1
        st = h["step"]
        rng = []
        if st <= -2:
            rng = range(-2, st - 1, -2)
        elif st >= 10:
            rng = range(10, st + 1, 2)
        for k in rng:
            y = self.y_step(s, k)
            self.hline("ledger_line", h["x"] - hw / 2 - 0.35 * IL, h["x"] + hw / 2 + 0.35 * IL, y, 2.0)

    def _beam_voice(self, evs, time, n_layers):
        compound = time[1] >= 8 and time[0] % 3 == 0 and time[0] > 3
        beat = F(3, 2) if compound else (F(2) if time == (2, 2) else F(1))
        groups = []
        cur = None
        for e in evs:
            beamable = e.kind == "n" and TYPE_BEAMS[e.typ] > 0
            key = ("t", e.tuplet[4]) if e.tuplet else ("b", e.onset // beat)
            if beamable and cur is not None and cur[0] == key:
                cur[1].append(e)
            else:
                cur = (key, [e]) if beamable else None
                if cur:
                    groups.append(cur)
        for key, es in groups:
            if len(es) == 1:
                self._flag(es[0])
            else:
                self._beam(es)
        for e in evs:
            if e.kind == "n" and e.stem and not getattr(e, "_stemmed", False):
                self._stem(e, 3.5 * IL)
        # tuplet numbers / brackets
        tg = {}
        for e in evs:
            if e.tuplet and e.kind in ("n", "r"):
                tg.setdefault(e.tuplet[4], []).append(e)
        for gid, es in tg.items():
            a, b, shown, bracket, _ = es[0].tuplet
            if not shown:
                continue
            x0, x1 = es[0].x, es[-1].x
            notes = [e for e in es if e.kind == "n"]
            up = sum(1 for e in notes if e.stem == "up") >= sum(1 for e in notes if e.stem == "down")
            beamed = all(getattr(e, "_beamed", None) == getattr(es[0], "_beamed", None) and
                         getattr(e, "_beamed", None) is not None for e in es)
            if up:
                ys = [getattr(e, "_end_y", None) for e in notes if getattr(e, "_end_y", None) is not None]
                yb = min(ys + [self.tops[es[0].staff - 1] - 0.5 * IL]) - 1.3 * IL
            else:
                ys = [getattr(e, "_end_y", None) for e in notes if getattr(e, "_end_y", None) is not None]
                yb = max(ys + [self.tops[es[0].staff - 1] + 4.5 * IL]) + 1.3 * IL
            cls = f"tuplet_{a}" if a in (2, 3, 4, 5, 6, 7, 9) else "tuplet_other"
            self.add(cls, (x0 + x1) / 2, yb, 0.9 * IL, 1.3 * IL)
            if bracket or not beamed:
                xa, xb = x0 - 0.8 * IL, x1 + 0.8 * IL
                m = (x0 + x1) / 2
                self.hline("tuplet_bracket", xa, m - 0.8 * IL, yb)
                self.hline("tuplet_bracket", m + 0.8 * IL, xb, yb)
                hook = 0.7 * IL if up else -0.7 * IL
                self.vline("tuplet_bracket", xa, min(yb, yb + hook), max(yb, yb + hook))
                self.vline("tuplet_bracket", xb, min(yb, yb + hook), max(yb, yb + hook))
        # ottava lines
        oc = [e for e in evs if e.ottava and e.kind == "n"]
        if oc:
            e0, e1 = oc[0], oc[-1]
            s = e0.staff - 1
            if e0.ottava > 0:
                y = min([h["y"] for e in oc for h in e.heads] + [self.tops[s]]) - 2.5 * IL
                y = min(y, min(getattr(e, "_end_y", 1e9) for e in oc) - 1.0 * IL)
                cls = "ottava_8va" if e0.ottava == 1 else "ottava_15ma"
            else:
                y = max([h["y"] for e in oc for h in e.heads] + [self.tops[s] + 4 * IL]) + 2.5 * IL
                y = max(y, max(getattr(e, "_end_y", -1e9) for e in oc) + 1.0 * IL)
                cls = "ottava_8vb"
            g = self.add(cls, e0.x - 0.3 * IL, y, 1.6 * IL, 1.4 * IL)
            xa = g.x1 + 0.3 * IL
            xb = e1.x + 1.2 * IL
            xx = xa
            while xx < xb:
                self.hline("ottava_line", xx, min(xx + 0.6 * IL, xb), y, 2)
                xx += 1.0 * IL
            self.vline("ottava_line", xb, min(y, y + (0.8 * IL if e0.ottava > 0 else -0.8 * IL)),
                       max(y, y + (0.8 * IL if e0.ottava > 0 else -0.8 * IL)))

    def _stem(self, e, length):
        ys = [h["y"] for h in e.heads]
        if e.stem == "up":
            y0, y1 = min(ys) - length, max(ys)
            e._end_y = y0
        else:
            y0, y1 = min(ys), max(ys) + length
            e._end_y = y1
        self.vline("stem", e.stem_x, y0, y1, 2.0)
        e._stemmed = True

    def _flag(self, e):
        n = TYPE_BEAMS[e.typ]
        if not e.stem:
            return
        length = (3.5 + 0.5 * max(0, n - 2)) * IL
        self._stem(e, length)
        name = {1: "8th", 2: "16th", 3: "32nd", 4: "64th"}[n]
        h = (2.4 + 0.6 * (n - 1)) * IL
        if e.stem == "up":
            self.add(f"flag_{name}_up", e.stem_x + 0.5 * IL, e._end_y + h / 2, 1.0 * IL, h)
        else:
            self.add(f"flag_{name}_down", e.stem_x + 0.5 * IL, e._end_y - h / 2, 1.0 * IL, h)

    def _beam(self, es):
        notes = es
        votes = [e.stem for e in notes if e.stem]
        if len(set(votes)) > 1 and all(len({h["staff"] for h in e.heads}) == 1 for e in notes)                 and getattr(notes[0], "layers", 1) == 1:
            steps = [h["step"] for e in notes for h in e.heads]
            stem = "down" if max(steps) - 4 >= 4 - min(steps) else "up"
        else:
            stem = max(set(votes), key=votes.count) if votes else "up"
        bid = id(es)
        for e in notes:
            if e.stem != stem:
                e.stem = stem
                self._place_heads(e, e.x, stem, e.hw)
                # re-add head glyphs at new positions: rebuild those of this event
                self._rehead(e)
        th, gap = 0.5 * IL, 0.25 * IL
        if stem == "up":
            yb = min(min(h["y"] for h in e.heads) for e in notes) - 3.5 * IL
        else:
            yb = max(max(h["y"] for h in e.heads) for e in notes) + 3.5 * IL
        for e in notes:
            ys = [h["y"] for h in e.heads]
            if stem == "up":
                self.vline("stem", e.stem_x, yb, max(ys), 2.0)
            else:
                self.vline("stem", e.stem_x, min(ys), yb, 2.0)
            e._end_y = yb
            e._stemmed = True
            e._beamed = bid
        nb = [TYPE_BEAMS[e.typ] for e in notes]
        for lvl in range(1, max(nb) + 1):
            off = (lvl - 1) * (th + gap)
            ya, yb2 = (yb + off, yb + off + th) if stem == "up" else (yb - off - th, yb - off)
            i = 0
            while i < len(notes):
                if nb[i] < lvl:
                    i += 1
                    continue
                j = i
                while j + 1 < len(notes) and nb[j + 1] >= lvl:
                    j += 1
                if j > i:
                    self.rect("beam", notes[i].stem_x - 1, ya, notes[j].stem_x + 1, yb2)
                else:   # hook
                    if i + 1 < len(notes) and (i == 0 or nb[i - 1] < nb[i + 1]):
                        self.rect("beam", notes[i].stem_x - 1, ya, notes[i].stem_x + 1.0 * IL, yb2)
                    else:
                        self.rect("beam", notes[i].stem_x - 1.0 * IL, ya, notes[i].stem_x + 1, yb2)
                i = j + 1

    def _rehead(self, e):
        # head glyphs were added in _chord: move them
        for h in e.heads:
            for g in self.glyphs:
                if g.cls.startswith("notehead") and abs(g.cy - h["y"]) < 0.1 and abs(g.cx - e.x) < 1.3 * IL \
                        and getattr(g, "_owner", None) in (None, id(e)):
                    pass
        # simplest: remove the event's heads (matched by position) and add again
        keep = []
        hy = {round(h["y"], 2) for h in e.heads}
        for g in self.glyphs:
            if g.cls.startswith("notehead") and round(g.cy, 2) in hy and abs(g.cx - e.x) < 1.3 * IL:
                continue
            keep.append(g)
        self.glyphs = keep
        head_cls = {"1": "notehead_whole", "2": "notehead_half"}.get(e.typ, "notehead_black")
        for h in e.heads:
            self.add(head_cls, h["x"], h["y"], e.hw, 1.0 * IL)

    # ------------------------------------------------------------------ rasterise
    def render(self):
        W = int(self.sys_x1 + 60)
        H = int(self.tops[-1] + 4 * IL + 6.5 * IL)
        masks = {k: np.zeros((H, W), np.uint8) for k in MASK_NAMES}
        for s in range(self.n):
            for i in range(5):
                y = self.tops[s] + i * IL
                cv2.rectangle(masks["staff_line"], (int(self.sys_x0), int(round(y - 0.8))),
                              (int(self.sys_x1), int(round(y + 0.8))), 1, -1)
        # system start line
        cv2.rectangle(masks["barline_thin"], (int(self.sys_x0), int(self.tops[0])),
                      (int(self.sys_x0 + 1), int(self.tops[-1] + 4 * IL)), 1, -1)
        for name, items in self.lines.items():
            for it in items:
                if it[0] == "rect":
                    _, x0, y0, x1, y1 = it
                    cv2.rectangle(masks[name], (int(round(x0)), int(round(y0))),
                                  (int(round(x1)) - 1 if x1 - x0 >= 1.5 else int(round(x0)),
                                   int(round(y1)) - 1 if y1 - y0 >= 1.5 else int(round(y0))), 1, -1)
                else:
                    _, pts, th = it
                    p = np.array([[round(a), round(b)] for a, b in pts], np.int32)
                    cv2.polylines(masks[name], [p], False, 1, th)
        img = np.full((H, W), 255, np.uint8)
        for name in ("staff_line", "ledger_line", "stem", "beam", "barline_thin", "barline_thick", "tie",
                     "tuplet_bracket", "ending_bracket", "ottava_line"):
            img[masks[name] > 0] = 0
        for g in self.glyphs:
            x0, y0, x1, y1 = int(g.x0), int(g.y0), int(g.x1), int(g.y1)
            if g.cls.startswith("notehead"):
                cv2.ellipse(img, (int(g.cx), int(g.cy)), (int(g.w / 2), int(g.h / 2)), -20, 0, 360, 0,
                            -1 if "black" in g.cls else 2)
                cv2.ellipse(masks["notehead_any"], (int(g.cx), int(g.cy)), (int(g.w / 2), int(g.h / 2)), -20, 0,
                            360, 1, -1)
            else:
                cv2.rectangle(img, (x0, y0), (x1, y1), 60, 2)
        fm = {k: v.astype(np.float32) for k, v in masks.items()}
        return img, fm


def engrave(spec):
    e = Engraver(spec).build()
    img, masks = e.render()
    d = Detections(img, e.glyphs, masks, "toy", truth=e.truth, interline=IL)
    return d


# ----------------------------------------------------------------------------- comparison
def result_notes(res):
    """[(measure index, [(onset, dur, midi, grace)])] of a solved SystemResult."""
    out = []
    for m in res.measures:
        ns = []
        for e in m.events:
            if e.kind != "chord":
                continue
            for n in e.notes:
                ns.append((F(e.onset), F(e.dur), n.midi, False))
            for g in e.graces:
                for n in g.notes:
                    ns.append((F(e.onset), F(0), n.midi, True))
        out.append((F(m.length) if m.length is not None else None, sorted(ns)))
    return out


def truth_notes(truth):
    out = []
    for m in truth["measures"]:
        ns = []
        for n in m["notes"]:
            for md in n["midis"]:
                ns.append((F(n["onset"]), F(n["dur"]), md, bool(n["grace"])))
        out.append((F(m["len"]), sorted(ns)))
    return out


def compare(res, truth):
    """(n bars, n exact, details) with an exact bar = same length and the same
    multiset of (onset, duration, midi, grace)."""
    a, b = result_notes(res), truth_notes(truth)
    n = max(len(a), len(b))
    exact = 0
    det = []
    for i in range(n):
        ra = a[i] if i < len(a) else (None, [])
        rb = b[i] if i < len(b) else (None, [])
        ok = ra[0] == rb[0] and ra[1] == rb[1]
        exact += ok
        if not ok:
            det.append((i, ra, rb))
    return n, exact, det


# ----------------------------------------------------------------------------- random systems
DUR_TOK = {F(4): "/1", F(3): "/2.", F(2): "/2", F(3, 2): "/4.", F(1): "/4", F(3, 4): "/8.", F(1, 2): "/8",
           F(3, 8): "/16.", F(1, 4): "/16", F(1, 8): "/32", F(7, 4): "/4..", F(7, 8): "/8.."}
SIMPLE_BEATS = [([F(1)], 4), ([F(1, 2)] * 2, 4), ([F(1, 4)] * 4, 2), ([F(3, 4), F(1, 4)], 2),
                ([F(1, 2), F(1, 4), F(1, 4)], 2), ([F(1, 4), F(1, 4), F(1, 2)], 1), ("trip", 1),
                ([F(1, 4), F(3, 4)], 0.5)]
COMPOUND_BEATS = [([F(3, 2)], 3), ([F(1), F(1, 2)], 3), ([F(1, 2)] * 3, 4), ([F(1, 4)] * 6, 1),
                  ([F(3, 4), F(1, 4), F(1, 2)], 1), ([F(1, 2), F(1)], 1)]


def _wpick(rng, items):
    tot = sum(w for _, w in items)
    r = rng.random() * tot
    for it, w in items:
        r -= w
        if r <= 0:
            return it
    return items[-1][0]


def _ptok(d, alter, fifths):
    letter, octv = STEPS[d % 7], d // 7
    acc = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "x"}[alter]
    if alter == 0 and key_alter(letter, fifths) != 0:
        acc = "n"
    return f"{letter}{acc}{octv}"


def _diatonic_pitch(rng, lo, hi, fifths):
    """A sounding pitch between diatonic indexes lo..hi, mostly in the key."""
    d = rng.randint(lo, hi)
    alter = key_alter(STEPS[d % 7], fifths)
    if rng.random() < 0.08:
        alter = max(-1, min(1, alter + rng.choice([-1, 1])))
    return d, _ptok(d, alter, fifths)


def random_spec(rng, n_meas=None):
    """A random but well-formed system for the toy engraver."""
    times = [((4, 4), 5), ((3, 4), 3), ((2, 4), 2), ((6, 8), 2), ((2, 2), 1), ((12, 8), 1), ((3, 8), 1),
             ((9, 8), 1)]
    time = _wpick(rng, times)
    fifths = rng.choice([0, 0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6])
    compound = time[1] == 8 and time[0] % 3 == 0
    beat = F(3, 2) if compound else (F(2) if time == (2, 2) else F(1))
    L = F(4 * time[0], time[1])
    n_beats = int(L / beat)
    n_meas = n_meas or rng.randint(2, 5)
    clefs = [("G", 2, 0), ("F", 4, 0)]
    if rng.random() < 0.1:
        clefs = [("G", 2, 0), ("G", 2, 0)]
    pickup = rng.random() < 0.2 and n_beats > 1
    measures = []
    for mi in range(n_meas):
        voices = []
        Lm = beat * rng.randint(1, n_beats - 1) if (pickup and mi == 0) else L
        for staff in (1, 2):
            bottom = clef_bottom(clefs[staff - 1])
            n_v = 2 if rng.random() < 0.18 else 1
            for v in range(n_v):
                if n_v == 1:
                    lo, hi = (bottom - 1, bottom + 11) if staff == 1 else (bottom - 3, bottom + 9)
                elif v == 0:
                    lo, hi = bottom + 5, bottom + 11
                else:
                    lo, hi = bottom - 3, bottom + 2
                if n_v == 1 and rng.random() < 0.06 and Lm == L:
                    voices.append((staff, "R"))
                    continue
                toks = []
                t = F(0)
                if n_v == 2 and v == 1 and rng.random() < 0.3 and Lm > beat:
                    toks.append("s" + DUR_TOK[beat])
                    t += beat
                prev = None
                while t < Lm:
                    left = Lm - t
                    durs = None
                    if t % beat == 0 and rng.random() < 0.25:
                        opts = [d for d in (F(4), F(3), F(2), beat * 2, beat) if d <= left and d in DUR_TOK]
                        if opts:
                            durs = [rng.choice(opts)]
                    if durs is None:
                        pat = _wpick(rng, COMPOUND_BEATS if compound else SIMPLE_BEATS)
                        if pat == "trip":
                            if beat != 1 or left < 1:
                                pat = [F(1)]
                            else:
                                shown = rng.random() < 0.8
                                toks.append("3(" if shown else "3n(")
                                for k in range(3):
                                    # engravers print the 3 whenever a rest is in the group
                                    if shown and k == 0 and rng.random() < 0.15:
                                        toks.append("r/8")
                                    else:
                                        toks.append(_diatonic_pitch(rng, lo, hi, fifths)[1] + "/8")
                                toks.append(")")
                                t += 1
                                prev = None
                                continue
                        if sum(pat) > left:
                            pat = [left] if left in DUR_TOK else [F(1, 4)] * int(left / F(1, 4))
                        durs = pat
                    for dd in durs:
                        if rng.random() < 0.12:
                            toks.append("r" + DUR_TOK[dd])
                            prev = None
                        else:
                            n_heads = _wpick(rng, [(1, 6), (2, 2), (3, 1.2), (4, 0.4)]) if n_v == 1 else \
                                _wpick(rng, [(1, 6), (2, 1)])
                            d0, p0 = _diatonic_pitch(rng, lo, max(lo, hi - 4), fifths)
                            heads = [p0]
                            dd_ = d0
                            for _ in range(n_heads - 1):
                                dd_ += rng.choice([2, 2, 3, 4])
                                if dd_ > hi + 3:
                                    break
                                heads.append(_ptok(dd_, key_alter(STEPS[dd_ % 7], fifths), fifths))
                            if prev is not None and rng.random() < 0.12:
                                heads = prev
                                toks[-1] = toks[-1] + "~"
                            elif rng.random() < 0.04:
                                toks.append(("gs:" if rng.random() < 0.6 else "g:")
                                            + _diatonic_pitch(rng, lo + 1, hi, fifths)[1] + "/8")
                            body = heads[0] if len(heads) == 1 else "[" + ",".join(heads) + "]"
                            toks.append(body + DUR_TOK[dd])
                            prev = heads
                        t += dd
                voices.append((staff, " ".join(toks)))
        measures.append({"voices": voices})
    if n_meas >= 3 and rng.random() < 0.15:
        measures[0]["rep_start"] = True
        measures[-1]["rep_end"] = True
    return {"staves": 2, "clefs": clefs, "fifths": fifths, "time": time, "measures": measures}
