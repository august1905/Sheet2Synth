"""Render an MEI score with Verovio and cut it into app-style system images
with exact pixel and semantic ground truth.

    samples = render_score(mei, rng, font=None)   # -> list of Sample

Each Sample has .img (uint8, 0 = ink), .mask (uint16 bits, taxonomy.MASK_BITS)
and .gt (json-able dict, schema in train/README.md).

Pipeline per page:
  1. Verovio lays the score out with randomized engraving options and font.
  2. The page SVG is walked once: every drawn primitive gets a mask class
     (css class "kN") and, if it is a glyph object, a box computed from the
     SMuFL font metrics. Lines (staff, ledger, stems, beams, barlines, ties,
     slurs, brackets) are recorded as geometry.
  3. resvg renders the page: the anti-aliased image at 20 px per staff space,
     5 mask passes (3 classes per pass in the cyan/magenta/yellow channels with
     multiply blending, so overlapping classes keep both bits) and one pass
     with every text in its own flat colour (text boxes).
  4. Each system is cut out exactly as sheet2synth.video.canonicalize does it
     (same staff bands, same neighbour intrusion), with the analytic staff
     positions (S = 20, f = 1, so every band is an integer translation) and the
     ground truth is moved with its band.
Coordinates in the ground truth are continuous pixel coordinates: pixel
(row r, col c) covers [c, c+1) x [r, r+1).
"""
import glob
import importlib.util
import math
import os
import random
import re
from fractions import Fraction as F

import cv2
import numpy as np
import resvg_py
import verovio
from lxml import etree

import meisem
import taxonomy as T

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DATA = r"C:\Users\augus\s2s_data\reader"
FONT_DIR = os.path.join(DATA, "fonts")
SVG_NS = "http://www.w3.org/2000/svg"
XLINK = "{http://www.w3.org/1999/xlink}href"
VRV_DATA = os.path.join(os.path.dirname(verovio.__file__), "data")
FONTS = ["Leipzig", "Bravura", "Leland", "Petaluma", "Gootville"]
S_PX = 20.0
GT_VERSION = 1

verovio.enableLog(verovio.LOG_OFF)


def _load_video():
    """sheet2synth/video.py without importing the app package (it pulls in the
    whole app). Read-only use of the app's own canonicalization."""
    spec = importlib.util.spec_from_file_location("s2s_video", os.path.join(REPO, "sheet2synth", "video.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VIDEO = _load_video()

# text fonts (family name, files); Verovio asks for "Times, serif": the serif
# family decides what text looks like
_WF = r"C:\Windows\Fonts"
TEXT_FONTS = [
    ("Times New Roman", ["times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"], 6),
    ("Georgia", ["georgia.ttf", "georgiab.ttf", "georgiai.ttf", "georgiaz.ttf"], 1),
    ("Palatino Linotype", ["pala.ttf", "palab.ttf", "palai.ttf", "palabi.ttf"], 1.5),
    ("Garamond", ["GARA.TTF", "GARABD.TTF", "GARAIT.TTF"], 1),
    ("Bookman Old Style", ["BOOKOS.TTF", "BOOKOSB.TTF", "BOOKOSI.TTF", "BOOKOSBI.TTF"], 0.7),
    ("Century", ["CENTURY.TTF"], 0.7),
    ("Cambria", ["cambria.ttc", "cambriab.ttf", "cambriai.ttf", "cambriaz.ttf"], 0.8),
    ("Constantia", ["constan.ttf", "constanb.ttf", "constani.ttf", "constanz.ttf"], 0.5),
    ("Arial", ["arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"], 0.8),
    ("Calibri", ["calibri.ttf", "calibrib.ttf", "calibrii.ttf", "calibriz.ttf"], 0.4),
]
TEXT_FONTS = [(fam, [os.path.join(_WF, f) for f in files if os.path.exists(os.path.join(_WF, f))], w)
              for fam, files, w in TEXT_FONTS]
TEXT_FONTS = [t for t in TEXT_FONTS if t[1]]
SMUFL_TEXT = sorted(glob.glob(os.path.join(FONT_DIR, "*.ttf")))

# ---------------------------------------------------------------- font metrics
_METRICS = {}


def metrics(font):
    if font not in _METRICS:
        d = {}
        path = os.path.join(VRV_DATA, f"{font}.xml")
        root = etree.parse(path).getroot()
        for g in root.iter("g"):
            c = g.get("c")
            if c:
                d[c] = (float(g.get("x") or 0), float(g.get("y") or 0), float(g.get("w") or 0),
                        float(g.get("h") or 0))
        _METRICS[font] = d
    return _METRICS[font]


def glyph_box(font, code, tx, ty, s):
    """Internal-unit box (x0, y0, x1, y1) of a glyph drawn with
    <use transform="translate(tx, ty) scale(s)">."""
    m = metrics(font).get(code) or metrics("Leipzig").get(code) or metrics("Bravura").get(code)
    if m is None:
        return None
    gx, gy, gw, gh = m
    return (tx + s * gx, ty - s * (gy + gh), tx + s * (gx + gw), ty - s * gy)


# ---------------------------------------------------------------- engraving options
def random_options(rng, n_staves, font=None):
    font = font or rng.choice(FONTS)
    width_px = rng.choice([rng.uniform(1300, 2000), rng.uniform(1900, 2700), rng.uniform(2500, 3300)])
    pw = int(width_px * 0.9)            # Verovio px at scale 100 (18 px / space) -> ours 20 px / space
    ph = int(pw * rng.uniform(1.25, 1.5))
    o = {
        "font": font, "pageWidth": pw, "pageHeight": ph, "scale": 100,
        "pageMarginLeft": rng.randint(20, 140), "pageMarginRight": rng.randint(20, 140),
        "pageMarginTop": rng.randint(20, 160), "pageMarginBottom": rng.randint(20, 120),
        "header": "none", "footer": "none", "breaks": "auto",
        "adjustPageHeight": False, "justifyVertically": rng.random() < 0.4,
        "spacingStaff": rng.choice([rng.randint(4, 10), rng.randint(8, 14), rng.randint(12, 22)]),
        "spacingSystem": rng.choice([rng.randint(2, 6), rng.randint(4, 12), rng.randint(10, 20)]),
        "spacingLinear": rng.uniform(0.15, 0.4), "spacingNonLinear": rng.uniform(0.45, 0.72),
        "staffLineWidth": rng.uniform(0.1, 0.25), "stemWidth": rng.uniform(0.14, 0.34),
        "barLineWidth": rng.uniform(0.2, 0.45), "thickBarlineThickness": rng.uniform(0.7, 1.3),
        "ledgerLineThickness": rng.uniform(0.15, 0.4), "ledgerLineExtension": rng.uniform(0.35, 0.7),
        "beamMaxSlope": rng.randint(4, 20), "graceFactor": rng.uniform(0.62, 0.85),
        "tieMidpointThickness": rng.uniform(0.35, 0.75), "slurMidpointThickness": rng.uniform(0.4, 0.8),
        "tupletBracketThickness": rng.uniform(0.12, 0.3), "hairpinThickness": rng.uniform(0.12, 0.3),
        "octaveLineThickness": rng.uniform(0.12, 0.3), "repeatEndingLineThickness": rng.uniform(0.1, 0.3),
        "lyricSize": rng.uniform(3.6, 5.4), "fingeringScale": rng.uniform(0.6, 0.85),
        "multiRestStyle": rng.choice(["auto", "auto", "block", "symbols"]),
        "octaveAlternativeSymbols": rng.random() < 0.3,
        "svgAdditionalAttribute": ["tie@startid", "tie@endid", "slur@startid", "slur@endid"],
    }
    if rng.random() < 0.25:
        o["beamFrenchStyle"] = True
    text = rng.choices(TEXT_FONTS, weights=[t[2] for t in TEXT_FONTS])[0]
    return o, {"text_font": text[0], "text_files": text[1]}


# ---------------------------------------------------------------- svg helpers
_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


def _nums(s):
    return [float(v) for v in _NUM.findall(s or "")]


def _translate_scale(tr):
    m = re.search(r"translate\(\s*([-\d.e]+)[ ,]+([-\d.e]+)\s*\)", tr or "")
    s = re.search(r"scale\(\s*([-\d.e]+)", tr or "")
    return (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0), float(s.group(1)) if s else 1.0


def _path_points(d, samples=12):
    """Points along an SVG path (M/L/C/Z, absolute, as Verovio writes them);
    cubic segments are sampled so a box of the points is the curve's box."""
    toks = re.findall(r"[MLCZHVmlczhv]|-?\d+(?:\.\d+)?(?:e-?\d+)?", d or "")
    pts, cur, cmd, i = [], (0.0, 0.0), None, 0
    start = None
    while i < len(toks):
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in "Zz":
                if start:
                    pts.append(start)
                    cur = start
            continue
        if cmd in ("M", "L"):
            cur = (float(toks[i]), float(toks[i + 1]))
            if cmd == "M":
                start = cur
                cmd = "L"
            pts.append(cur)
            i += 2
        elif cmd == "H":
            cur = (float(toks[i]), cur[1])
            pts.append(cur)
            i += 1
        elif cmd == "V":
            cur = (cur[0], float(toks[i]))
            pts.append(cur)
            i += 1
        elif cmd == "C":
            p1 = (float(toks[i]), float(toks[i + 1]))
            p2 = (float(toks[i + 2]), float(toks[i + 3]))
            p3 = (float(toks[i + 4]), float(toks[i + 5]))
            for k in range(1, samples + 1):
                u = k / samples
                a, b, c, e = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u ** 3
                pts.append((a * cur[0] + b * p1[0] + c * p2[0] + e * p3[0],
                            a * cur[1] + b * p1[1] + c * p2[1] + e * p3[1]))
            cur = p3
            i += 6
        else:      # unsupported relative commands (Verovio doesn't write them)
            i += 1
    return pts


def _segments(d):
    """Straight segments ((x0, y0), (x1, y1)) of an M/L path."""
    toks = re.findall(r"[MLml]|-?\d+(?:\.\d+)?", d or "")
    segs, cur, cmd, i = [], None, None, 0
    while i < len(toks):
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            continue
        p = (float(toks[i]), float(toks[i + 1]))
        i += 2
        if cmd == "L" and cur is not None:
            segs.append((cur, p))
        cur = p
        if cmd == "M":
            cmd = "L"
    return segs


def _box(pts):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _union(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


# glyph code -> object class name
NOTEHEADS = {"E0A4": "black", "E0A3": "half", "E0A2": "whole", "E0A0": "breve", "E0A1": "breve",
             "E0A9": "x", "E0A8": "x", "E0B4": "breve", "E0FB": "half", "E0FA": "black"}
RESTS = {"E4E3": "rest_whole", "E4E4": "rest_half", "E4E5": "rest_quarter", "E4E6": "rest_8th",
         "E4E7": "rest_16th", "E4E8": "rest_32nd", "E4E9": "rest_64th", "E4E2": "rest_whole",
         "E4EA": "rest_64th"}
ACCID = {"E260": "acc_flat", "E261": "acc_natural", "E262": "acc_sharp", "E263": "acc_double_sharp",
         "E264": "acc_double_flat", "E47F": "acc_double_sharp"}
CLEF = {"E050": "clef_G", "E07A": "clef_G", "E062": "clef_F", "E07C": "clef_F", "E05C": "clef_C",
        "E07B": "clef_C", "E052": "clef_G8vb", "E053": "clef_G8va", "E064": "clef_F8vb", "E069": "clef_perc",
        "E05D": "clef_C", "E063": "clef_F"}
TS = {f"E08{d}": f"ts_{d}" for d in range(10)}
TS.update({"E08A": "ts_common", "E08B": "ts_cut"})
FLAG = {"E240": "flag_8th_up", "E241": "flag_8th_down", "E242": "flag_16th_up", "E243": "flag_16th_down",
        "E244": "flag_32nd_up", "E245": "flag_32nd_down", "E246": "flag_64th_up", "E247": "flag_64th_down"}
ARTIC = {"E4A2": "dot_staccato", "E4A3": "dot_staccato", "E4A0": "accent", "E4A1": "accent",
         "E4A4": "tenuto", "E4A5": "tenuto", "E4AC": "marcato", "E4AD": "marcato"}
GROUP_OBJ = {  # g class -> object class for "one object per group" symbols
    "fermata": "fermata", "arpeg": "arpeggio", "trill": "trill", "mordent": "ornament_other",
    "turn": "ornament_other", "dynam": "dynamic", "pedal": "pedal_mark", "breath": "breath_caesura",
    "caesura": "breath_caesura", "bTrem": "tremolo", "fTrem": "tremolo", "mRest": "rest_whole",
    "multiRest": "rest_multi", "segno": "segno", "coda": "coda", "repeatMark": "segno",
}
TEXT_CLASS = {"harm": "chord_symbol", "fing": "fingering", "mNum": "measure_number", "tempo": "tempo_text",
              "dir": "text_other", "syl": "lyric", "voltaBracket": "ending_number", "dynam": "dynamic",
              "reh": "text_other", "label": "text_other", "labelAbbr": "text_other", "pgHead": "text_other",
              "pgFoot": "text_other", "verse": "lyric", "ending": "ending_number"}
LEAVES = {"path", "use", "polygon", "polyline", "ellipse", "rect", "text", "circle", "line"}

PASSES = [("staff_line", "barline_thin", "grace"),
          ("ledger_line", "stem", "beam"),
          ("barline_thick", "tie", "slur"),
          ("tuplet_bracket", "ending_bracket", "ottava_line"),
          ("text", "notehead_any", "other_symbol")]
CHAN_COLOR = ["#00ffff", "#ff00ff", "#ffff00"]      # removes R, G, B (BGR index 2, 1, 0)
CHAN_INDEX = [2, 1, 0]
MASK_THRESH = 166     # channel <= 166 <=> coverage >= 0.35


class Page:
    """One Verovio page: parsed geometry + tagged SVG."""

    def __init__(self, svg, font, opts):
        self.font = font
        self.opts = opts
        self.root = etree.fromstring(svg.encode("utf-8"))
        r = self.root
        self.W0 = float(r.get("width").replace("px", ""))
        self.H0 = float(r.get("height").replace("px", ""))
        ds = r.find(f"{{{SVG_NS}}}svg")
        vb = _nums(ds.get("viewBox"))
        self.s0 = self.W0 / vb[2]
        self.pm = ds.find(f"{{{SVG_NS}}}g[@class='page-margin']")
        (self.mx, self.my), _ = _translate_scale(self.pm.get("transform"))
        self.objects, self.lines = [], []
        self.systems = []        # list of {"staves": [ {lines:[y...], x0, x1, w} ], "measures": [...]}
        self.unknown = {}
        self.texts = []
        self.note_heads = {}     # note id -> list of head object indices
        self._grace_ids = set()
        self.thin_w = opts.get("barLineWidth", 0.3) * 90
        self.thick_w = opts.get("thickBarlineThickness", 1.0) * 90

    # -------------------------------------------------- coordinate transform
    def setup_scale(self):
        sp = []
        for sy in self.systems:
            for st in sy["staves"]:
                ys = st["ys_int"]
                if len(ys) == 5:
                    sp.append((ys[4] - ys[0]) / 4)
        self.sp = float(np.median(sp)) if sp else 180.0
        self.K = S_PX / self.sp                     # px per internal unit (after zoom)
        self.zoom = self.K / self.s0
        self.Wpx = int(math.ceil(self.W0 * self.zoom - 1e-6))
        self.Hpx = int(math.ceil(self.H0 * self.zoom - 1e-6))

    def X(self, x):
        return (x + self.mx) * self.K

    def Y(self, y):
        return (y + self.my) * self.K

    def B(self, b):
        return (self.X(b[0]), self.Y(b[1]), self.X(b[2]), self.Y(b[3]))

    # -------------------------------------------------- walk
    def parse(self, grace_ids):
        self._grace_ids = set(grace_ids)
        self._group_obj = {}
        self._ctx_sys = -1
        # pass 1: systems/staves (needed for the scale)
        for sy_el in self.pm.iter(f"{{{SVG_NS}}}g"):
            if (sy_el.get("class") or "").split()[:1] != ["system"]:
                continue
            staves = {}
            measures = []
            for m_el in sy_el.iter(f"{{{SVG_NS}}}g"):
                if (m_el.get("class") or "").split()[:1] != ["measure"]:
                    continue
                k = 0
                mx0, mx1 = None, None
                for st_el in m_el:
                    if etree.QName(st_el).localname != "g" or (st_el.get("class") or "").split()[:1] != ["staff"]:
                        continue
                    for p in st_el:
                        if etree.QName(p).localname == "path":
                            segs = _segments(p.get("d"))
                            for (x0, y0), (x1, y1) in segs:
                                if abs(y0 - y1) < 1e-6:
                                    rec = staves.setdefault(k, {"ys": {}, "x0": 1e18, "x1": -1e18, "w": []})
                                    rec["ys"].setdefault(round(y0), 0)
                                    rec["x0"] = min(rec["x0"], x0, x1)
                                    rec["x1"] = max(rec["x1"], x0, x1)
                                    rec["w"].append(float(p.get("stroke-width") or 0))
                                    mx0 = min(mx0, x0, x1) if mx0 is not None else min(x0, x1)
                                    mx1 = max(mx1, x0, x1) if mx1 is not None else max(x0, x1)
                    k += 1
                measures.append({"id": m_el.get("id"), "x0": mx0, "x1": mx1})
            sts = []
            for k in sorted(staves):
                rec = staves[k]
                sts.append({"ys_int": sorted(rec["ys"]), "x0_int": rec["x0"], "x1_int": rec["x1"],
                            "w_int": float(np.median(rec["w"])) if rec["w"] else 0.0})
            self.systems.append({"staves": sts, "measures": measures, "el": sy_el})
        self.setup_scale()
        for sy in self.systems:
            for st in sy["staves"]:
                st["ys"] = [self.Y(y) for y in st["ys_int"]]
                st["x0"], st["x1"] = self.X(st["x0_int"]), self.X(st["x1_int"])
                st["lw"] = st["w_int"] * self.K
            for m in sy["measures"]:
                if m["x0"] is not None:
                    m["x0"], m["x1"] = self.X(m["x0"]), self.X(m["x1"])
        # pass 2: every primitive
        sys_index = {id(sy["el"]): i for i, sy in enumerate(self.systems)}
        self._walk(self.pm, {"chain": (), "sys": -1, "staff": None, "measure": None}, sys_index)
        # beam levels / stems
        self._finish()

    def _walk(self, el, ctx, sys_index):
        staff_counter = 0
        for ch in el:
            tag = etree.QName(ch).localname
            if tag == "g":
                cls = (ch.get("class") or "").split()
                c0 = cls[0] if cls else ""
                n = dict(ctx)
                n["chain"] = ctx["chain"] + (c0,)
                gid = ch.get("id")
                if c0 == "system":
                    n["sys"] = sys_index.get(id(ch), -1)
                elif c0 == "measure":
                    n["measure"] = gid
                elif c0 == "staff" and ctx["chain"] and ctx["chain"][-1] == "measure":
                    n["staff"] = staff_counter
                    staff_counter += 1
                if "placeholder" in cls:
                    n["hidden"] = True
                if c0 in ("note", "chord", "rest", "mRest", "multiRest", "beam", "tuplet", "tie", "slur",
                          "octave", "clef", "keySig", "meterSig", "barLine", "dynam", "harm", "fing", "mNum",
                          "tempo", "dir", "syl", "voltaBracket", "ending", "hairpin", "fermata", "arpeg",
                          "trill", "mordent", "turn", "pedal", "breath", "bTrem", "fTrem", "tupletNum",
                          "tupletBracket", "stem", "flag", "accid", "artic", "dots", "keyAccid", "grpSym",
                          "ledgerLines", "notehead", "verse", "caesura", "segno", "coda", "reh"):
                    n[c0] = gid if gid else f"_{c0}{len(self.objects)}_{id(ch)}"
                    n[c0 + "_el"] = ch
                self._walk(ch, n, sys_index)
            elif tag in LEAVES:
                self._leaf(ch, tag, ctx)

    # -------------------------------------------------- classification
    def _obj(self, name, box_int, ctx, owner=None, **flags):
        rec = {"cls": T.CLASSES[name], "name": name, "box": self.B(box_int), "sys": ctx["sys"],
               "staff": ctx.get("staff"), "measure": ctx.get("measure"), "owner": owner}
        rec.update({k: v for k, v in flags.items() if v is not None and v is not False})
        self.objects.append(rec)
        return len(self.objects) - 1

    def _group(self, key, name, box_int, ctx, owner=None, **flags):
        """Union boxes of a multi-glyph symbol into one object."""
        if box_int is None:
            return
        if key in self._group_obj:
            i = self._group_obj[key]
            o = self.objects[i]
            o["box"] = _union(o["box"], self.B(box_int))
        else:
            self._group_obj[key] = self._obj(name, box_int, ctx, owner, **flags)

    def _line(self, kind, ctx, **kw):
        rec = {"kind": kind, "sys": ctx["sys"], "staff": ctx.get("staff"), "measure": ctx.get("measure")}
        rec.update(kw)
        self.lines.append(rec)
        return rec

    def _is_grace(self, ctx):
        for k in ("note", "chord"):
            if ctx.get(k) in self._grace_ids:
                return True
        return False

    def _leaf(self, el, tag, ctx):
        chain = ctx["chain"]
        parent = chain[-1] if chain else ""
        if ctx.get("hidden"):
            el.set("class", "kx")
            return
        mask = "other_symbol"
        grace = self._is_grace(ctx)
        sw = float(el.get("stroke-width") or 0)
        code, tx, ty, sc = None, 0.0, 0.0, 1.0
        gbox = None
        if tag == "use":
            href = el.get(XLINK) or el.get("href") or ""
            code = href[1:].split("-")[0]
            (tx, ty), sc = _translate_scale(el.get("transform"))
            gbox = glyph_box(self.font, code, tx, ty, sc)
        if tag == "text":
            mask = "text"
            kind = next((c for c in reversed(chain) if c in TEXT_CLASS), None)
            name = TEXT_CLASS.get(kind, "text_other")
            if name == "dynamic":
                mask = "text"
            txt = "".join(el.itertext()).strip()
            self.texts.append({"el": el, "name": name, "text": txt, "sys": ctx["sys"], "staff": ctx.get("staff"),
                               "measure": ctx.get("measure"), "owner": ctx.get(kind) if kind else None,
                               "kind": kind})
        elif parent == "staff" and tag == "path":
            mask = "staff_line"
        elif parent == "ledgerLines" and tag == "path":
            mask = "ledger_line"
            for (x0, y0), (x1, y1) in _segments(el.get("d")):
                self._line("ledger", ctx, x0=self.X(min(x0, x1)), x1=self.X(max(x0, x1)), y=self.Y(y0),
                           w=sw * self.K, owner=ctx.get("rest"))
        elif parent == "stem" and tag == "path":
            segs = _segments(el.get("d"))
            if segs:
                (x0, y0), (x1, y1) = segs[0]
                owner = ctx.get("chord") or ctx.get("note")
                if abs(x0 - x1) < 1e-6:
                    mask = "stem"
                    self._line("stem", ctx, x=self.X(x0), y0=self.Y(min(y0, y1)), y1=self.Y(max(y0, y1)),
                               w=sw * self.K, owner=owner, grace=grace)
                else:   # grace-note slash
                    r = sw / 2
                    self._obj("grace_slash", (min(x0, x1) - r, min(y0, y1) - r, max(x0, x1) + r, max(y0, y1) + r),
                              ctx, owner=owner)
        elif parent == "beam" and tag == "polygon":
            mask = "beam"
            pts = [(float(a), float(b)) for a, b in re.findall(r"(-?[\d.]+),(-?[\d.]+)", el.get("points"))]
            self._line("beam", ctx, poly=[(self.X(x), self.Y(y)) for x, y in pts], owner=ctx.get("beam"),
                       beam_el=ctx.get("beam_el"), grace=grace, el=el)
        elif parent == "barLine" and tag == "path":
            segs = _segments(el.get("d"))
            thick = sw > (self.thin_w + self.thick_w) / 2
            mask = "barline_thick" if thick else "barline_thin"
            for (x0, y0), (x1, y1) in segs:
                self._line("barline", ctx, x=self.X(x0), y0=self.Y(min(y0, y1)), y1=self.Y(max(y0, y1)),
                           w=sw * self.K, thick=thick, owner=ctx.get("barLine"))
        elif parent == "system" and tag == "path":      # system start line
            mask = "barline_thin"
            for (x0, y0), (x1, y1) in _segments(el.get("d")):
                self._line("barline", ctx, x=self.X(x0), y0=self.Y(min(y0, y1)), y1=self.Y(max(y0, y1)),
                           w=sw * self.K, thick=False, owner="system_start")
        elif parent in ("tie", "slur") and tag == "path":
            mask = parent
            pts = _path_points(el.get("d"))
            gel = ctx.get(parent + "_el")
            d = _nums(el.get("d"))
            p0 = (d[0], d[1]) if len(d) >= 2 else pts[0]
            p1 = (d[6], d[7]) if len(d) >= 8 else pts[-1]
            self._line(parent, ctx, p0=(self.X(p0[0]), self.Y(p0[1])), p1=(self.X(p1[0]), self.Y(p1[1])),
                       box=self.B(_box(pts)), owner=ctx.get(parent),
                       start=(gel.get("data-startid") or "").lstrip("#") if gel is not None else None,
                       end=(gel.get("data-endid") or "").lstrip("#") if gel is not None else None)
        elif parent == "tupletBracket" and tag == "polyline":
            mask = "tuplet_bracket"
            pts = [(float(a), float(b)) for a, b in re.findall(r"(-?[\d.]+),(-?[\d.]+)", el.get("points"))]
            self._line("tuplet_bracket", ctx, pts=[(self.X(x), self.Y(y)) for x, y in pts], owner=ctx.get("tuplet"),
                       w=sw * self.K)
        elif "octave" in chain and tag in ("path", "polyline"):
            mask = "ottava_line"
            if tag == "path":
                pts = _path_points(el.get("d"))
            else:
                pts = [(float(a), float(b)) for a, b in re.findall(r"(-?[\d.]+),(-?[\d.]+)", el.get("points"))]
            self._line("ottava_line", ctx, pts=[(self.X(x), self.Y(y)) for x, y in pts], owner=ctx.get("octave"),
                       w=sw * self.K)
        elif parent == "voltaBracket" and tag in ("path", "polyline"):
            mask = "ending_bracket"
            pts = _path_points(el.get("d")) if tag == "path" else \
                [(float(a), float(b)) for a, b in re.findall(r"(-?[\d.]+),(-?[\d.]+)", el.get("points"))]
            self._line("ending_bracket", ctx, pts=[(self.X(x), self.Y(y)) for x, y in pts],
                       owner=ctx.get("voltaBracket"), w=sw * self.K)
        elif parent == "hairpin" and tag == "polyline":
            pts = [(float(a), float(b)) for a, b in re.findall(r"(-?[\d.]+),(-?[\d.]+)", el.get("points"))]
            self._group(("hairpin", ctx.get("hairpin")), "hairpin", _box(pts), ctx, owner=ctx.get("hairpin"))
        elif parent == "dots" and tag == "ellipse":
            cx, cy = float(el.get("cx")), float(el.get("cy"))
            rx, ry = float(el.get("rx")), float(el.get("ry"))
            owner = ctx.get("chord") or ctx.get("note") or ctx.get("rest")
            self._obj("dot_augmentation", (cx - rx, cy - ry, cx + rx, cy + ry), ctx, owner=owner)
        elif tag == "use" and parent == "notehead":
            kind = NOTEHEADS.get(code, "black")
            if grace and kind in ("black", "half", "whole"):
                kind = "small_" + kind
            i = self._obj("notehead_" + kind, gbox, ctx, owner=ctx.get("note"))
            self.note_heads.setdefault(ctx.get("note"), []).append(i)
            mask = "notehead_any"
        elif tag == "use" and parent == "accid":
            name = ACCID.get(code)
            if name:
                self._obj(name, gbox, ctx, owner=ctx.get("note"), small=grace or None)
            elif code in ("E26A", "E26B"):
                self._obj("parenthesis", gbox, ctx, owner=ctx.get("note"))
        elif tag == "use" and parent == "keyAccid":
            name = ACCID.get(code)
            if name:
                self._obj(name, gbox, ctx, owner=ctx.get("keySig"), keysig=True)
        elif tag == "use" and parent == "clef":
            key = ("clef", ctx.get("clef"))
            name = CLEF.get(code)
            change = "layer" in chain
            if name:
                self._group(key, name, gbox, ctx, owner=ctx.get("clef"), change=change)
                if code in ("E07A", "E07B", "E07C"):
                    self.objects[self._group_obj[key]]["change"] = True
            else:   # octave digit of a clef: part of the clef object
                self._group(key, "clef_G", gbox, ctx, owner=ctx.get("clef"), change=change, digit=code)
        elif tag == "use" and parent == "meterSig":
            name = TS.get(code)
            if name:
                self._obj(name, gbox, ctx, owner=ctx.get("meterSig"))
        elif tag == "use" and parent == "flag":
            name = FLAG.get(code)
            if name:
                self._obj(name, gbox, ctx, owner=ctx.get("chord") or ctx.get("note"), small=grace or None)
        elif tag == "use" and parent == "artic":
            name = ARTIC.get(code, "artic_other")
            self._obj(name, gbox, ctx, owner=ctx.get("chord") or ctx.get("note"))
        elif tag == "use" and parent == "rest":
            name = RESTS.get(code)
            if name:
                self._obj(name, gbox, ctx, owner=ctx.get("rest"))
        elif tag == "use" and parent == "barLine" and code == "E044":
            self._obj("repeat_dots", gbox, ctx, owner=ctx.get("barLine"))
        elif tag == "use" and parent == "tupletNum":
            key = ("tupletNum", ctx.get("tupletNum"))
            self._group(key, "tuplet_other", gbox, ctx, owner=ctx.get("tuplet"))
            o = self.objects[self._group_obj[key]]
            o.setdefault("digits", []).append(code)
        elif tag == "use" and "octave" in chain:
            key = ("octave", ctx.get("octave"))
            self._group(key, "ottava_8va", gbox, ctx, owner=ctx.get("octave"))
            self.objects[self._group_obj[key]].setdefault("digits", []).append(code)
        elif tag == "use" and parent in ("multiRestNum",) or (tag in ("use", "rect", "path", "polygon")
                                                                and "multiRest" in chain):
            box = gbox if tag == "use" else (_box(_path_points(el.get("d"))) if tag == "path" else
                                             self._rect_box(el) if tag == "rect" else None)
            self._group(("multiRest", ctx.get("multiRest")), "rest_multi", box, ctx, owner=ctx.get("multiRest"))
        elif parent == "grpSym":
            if tag == "path":
                pts = _path_points(el.get("d"))
                self._group(("grpSym", ctx.get("grpSym")), "brace", _box(pts), ctx, owner=ctx.get("grpSym"))
            else:
                box = gbox if tag == "use" else self._rect_box(el) if tag == "rect" else None
                self._group(("bracket", ctx.get("grpSym")), "bracket", box, ctx, owner=ctx.get("grpSym"))
        elif tag in ("use", "rect", "path", "polygon", "polyline", "ellipse"):
            g = next((c for c in reversed(chain) if c in GROUP_OBJ), None)
            box = gbox if tag == "use" else self._rect_box(el) if tag == "rect" else \
                _box(_path_points(el.get("d"))) if tag == "path" else None
            if g == "mRest":
                self._group(("mRest", ctx.get("mRest")), "rest_whole", box, ctx, owner=ctx.get("mRest"), mrest=True)
            elif g == "trill" and code not in ("E566", None):
                pass     # wavy extender: mask only
            elif g:
                self._group((g, ctx.get(g)), GROUP_OBJ[g], box, ctx, owner=ctx.get(g))
            elif "syl" in chain or "verse" in chain:
                mask = "text"     # lyric connectors
            else:
                key = "/".join(chain[-3:]) + ":" + tag + (":" + code if code else "")
                self.unknown[key] = self.unknown.get(key, 0) + 1
        # paint class
        cls = "k%d" % T.MASK_BITS[mask]
        if grace:
            cls += " kg"
        el.set("class", cls)

    def _rect_box(self, el):
        x, y = float(el.get("x") or 0), float(el.get("y") or 0)
        return (x, y, x + float(el.get("width") or 0), y + float(el.get("height") or 0))

    def _finish(self):
        # tuplet / ottava classes from their digits
        for o in self.objects:
            if o["name"] == "tuplet_other" and o.get("digits"):
                ds = []
                for c in o["digits"]:
                    if c.startswith("E88") and c[3] in "0123456789":
                        ds.append(c[3])
                    else:
                        break
                if ds:
                    num = int("".join(ds))
                    o["num"] = num
                    o["cls"] = T.tuplet_class(num)
                    o["name"] = T.NAMES[o["cls"]]
                if any(not (c.startswith("E88") and c[3] in "0123456789") for c in o["digits"]):
                    o["ratio"] = True
            if o["name"] == "ottava_8va" and o.get("digits"):
                fif = any(c in ("E514", "E515", "E516", "E51D") for c in o["digits"])
                o["fifteen"] = fif
        # beams: which stems (notes) does each polygon cover
        notes_in = {}
        for ln in self.lines:
            if ln["kind"] == "beam" and ln.get("beam_el") is not None:
                key = ln["owner"]
                if key not in notes_in:
                    ids = [g.get("id") for g in ln["beam_el"].iter(f"{{{SVG_NS}}}g")
                           if (g.get("class") or "").split()[:1] in (["note"], ["chord"])]
                    notes_in[key] = set(ids)
                ln["members"] = notes_in[key]
        stems = [ln for ln in self.lines if ln["kind"] == "stem"]
        for ln in self.lines:
            if ln["kind"] != "beam":
                continue
            xs = [p[0] for p in ln["poly"]]
            x0, x1 = min(xs), max(xs)
            cov = []
            for s in stems:
                if s["owner"] in ln.get("members", ()) and x0 - 1.0 <= s["x"] <= x1 + 1.0:
                    cov.append(s["owner"])
            ln["covers"] = cov
            ln.pop("beam_el", None)
            ln["members"] = sorted(ln.get("members", []))
            mem = ln["members"]
            if mem and all(m in self._grace_ids for m in mem):
                ln["grace"] = True
                el = ln.pop("el", None)
                if el is not None and "kg" not in el.get("class", ""):
                    el.set("class", el.get("class", "") + " kg")
            ln.pop("el", None)
        # beam levels: rank by distance from the stem tips (outermost = 0)
        by_beam = {}
        for ln in self.lines:
            if ln["kind"] == "beam":
                by_beam.setdefault(ln["owner"], []).append(ln)
        stem_of = {s["owner"]: s for s in stems}
        for b, polys in by_beam.items():
            for ln in polys:
                ys = [p[1] for p in ln["poly"]]
                ymid = (min(ys) + max(ys)) / 2
                lv = 0
                for s_id in ln["covers"][:1]:
                    s = stem_of.get(s_id)
                    if s is None:
                        continue
                    # tip = stem end touching a beam: the end nearer to this polygon
                    tip = s["y0"] if abs(s["y0"] - ymid) < abs(s["y1"] - ymid) else s["y1"]
                    up = tip == s["y0"]
                    for o in polys:
                        if o is ln or not set(o["covers"]) & {s_id}:
                            continue
                        oys = [p[1] for p in o["poly"]]
                        om = (min(oys) + max(oys)) / 2
                        if (up and om < ymid) or (not up and om > ymid):
                            lv += 1
                ln["level"] = lv


# ---------------------------------------------------------------- rasterization
def _style_insert(svg_bytes, css):
    return svg_bytes.replace(b"</style>", css.encode() + b"</style>", 1)


def rasterize(svg_bytes, zoom, fonts, serif, mode="aa", W=None, H=None):
    kw = dict(svg_string=svg_bytes.decode("utf-8"), zoom=zoom, background="#ffffff", skip_system_fonts=True,
              font_files=fonts, serif_family=serif)
    if mode == "crisp":
        kw.update(shape_rendering="crisp_edges", text_rendering="optimize_speed")
    png = resvg_py.svg_to_bytes(**kw)
    img = cv2.imdecode(np.frombuffer(bytes(png), np.uint8),
                       cv2.IMREAD_GRAYSCALE if mode == "gray" else cv2.IMREAD_COLOR)
    if W is not None:
        img = img[:H, :W]
    return img


def render_page_images(page, svg_bytes, fonts, serif):
    z = page.zoom
    gray = rasterize(svg_bytes, z, fonts, serif, mode="gray")
    H, W = gray.shape
    all_bits = [f"k{b}" for b in range(16)] + ["kx"]
    mask = np.zeros((H, W), np.uint16)
    blend = ",".join("." + c for c in all_bits + ["kg"]) + "{mix-blend-mode:multiply}"
    fill = "ellipse,path,polygon,rect,use,text,circle{fill:currentColor}"
    for pas in PASSES:
        bits = [T.MASK_BITS[n] for n in pas]
        hide = ",".join(f".k{b}" for b in range(16) if b not in bits) + ",.kx{visibility:hidden}"
        css = [blend, fill, hide]
        for ch, n in enumerate(pas):
            if n == "grace":
                css.append(f".kg{{visibility:visible;color:{CHAN_COLOR[ch]}}}")
            else:
                css.append(f".k{T.MASK_BITS[n]}{{color:{CHAN_COLOR[ch]}}}")
        img = rasterize(_style_insert(svg_bytes, "".join(css)), z, fonts, serif, mode="color")[:H, :W]
        for ch, n in enumerate(pas):
            on = img[..., CHAN_INDEX[ch]] <= MASK_THRESH
            mask[on] |= np.uint16(1 << T.MASK_BITS[n])
    # text boxes: every text in its own flat colour
    boxes = {}
    if page.texts:
        css = [",".join(f".k{b}" for b in range(16)) + ",.kx{visibility:hidden}"]
        for i, t in enumerate(page.texts):
            c = i + 1
            col = f"#{(c >> 16) & 255:02x}{(c >> 8) & 255:02x}{c & 255:02x}"
            t["el"].set("class", t["el"].get("class", "") + f" t{i}")
            css.append(f".t{i}{{visibility:visible;fill:{col}}}")
        sv = etree.tostring(page.root)
        img = rasterize(_style_insert(sv, "".join(css)), z, fonts, serif, mode="crisp")[:H, :W]
        code = (img[..., 2].astype(np.int32) << 16) | (img[..., 1].astype(np.int32) << 8) | img[..., 0]
        ys, xs = np.nonzero(code != 0xFFFFFF)
        if len(ys):
            ids = code[ys, xs] - 1
            order = np.argsort(ids, kind="stable")
            ids, ys, xs = ids[order], ys[order], xs[order]
            cuts = np.flatnonzero(np.diff(ids)) + 1
            for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(ids)]):
                i = int(ids[a])
                if 0 <= i < len(page.texts):
                    boxes[i] = (float(xs[a:b].min()), float(ys[a:b].min()), float(xs[a:b].max() + 1),
                                float(ys[a:b].max() + 1))
    return gray, mask, boxes


# ---------------------------------------------------------------- cutting
def _system_dicts(page, sy):
    out = []
    for st in sy["staves"]:
        ys = [y - 0.5 for y in st["ys"]]          # row-index convention of video.find_staves
        out.append({"ys": ys, "top": ys[0], "bot": ys[4], "S": S_PX,
                    "lw": max(1, int(round(st["lw"]))),
                    "x0": int(round(st["x0"])), "x1": int(round(st["x1"]))})
    return out


def bands(dark, norm, system, prev_sys, next_sys, layout):
    """Replica of video.canonicalize's band geometry (f = 1). Returns
    (x0, x1, W, [(up, lo, y_dst)]) or None."""
    V = VIDEO
    S = float(np.mean([s["S"] for s in system]))
    pa, pb = V._paper_span(norm, system, S)
    x0 = int(max(pa, min(s["x0"] for s in system) - 1.5 * S))
    x1 = int(min(pb, max(s["x1"] for s in system) + 0.5 * S))
    if x1 - x0 < 10 * S:
        return None
    barrier = V._barrier_rows(dark, x0, x1, S, system)
    n = len(system)
    out = []
    for k, st in enumerate(system):
        if k == 0:
            up = st["top"] - V.MARGIN_TOP * S
            if prev_sys is not None:
                up = max(up, (prev_sys[-1]["bot"] + st["top"]) / 2)
        else:
            up = (system[k - 1]["bot"] + st["top"]) / 2
        if k == n - 1:
            lo = st["bot"] + V.MARGIN_BOT * S
            if next_sys is not None:
                lo = min(lo, (st["bot"] + next_sys[0]["top"]) / 2)
        else:
            lo = (st["bot"] + system[k + 1]["top"]) / 2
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
        y_dst = int(round(layout.tops[k] - (st["top"] - up)))
        out.append((up, lo, y_dst))
    return x0, x1, x1 - x0, out


def paste(src, x0, W, bnds, H, fill, op):
    out = np.full((H, W) + src.shape[2:], fill, src.dtype)
    for up, lo, y_dst in bnds:
        band = src[up:lo, x0:x0 + W]
        sy, dy = max(0, -y_dst), max(0, y_dst)
        hh = min(band.shape[0] - sy, H - dy)
        if hh > 0:
            region = out[dy:dy + hh]
            op(region, band[sy:sy + hh], out=region)
    return out


class Cut:
    """Maps page coordinates into the cut system image."""

    def __init__(self, x0, W, H, bnds, system):
        self.x0, self.W, self.H = x0, W, H
        self.b = bnds
        # owner ranges: split at the midpoints between staves
        self.own = []
        for k, (up, lo, yd) in enumerate(bnds):
            a = up if k == 0 else (system[k - 1]["bot"] + system[k]["top"]) / 2 + 0.5
            z = lo if k == len(bnds) - 1 else (system[k]["bot"] + system[k + 1]["top"]) / 2 + 0.5
            self.own.append((a, z))

    def band_of(self, y):
        for k, (a, z) in enumerate(self.own):
            if a <= y < z:
                return k
        return None

    def ty(self, y, k=None):
        """Page y -> image y (None if outside every band)."""
        if k is None:
            k = self.band_of(y)
        if k is None:
            return None
        up, lo, yd = self.b[k]
        if not (up <= y <= lo):
            return None
        return y - up + yd

    def ty_clip(self, y):
        k = self.band_of(y)
        if k is None:
            if y < self.own[0][0]:
                k, y = 0, self.own[0][0]
            else:
                k, y = len(self.b) - 1, self.own[-1][1] - 1e-6
        up, lo, yd = self.b[k]
        y = min(max(y, up), lo)
        return y - up + yd

    def tx(self, x):
        return x - self.x0

    def offset(self, k):
        up, lo, yd = self.b[k]
        return yd - up

    def box(self, b):
        """Page box -> (image box clipped to the image, visible fraction, split)
        or None. Small boxes move with the band holding their centre (a
        notehead cut by the band boundary is "split"); tall ones (braces,
        arpeggios, slurs) map each edge with its own band."""
        x0, y0, x1, y1 = b
        area = max(1e-6, (x1 - x0) * (y1 - y0))
        vis_h = 0.0
        for (a, z) in self.own:
            vis_h += max(0.0, min(y1, z) - max(y0, a))
        vx0, vx1 = max(x0, self.x0), min(x1, self.x0 + self.W)
        if vx1 <= vx0 or vis_h <= 0:
            return None
        k0, k1 = self.band_of(y0), self.band_of(y1 - 1e-6)
        split = k0 is not None and k1 is not None and k0 != k1
        if y1 - y0 <= 2 * 20.0:
            kc = self.band_of((y0 + y1) / 2)
            if kc is None:
                kc = k0 if k0 is not None else k1
            off = self.offset(kc)
            ny0, ny1 = y0 + off, y1 + off
        else:
            ny0, ny1 = self.ty_clip(y0), self.ty_clip(y1)
            if ny1 < ny0:
                ny0, ny1 = ny1, ny0
        nb = (vx0 - self.x0, max(0.0, ny0), vx1 - self.x0, min(float(self.H), ny1))
        if nb[3] <= nb[1]:
            return None
        frac = ((vx1 - vx0) * min(vis_h, y1 - y0, nb[3] - nb[1])) / area
        return nb, min(1.0, frac), split

    def pt(self, p):
        y = self.ty(p[1])
        if y is None or not (0 <= y <= self.H):
            return None
        return (p[0] - self.x0, y)


def _r(v, nd=2):
    return None if v is None else round(float(v), nd)


def _rb(b):
    return [round(float(v), 2) for v in b]


# ---------------------------------------------------------------- score -> samples
class Sample:
    def __init__(self, img, mask, gt):
        self.img, self.mask, self.gt = img, mask, gt


def layout_for(page_systems, n_staves, rng, jitter=True):
    gaps = []
    for k in range(n_staves - 1):
        g = np.median([(sy[k + 1]["top"] - sy[k]["bot"]) / sy[k]["S"] for sy in page_systems])
        if jitter and rng.random() < 0.15:
            g += rng.uniform(-1.5, 1.5)
        gaps.append(float(min(max(g, 4.0), 13.0)))
    return VIDEO.Layout(n_staves, gaps)


def render_score(mei, rng, font=None, source=None, max_pages=3, check=True, opts=None):
    """MEI string -> list of Sample (one per system)."""
    sem = meisem.parse(mei)
    n_staves = max([n["staff"] for n in sem["notes"]] + [n["staff"] for n in sem["rests"]] + [1])
    if opts is None:
        opts, extra = random_options(rng, n_staves, font)
    else:
        opts, extra = opts
    tk = verovio.toolkit()
    tk.setOptions(opts)
    if not tk.loadData(mei):
        raise RuntimeError("verovio could not load the MEI")
    problems = meisem.verify(tk, sem)
    grace_ids = {n["id"] for n in sem["notes"] if n["grace"]} | \
                {n["chord"] for n in sem["notes"] if n["grace"] and n["chord"]}
    notes_by_id = {n["id"]: n for n in sem["notes"]}
    sem["ottava_shift"] = meisem.ottava_shift(sem)
    rests_by_id = {r["id"]: r for r in sem["rests"]}
    meas_by_id = {m["id"]: m for m in sem["measures"]}
    fonts = extra["text_files"] + SMUFL_TEXT
    serif = extra["text_font"]
    samples = []
    n_pages = tk.getPageCount()
    for p in range(1, min(n_pages, max_pages) + 1):
        svg = tk.renderToSVG(p)
        page = Page(svg, opts["font"], opts)
        page.parse(grace_ids)
        sv = etree.tostring(page.root)
        gray, mask, tboxes = render_page_images(page, sv, fonts, serif)
        for i, t in enumerate(page.texts):
            t["box"] = tboxes.get(i)
        lv = VIDEO.levels(gray)
        dark = VIDEO.binarize(gray, lv)
        norm = VIDEO.normalize(gray, lv)
        sysd = [_system_dicts(page, sy) for sy in page.systems]
        sysd_ok = [i for i, s in enumerate(sysd) if len(s) == n_staves and all(len(st["ys"]) == 5 for st in s)]
        if not sysd_ok:
            continue
        layout = layout_for([sysd[i] for i in sysd_ok], n_staves, rng)
        for j in sysd_ok:
            sd = sysd[j]
            prev_ = sysd[j - 1] if j > 0 and len(sysd[j - 1]) == n_staves else None
            next_ = sysd[j + 1] if j + 1 < len(sysd) and len(sysd[j + 1]) == n_staves else None
            bb = bands(dark, norm, sd, prev_, next_, layout)
            if bb is None:
                continue
            x0, x1, W, bnds = bb
            img = paste(norm, x0, W, bnds, layout.h, 255, np.minimum)
            if check:
                ref = VIDEO.canonicalize(dark, norm, sd, prev_, next_, layout)
                if ref is None or ref.shape != img.shape or not np.array_equal(ref, img):
                    raise AssertionError("cut differs from video.canonicalize")
            msk = paste(mask, x0, W, bnds, layout.h, 0, np.bitwise_or)
            cut = Cut(x0, W, layout.h, bnds, sd)
            gt = build_gt(page, j, cut, layout, sd, sem, notes_by_id, rests_by_id, meas_by_id, opts, extra)
            gt["source"] = dict(source or {}, page=p, system=j, n_systems_page=len(page.systems),
                                n_pages=n_pages)
            gt["checks"] = {"verovio_mismatch": problems[:20], "unknown_svg": dict(page.unknown)}
            samples.append(Sample(img, msk, gt))
    return samples


def build_gt(page, j, cut, layout, sd, sem, notes_by_id, rests_by_id, meas_by_id, opts, extra):
    sy = page.systems[j]
    H, W = cut.H, cut.W
    gt = {"version": GT_VERSION, "size": [H, W],
          "render": {"font": opts["font"], "text_font": extra["text_font"],
                     **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in opts.items()
                        if k not in ("svgAdditionalAttribute", "font")}},
          "layout": {"n_staves": layout.n, "gaps": [round(g, 3) for g in layout.gaps],
                     "tops": [round(t, 2) for t in layout.tops], "S": S_PX,
                     "cut": {"x0": cut.x0, "bands": [list(b) for b in cut.b]}}}
    # staves
    staves = []
    for k, st in enumerate(sy["staves"]):
        ys = [cut.ty(y, k) for y in st["ys"]]
        staves.append({"index": k, "n": k + 1, "lines": [_r(y) for y in ys],
                       "x0": _r(cut.tx(st["x0"])), "x1": _r(cut.tx(st["x1"])), "line_width": _r(st["lw"])})
    gt["staves"] = staves
    sys_meas = [m["id"] for m in sy["measures"]]
    in_sys = set(sys_meas)
    # objects
    objs = []
    head_box, head_page = {}, {}
    for o in page.objects:
        r = cut.box(o["box"])
        if r is None:
            continue
        b, frac, split = r
        rec = {"cls": o["cls"], "name": o["name"], "bbox": _rb(b),
               "c": [_r((b[0] + b[2]) / 2), _r((b[1] + b[3]) / 2)]}
        if o.get("owner") and not str(o["owner"]).startswith("_"):
            rec["owner"] = o["owner"]
        if o["sys"] != j:
            rec["foreign"] = True
        if frac < 0.98:
            rec["clipped"] = round(frac, 3)
        if split:
            rec["split"] = True
        if o.get("staff") is not None and o["sys"] == j:
            rec["staff"] = o["staff"]
        for k in ("keysig", "small", "change", "mrest", "ratio", "num", "fifteen", "digit"):
            if o.get(k) is not None:
                rec[k] = o[k]
        if o["name"].startswith("notehead_") and o["sys"] == j:
            head_box[o["owner"]] = rec
            head_page[o["owner"]] = o["box"]
        if o["name"] in ("acc_sharp", "acc_flat", "acc_natural", "acc_double_sharp", "acc_double_flat") \
                and o.get("owner") in notes_by_id:
            n = notes_by_id[o["owner"]]
            rec["cautionary"] = bool(n.get("accid_caut"))
        objs.append(rec)
    # text objects
    for t in page.texts:
        if t.get("box") is None:
            continue
        r = cut.box(t["box"])
        if r is None:
            continue
        b, frac, _ = r
        rec = {"cls": T.CLASSES[t["name"]], "name": t["name"], "bbox": _rb(b),
               "c": [_r((b[0] + b[2]) / 2), _r((b[1] + b[3]) / 2)], "text": t["text"]}
        if t["sys"] != j:
            rec["foreign"] = True
        if frac < 0.98:
            rec["clipped"] = round(frac, 3)
        objs.append(rec)
    # semantic overrides for ottava classes
    oct_by_id = {o["id"]: o for o in sem["octaves"]}
    for rec in objs:
        if rec["name"] == "ottava_8va" and rec.get("owner") in oct_by_id:
            o = oct_by_id[rec["owner"]]
            nm = {(8, "above"): "ottava_8va", (8, "below"): "ottava_8vb", (15, "above"): "ottava_15ma",
                  (15, "below"): "ottava_15mb"}.get((o["dis"], o["dis_place"]), "ottava_8va")
            rec["name"], rec["cls"] = nm, T.CLASSES[nm]
        rec.pop("fifteen", None)
    gt["objects"] = objs
    # lines
    L = {"stems": [], "beams": [], "barlines": [], "ledgers": [], "ties": [], "slurs": [], "tuplet_brackets": [],
         "ottava_lines": [], "ending_brackets": []}
    for ln in page.lines:
        k = ln["kind"]
        fo = ln["sys"] != j
        if k == "stem":
            a, b = cut.ty_clip(ln["y0"]), cut.ty_clip(ln["y1"])
            x = cut.tx(ln["x"])
            if not (0 <= x <= W) or b - a <= 0.5:
                continue
            rec = {"x": _r(x), "y0": _r(a), "y1": _r(b), "w": _r(ln["w"]), "owner": ln["owner"]}
            if ln.get("grace"):
                rec["grace"] = True
            if fo:
                rec["foreign"] = True
            L["stems"].append(rec)
        elif k == "beam":
            pts = [(cut.tx(x), cut.ty_clip(y)) for x, y in ln["poly"]]
            if max(p[0] for p in pts) < 0 or min(p[0] for p in pts) > W:
                continue
            if all(cut.band_of(y) is None for _, y in ln["poly"]):
                continue
            rec = {"poly": [[_r(x), _r(y)] for x, y in pts], "beam": ln["owner"], "level": ln.get("level", 0),
                   "covers": ln.get("covers", [])}
            if ln.get("grace"):
                rec["grace"] = True
            if fo:
                rec["foreign"] = True
            L["beams"].append(rec)
        elif k == "barline":
            a, b = cut.ty_clip(ln["y0"]), cut.ty_clip(ln["y1"])
            x = cut.tx(ln["x"])
            if not (0 <= x <= W) or b - a <= 0.5:
                continue
            rec = {"x": _r(x), "y0": _r(a), "y1": _r(b), "w": _r(ln["w"]),
                   "kind": "thick" if ln.get("thick") else "thin", "measure": ln.get("measure")}
            if fo:
                rec["foreign"] = True
            L["barlines"].append(rec)
        elif k == "ledger":
            y = cut.ty(ln["y"])
            if y is None or not (0 <= y <= H):
                continue
            rec = {"x0": _r(cut.tx(ln["x0"])), "x1": _r(cut.tx(ln["x1"])), "y": _r(y), "w": _r(ln["w"]),
                   "staff": ln.get("staff")}
            if fo:
                rec["foreign"] = True
            L["ledgers"].append(rec)
        elif k in ("tie", "slur"):
            r = cut.box(ln["box"])
            if r is None:
                continue
            rec = {"id": ln["owner"], "start": ln.get("start"), "end": ln.get("end"),
                   "p0": [_r(v) for v in cut.pt(ln["p0"])] if cut.pt(ln["p0"]) else None,
                   "p1": [_r(v) for v in cut.pt(ln["p1"])] if cut.pt(ln["p1"]) else None,
                   "bbox": _rb(r[0])}
            if fo:
                rec["foreign"] = True
            L[k + "s"].append(rec)
        elif k in ("tuplet_bracket", "ottava_line", "ending_bracket"):
            pts = [cut.pt(p) for p in ln["pts"]]
            pts = [p for p in pts if p is not None]
            if len(pts) < 2:
                continue
            rec = {"pts": [[_r(x), _r(y)] for x, y in pts], "owner": ln["owner"], "w": _r(ln.get("w"))}
            if fo:
                rec["foreign"] = True
            L[k + "s"].append(rec)
    gt.update(L)
    # measures
    sem_meas = []
    for m in sy["measures"]:
        sm = meas_by_id.get(m["id"])
        if sm is None:
            continue
        rec = {k: sm[k] for k in ("index", "id", "n", "bars", "meter", "key", "len_expected", "len", "pickup",
                                  "rep_start", "rep_end", "ending", "left", "right")}
        rec["x0"], rec["x1"] = _r(cut.tx(m["x0"])), _r(cut.tx(m["x1"]))
        sem_meas.append(rec)
    gt["measures"] = sem_meas
    mids = {m["index"] for m in sem_meas}
    # notes / rests with geometry
    stems_by_owner = {}
    for s in L["stems"]:
        if not s.get("foreign"):
            stems_by_owner[s["owner"]] = s
    notes = []
    for n in sem["notes"]:
        if n["measure"] not in mids:
            continue
        rec = dict(n)
        rec["staff"] = n["staff"] - 1
        rec["stem_staff"] = n["stem_staff"] - 1
        rec["layer_staff"] = n["layer_staff"] - 1
        h = head_box.get(n["id"])
        rec["head"] = h["bbox"] if h else None
        rec["head_cls"] = h["cls"] if h else None
        rec["visible"] = bool(h) and not h.get("clipped")
        st = stems_by_owner.get(n["chord"] or n["id"])
        if st and h:
            hc = (h["bbox"][1] + h["bbox"][3]) / 2
            rec["stem_dir"] = "up" if (st["y0"] + st["y1"]) / 2 < hc else "down"
        else:
            rec["stem_dir"] = None
        if h:
            # the cut moves a head that lies past the midpoint between two
            # staves with the neighbouring staff's band
            hp = head_page[n["id"]]
            kb = cut.band_of((hp[1] + hp[3]) / 2)
            lines = staves[rec["staff"]]["lines"]
            if None not in lines:
                # centre of the whole head (also when the image edge clips it)
                kk = kb
                if kk is None:     # beyond the outer band edge: the nearest band
                    kk = 0 if (hp[1] + hp[3]) / 2 < cut.own[0][0] else len(cut.b) - 1
                hc = (hp[1] + hp[3]) / 2 + cut.offset(kk)
                rec["pos"] = int(round((lines[4] - hc) / (S_PX / 2)))
            if kb is not None and rec["staff"] < len(cut.b):
                rec["band_shift"] = int(cut.offset(kb) - cut.offset(rec["staff"]))
        rec.pop("midi_calc", None)
        rec["ottava"] = sem["ottava_shift"].get(n["id"], 0)
        notes.append(rec)
    gt["notes"] = notes
    # clefs in force: the one at the system start per staff + changes inside it
    first = min(mids) if mids else 0
    cs = []
    for sn in range(1, layout.n + 1):
        before = [c for c in sem["clefs"] if c["staff"] == sn and c["measure"] <= first and
                  (c["measure"] < first or F(c["onset"]) == 0)]
        if before:
            c = dict(before[-1])
            c["measure"], c["onset"] = first, "0"
            cs.append(c)
    cs += [dict(c) for c in sem["clefs"] if c["measure"] in mids and not (c["measure"] == first and F(c["onset"]) == 0)]
    for c in cs:
        c["staff"] -= 1
    gt["clefs_sem"] = cs
    for rec in notes:
        rec["pos_written"] = written_pos(rec, cs)
    rest_box = {}
    for o in objs:
        if (o["name"].startswith("rest_")) and o.get("owner") and not o.get("foreign"):
            rest_box[o["owner"]] = o
    rests = []
    for r_ in sem["rests"]:
        if r_["measure"] not in mids:
            continue
        rec = dict(r_)
        rec["staff"] = r_["staff"] - 1
        o = rest_box.get(r_["id"])
        rec["bbox"] = o["bbox"] if o else None
        rests.append(rec)
    gt["rests"] = rests
    # clefs / keys / meters / ottavas (with x ranges)
    gt["clefs"] = [{"staff": o["staff"], "bbox": o["bbox"], "name": o["name"], "change": bool(o.get("change"))}
                   for o in objs if o["cls"] in T.CLEFS and not o.get("foreign")]
    ks, tsg = {}, {}
    for o in objs:
        if o.get("foreign"):
            continue
        if o.get("keysig"):
            key = (o.get("owner"), o.get("staff"))
            ks.setdefault(key, []).append(o)
        if o["cls"] in T.TIME_SIG:
            key = (o.get("owner"), o.get("staff"))
            tsg.setdefault(key, []).append(o)
    gt["keysigs"] = []
    for (own, stf), os_ in ks.items():
        xs0, xs1 = min(o["bbox"][0] for o in os_), max(o["bbox"][2] for o in os_)
        gt["keysigs"].append({"staff": stf, "x0": _r(xs0), "x1": _r(xs1), "n": len(os_),
                              "type": os_[0]["name"]})
    gt["timesigs"] = []
    for (own, stf), os_ in tsg.items():
        xs0, xs1 = min(o["bbox"][0] for o in os_), max(o["bbox"][2] for o in os_)
        gt["timesigs"].append({"staff": stf, "x0": _r(xs0), "x1": _r(xs1),
                               "glyphs": [o["name"] for o in sorted(os_, key=lambda o: o["bbox"][1])]})
    # attach meaning from the measure the glyphs sit in
    def meas_at(x):
        for m in sem_meas:
            if m["x0"] is not None and m["x0"] - 1 <= x <= m["x1"] + 1:
                return m
        return None
    for k_ in gt["keysigs"]:
        m = meas_at(k_["x0"])
        k_["fifths"] = m["key"] if m else None
        k_["measure"] = m["index"] if m else None
    for t_ in gt["timesigs"]:
        m = meas_at(t_["x0"])
        t_["meter"] = m["meter"] if m else None
        t_["measure"] = m["index"] if m else None
    for c in gt["clefs"]:
        m = meas_at(c["bbox"][0])
        c["measure"] = m["index"] if m else None
    ott = []
    for o in sem["octaves"]:
        parts = [ln for ln in L["ottava_lines"] if ln["owner"] == o["id"] and not ln.get("foreign")]
        marks = [ob for ob in objs if ob.get("owner") == o["id"] and not ob.get("foreign")]
        if not parts and not marks:
            continue
        xs = [p[0] for ln in parts for p in ln["pts"]] + [v for ob in marks for v in (ob["bbox"][0], ob["bbox"][2])]
        ott.append({"id": o["id"], "staff": o["staff"] - 1, "dis": o["dis"], "place": o["dis_place"],
                    "x0": _r(min(xs)), "x1": _r(max(xs)), "startid": o["startid"], "endid": o["endid"]})
    gt["ottavas"] = ott
    gt["endings"] = [{"x0": _r(min(p[0] for p in e["pts"])), "x1": _r(max(p[0] for p in e["pts"])),
                      "owner": e["owner"]} for e in L["ending_brackets"] if not e.get("foreign")]
    return gt


CLEF_BOTTOM = {("G", 2): 4 * 7 + 2, ("F", 4): 2 * 7 + 4, ("C", 3): 3 * 7 + 3, ("C", 4): 3 * 7 + 1,
               ("C", 1): 4 * 7 + 0, ("F", 3): 2 * 7 + 6, ("G", 1): 4 * 7 + 4, ("C", 2): 3 * 7 + 5,
               ("C", 5): 2 * 7 + 6, ("F", 5): 2 * 7 + 2}


def clef_at(clefs, staff, measure, onset):
    best = None
    for c in clefs:
        if c["staff"] != staff:
            continue
        key = (c["measure"], F(c["onset"]))
        if key <= (measure, onset) and (best is None or key >= best[0]):
            best = (key, c)
    return best[1] if best else None


def written_pos(n, clefs):
    """Staff position (half spaces above the bottom line) of a note from its
    clef and written pitch."""
    if n.get("oct") is None or not n.get("pname"):
        return None
    c = clef_at(clefs, n["staff"], n["measure"], F(n["onset"]))
    if c is None:
        return None
    bottom = CLEF_BOTTOM.get((c["shape"], c["line"]))
    if bottom is None:
        return None
    d = n["oct"] * 7 + "cdefgab".index(n["pname"])
    if c.get("dis"):
        k = 7 if int(c["dis"]) == 8 else 14
        d += k if c.get("dis_place") == "below" else -k
    return d - bottom


# ---------------------------------------------------------------- debug overlay
COLORS = {"notehead": (0, 0, 255), "rest": (0, 160, 0), "acc": (255, 0, 255), "clef": (255, 128, 0),
          "ts": (255, 128, 0), "flag": (0, 200, 255), "dot": (0, 128, 255), "text": (128, 0, 128),
          "other": (128, 128, 0)}


def overlay(img, gt, scale=1):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    vis = (vis.astype(np.float32) * 0.6 + 102).astype(np.uint8)
    for st in gt["staves"]:
        for y in st["lines"]:
            if y is not None:
                cv2.line(vis, (int(st["x0"]), int(round(y - 0.5))), (int(st["x1"]), int(round(y - 0.5))),
                         (255, 200, 0), 1)
    for s in gt["stems"]:
        cv2.line(vis, (int(s["x"]), int(s["y0"])), (int(s["x"]), int(s["y1"])), (0, 160, 255), 1)
    for b in gt["beams"]:
        pts = np.array([[int(round(x)), int(round(y))] for x, y in b["poly"]], np.int32)
        cv2.polylines(vis, [pts], True, (0, 255, 0) if b["level"] == 0 else (0, 128, 0), 1)
    for b in gt["barlines"]:
        cv2.line(vis, (int(b["x"]), int(b["y0"])), (int(b["x"]), int(b["y1"])),
                 (0, 0, 200) if b["kind"] == "thick" else (200, 0, 200), 1)
    for l in gt["ledgers"]:
        cv2.line(vis, (int(l["x0"]), int(round(l["y"] - 0.5))), (int(l["x1"]), int(round(l["y"] - 0.5))),
                 (255, 0, 0), 1)
    for k in ("ties", "slurs"):
        for t in gt[k]:
            for p in (t["p0"], t["p1"]):
                if p:
                    cv2.circle(vis, (int(p[0]), int(p[1])), 3, (0, 0, 255) if k == "ties" else (255, 0, 0), 1)
    for o in gt["objects"]:
        n = o["name"]
        col = COLORS["other"]
        for k, c in COLORS.items():
            if n.startswith(k):
                col = c
        if o["cls"] in T.TEXTUAL:
            col = COLORS["text"]
        if o.get("foreign"):
            col = (160, 160, 160)
        x0, y0, x1, y1 = o["bbox"]
        cv2.rectangle(vis, (int(math.floor(x0)), int(math.floor(y0))), (int(math.ceil(x1)) - 1, int(math.ceil(y1)) - 1),
                      col, 1)
    if scale != 1:
        vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return vis
