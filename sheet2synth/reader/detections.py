"""The common detection structure the assembly reads, and its sources:

* from_net(infer_output, image)        the ReaderNet (net.infer)
* from_truth(json, mask, image)        a training sample's ground truth (perfect detections)
* degrade(dets, rng, level)            a noise model on top of any of them (robustness tests)

Glyph classes are the names of train/taxonomy.py (copied here: the runtime
must not import train/). Masks are float32 probability maps in [0, 1] at
image resolution, one per mask name.
"""
from __future__ import annotations

import json
import math
import random

import numpy as np
import cv2

# taxonomy (train/taxonomy.py) -- ids are stable; names are what we use
NAMES = [
    "notehead_black", "notehead_half", "notehead_whole", "notehead_breve", "notehead_x",
    "notehead_small_black", "notehead_small_half", "notehead_small_whole",
    "rest_whole", "rest_half", "rest_quarter", "rest_8th", "rest_16th", "rest_32nd",
    "rest_64th", "rest_multi",
    "acc_sharp", "acc_flat", "acc_natural", "acc_double_sharp", "acc_double_flat",
    "clef_G", "clef_F", "clef_C", "clef_G8vb", "clef_G8va", "clef_F8vb", "clef_perc",
    "ts_0", "ts_1", "ts_2", "ts_3", "ts_4", "ts_5", "ts_6", "ts_7", "ts_8", "ts_9",
    "ts_common", "ts_cut",
    "dot_augmentation", "dot_staccato",
    "flag_8th_up", "flag_8th_down", "flag_16th_up", "flag_16th_down",
    "flag_32nd_up", "flag_32nd_down", "flag_64th_up", "flag_64th_down",
    "grace_slash",
    "tuplet_2", "tuplet_3", "tuplet_4", "tuplet_5", "tuplet_6", "tuplet_7", "tuplet_9",
    "tuplet_other",
    "ottava_8va", "ottava_8vb", "ottava_15ma", "ottava_15mb",
    "fermata", "arpeggio", "trill", "ornament_other",
    "accent", "tenuto", "marcato", "artic_other",
    "repeat_dots", "segno", "coda", "ending_number",
    "tremolo",
    "measure_number",
    "dynamic", "pedal_mark", "fingering", "brace", "breath_caesura",
    "chord_symbol", "lyric", "tempo_text", "text_other",
    "hairpin",
    "parenthesis", "bracket",
]
MASK_NAMES = ["staff_line", "ledger_line", "stem", "beam", "barline_thin", "barline_thick", "tie", "slur",
              "tuplet_bracket", "ending_bracket", "ottava_line", "text", "notehead_any", "other_symbol",
              "grace", "cursor_or_noise"]
MASK_BITS = {n: i for i, n in enumerate(MASK_NAMES)}
LINE_MASKS = {"staff_line", "ledger_line", "stem", "beam", "barline_thin", "barline_thick", "tie", "slur",
              "tuplet_bracket", "ending_bracket", "ottava_line"}


class Glyph:
    __slots__ = ("cls", "cx", "cy", "w", "h", "score", "gid", "flags")

    def __init__(self, cls, cx, cy, w, h, score=1.0, gid=None, flags=None):
        self.cls, self.cx, self.cy, self.w, self.h = cls, float(cx), float(cy), float(w), float(h)
        self.score = float(score)
        self.gid = gid
        self.flags = flags or {}

    @property
    def x0(self):
        return self.cx - self.w / 2

    @property
    def x1(self):
        return self.cx + self.w / 2

    @property
    def y0(self):
        return self.cy - self.h / 2

    @property
    def y1(self):
        return self.cy + self.h / 2

    def __repr__(self):
        return f"<{self.cls} {self.cx:.1f},{self.cy:.1f} {self.w:.1f}x{self.h:.1f} {self.score:.2f}>"


class Detections:
    """glyphs: [Glyph]; masks: {name: float32 HxW in [0,1]}; image: uint8
    gray; truth: the sample's json when built from ground truth."""

    def __init__(self, image, glyphs, masks, source="net", truth=None, interline=None):
        self.image = image
        self.glyphs = glyphs
        self.masks = masks
        self.source = source
        self.truth = truth
        self.interline = interline
        self._bin = {}

    def mask(self, name):
        m = self.masks.get(name)
        if m is None:
            return None
        return m

    def binary(self, name, thr=0.5, weak=0.2):
        """mask >= thr; for the thin line masks also the weak pixels
        (>= weak) that lie on ink: a 2 px line the detector saw faintly
        (blur, a thin font, a faded scan) peaks below 0.5 and would vanish."""
        k = (name, thr)
        if k not in self._bin:
            m = self.masks.get(name)
            if m is None:
                self._bin[k] = None
            else:
                b = m >= thr
                if weak and name in LINE_MASKS and self.image is not None and m.shape == self.image.shape[:2]:
                    w = (m >= weak) & ~b
                    if w.any():
                        b |= w & self.ink()
                self._bin[k] = b
        return self._bin[k]

    def ink(self):
        if getattr(self, "_ink", None) is None:
            g = self.image if self.image.ndim == 2 else cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
            self._ink = cv2.dilate((g < 160).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return self._ink

    def of(self, *prefixes):
        return [g for g in self.glyphs if g.cls.startswith(prefixes)]


# --------------------------------------------------------------------------- network
def from_net(out, image):
    """net.infer(...) output -> Detections. Masks arrive as uint8 0-255 (or
    float 0-1)."""
    glyphs = []
    for cid, name, cx, cy, w, h, score in out["objects"]:
        glyphs.append(Glyph(name, cx, cy, w, h, score))
    masks = {}
    for name, m in (out.get("masks") or {}).items():
        a = np.asarray(m)
        masks[name] = a.astype(np.float32) / 255.0 if a.dtype == np.uint8 else a.astype(np.float32)
    return Detections(image, glyphs, masks, "net")


# --------------------------------------------------------------------------- truth
def read_gray(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)


def read_mask_png(path):
    """uint16 bit mask -> {name: float32 0/1}."""
    m = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if m is None:
        return {}
    m = m.astype(np.uint32)
    return {n: ((m >> b) & 1).astype(np.float32) for n, b in MASK_BITS.items()}


_GEOM = ("cls", "name", "bbox", "c", "center", "centre")


def from_truth(sample_json, image, masks):
    """Perfect detections from a training sample (train/README.md schema):
    every object of the truth with score 1, and the truth masks. Objects:
    {"cls": id, "name", "bbox": [x0, y0, x1, y1], "c": [cx, cy], flags...}
    in continuous pixel coordinates. Objects of a neighbouring system that
    intrude into the band ("foreign") are kept: the network sees them too."""
    js = sample_json
    glyphs = []
    for o in js.get("objects", []):
        name = o.get("name") or NAMES[int(o["cls"])]
        if "bbox" in o:
            x0, y0, x1, y1 = (float(v) for v in o["bbox"][:4])
            w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        else:
            cx, cy, w, h = o["cx"], o["cy"], o["w"], o["h"]
        ce = o.get("c") or o.get("center") or o.get("centre")
        if ce is not None:
            cx, cy = float(ce[0]), float(ce[1])
        flags = {k: o[k] for k in o if k not in _GEOM}
        glyphs.append(Glyph(name, cx, cy, w, h, 1.0, o.get("owner") or o.get("id"), flags))
    il = js.get("interline") or (js.get("layout") or {}).get("S")
    return Detections(image, glyphs, masks, "truth", truth=js, interline=il)


def load_sample(stem):
    """stem: path without extension of NNNNNN.png/.mask.png/.json."""
    with open(stem + ".json", encoding="utf-8") as f:
        js = json.load(f)
    img = read_gray(stem + ".png")
    masks = read_mask_png(stem + ".mask.png")
    return from_truth(js, img, masks)


# --------------------------------------------------------------------------- noise model
CONFUSE = {
    "notehead_black": ["notehead_half"], "notehead_half": ["notehead_black", "notehead_whole"],
    "notehead_whole": ["notehead_half"],
    "rest_8th": ["rest_16th", "rest_quarter"], "rest_16th": ["rest_8th", "rest_32nd"],
    "rest_quarter": ["rest_8th"], "rest_whole": ["rest_half"], "rest_half": ["rest_whole"],
    "acc_sharp": ["acc_natural"], "acc_natural": ["acc_sharp", "acc_flat"], "acc_flat": ["acc_natural"],
    "dot_augmentation": ["dot_staccato"], "dot_staccato": ["dot_augmentation"],
    "flag_8th_up": ["flag_16th_up"], "flag_16th_up": ["flag_8th_up", "flag_32nd_up"],
    "flag_8th_down": ["flag_16th_down"], "flag_16th_down": ["flag_8th_down", "flag_32nd_down"],
    "tuplet_3": ["tuplet_5", "fingering"], "tuplet_6": ["tuplet_5"],
}


def degrade(d, rng=None, level=1.0, kinds=None):
    """A noisy copy of Detections: glyphs dropped / jittered / duplicated /
    confused, false positives, masks with holes, blobs, erosion or dilation.
    level scales every rate; kinds limits it to some of
    {"drop", "jitter", "confuse", "dup", "fp", "mask"}. Returns (dets, log)."""
    rng = rng or random.Random(0)
    kinds = set(kinds or ("drop", "jitter", "confuse", "dup", "fp", "mask"))
    il = d.interline or 20.0
    out, log = [], []
    for g in d.glyphs:
        g2 = Glyph(g.cls, g.cx, g.cy, g.w, g.h, g.score, g.gid, dict(g.flags))
        if "drop" in kinds and rng.random() < 0.02 * level:
            log.append(("drop", g.cls, round(g.cx), round(g.cy)))
            continue
        if "confuse" in kinds and g.cls in CONFUSE and rng.random() < 0.02 * level:
            new = rng.choice(CONFUSE[g.cls])
            log.append(("confuse", g.cls, new, round(g.cx), round(g.cy)))
            g2.cls = new
            g2.score = 0.5 + 0.3 * rng.random()
        if "jitter" in kinds:
            g2.cx += rng.gauss(0, 0.06 * il * level)
            g2.cy += rng.gauss(0, 0.06 * il * level)
            g2.w *= 1 + rng.gauss(0, 0.05 * level)
            g2.h *= 1 + rng.gauss(0, 0.05 * level)
        g2.score = min(1.0, max(0.3, g2.score - abs(rng.gauss(0, 0.1 * level))))
        out.append(g2)
        if "dup" in kinds and rng.random() < 0.005 * level:
            out.append(Glyph(g2.cls, g2.cx + rng.gauss(0, 0.2 * il), g2.cy + rng.gauss(0, 0.2 * il),
                             g2.w, g2.h, 0.4, None, {}))
            log.append(("dup", g.cls, round(g.cx), round(g.cy)))
    if "fp" in kinds:
        H, W = d.image.shape[:2]
        n_fp = int(rng.random() < 0.5 * level) + int(rng.random() < 0.2 * level)
        for _ in range(n_fp):
            cls = rng.choice(["dot_augmentation", "dot_staccato", "rest_8th", "acc_natural", "notehead_black",
                              "rest_quarter", "fingering", "tuplet_3"])
            x, y = rng.uniform(0.1 * W, 0.95 * W), rng.uniform(0.25 * H, 0.75 * H)
            out.append(Glyph(cls, x, y, 0.8 * il, 0.8 * il, 0.4 + 0.2 * rng.random(), None, {}))
            log.append(("fp", cls, round(x), round(y)))
    masks = {}
    for name, m in d.masks.items():
        m2 = m.copy()
        if "mask" in kinds and name in ("stem", "beam", "barline_thin", "barline_thick", "tie", "ledger_line",
                                        "staff_line"):
            r = rng.random()
            if r < 0.3 * level:
                k = np.ones((2, 2), np.uint8)
                m2 = cv2.erode((m2 > 0.5).astype(np.uint8), k).astype(np.float32)
                log.append(("erode", name))
            elif r < 0.5 * level:
                k = np.ones((2, 2), np.uint8)
                m2 = cv2.dilate((m2 > 0.5).astype(np.uint8), k).astype(np.float32)
                log.append(("dilate", name))
            # holes
            H, W = m2.shape
            for _ in range(int(3 * level)):
                if rng.random() < 0.5:
                    x, y = rng.randrange(W), rng.randrange(H)
                    r0 = int(rng.uniform(1, 0.3 * il))
                    cv2.circle(m2, (x, y), r0, 0.0, -1)
            # soften to probabilities
            m2 = np.clip(cv2.GaussianBlur(m2, (3, 3), 0.7) * (0.8 + 0.2 * rng.random()), 0, 1)
        masks[name] = m2
    nd = Detections(d.image, out, masks, d.source + "+noise", truth=d.truth, interline=d.interline)
    return nd, log
