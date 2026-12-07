"""Consistency checks of a rendered sample (image / mask / ground truth).

check(img, mask, gt) -> (stats dict, list of problem strings)

 * geometry vs pixels: staff lines and stems sit where the mask has them
   (sub-pixel centroid error), notehead boxes contain their mask pixels
 * every note of the system has a notehead box inside the image
 * every voice of every bar sums to the bar length
 * pitch chain: clef + written pitch gives the notehead's staff position
   in the image; ottava spans shift the sounding pitch by the right octaves
"""
from collections import defaultdict
from fractions import Fraction as F

import numpy as np

import taxonomy as T

STEPS = "cdefgab"
SEMI = [0, 2, 4, 5, 7, 9, 11]
ALTER = {"s": 1, "f": -1, "n": 0, "x": 2, "ss": 2, "ff": -2}
CLEF_BOTTOM = {("G", 2): 4 * 7 + 2, ("F", 4): 2 * 7 + 4, ("C", 3): 3 * 7 + 3, ("C", 4): 3 * 7 + 1,
               ("C", 1): 4 * 7 + 0, ("F", 3): 2 * 7 + 6, ("G", 1): 4 * 7 + 4}


def _bit(name):
    return np.uint16(1 << T.MASK_BITS[name])


def clef_at(gt_clefs_sem, staff, measure, onset):
    """Semantic clef (shape, line, dis, place) in force."""
    best = None
    for c in gt_clefs_sem:
        if c["staff"] != staff:
            continue
        key = (c["measure"], F(c["onset"]))
        if key <= (measure, onset) and (best is None or key >= best[0]):
            best = (key, c)
    return best[1] if best else None


def check(img, mask, gt):
    probs, st = [], defaultdict(list)
    H, W = img.shape
    sl = (mask & _bit("staff_line")) != 0
    # staff lines: centroid of the mask rows at sample columns between symbols
    ink = (mask & ~_bit("staff_line")) != 0
    for s in gt["staves"]:
        for y in s["lines"]:
            if y is None or not (2 <= y < H - 2):
                continue
            yi = int(y)
            errs = []
            for x in np.linspace(s["x0"] + 5, s["x1"] - 5, 40).astype(int):
                if not (0 <= x < W):
                    continue
                r0, r1 = max(0, yi - 3), min(H, yi + 4)
                if ink[r0:r1, max(0, x - 1):x + 2].any():
                    continue
                col = sl[r0:r1, x]
                if not col.any():
                    continue
                g = 1.0 - img[r0:r1, x].astype(np.float32) / 255.0
                g = g * col
                if g.sum() <= 0:
                    continue
                cy = (np.arange(r0, r1) + 0.5) @ g / g.sum()
                errs.append(cy - y)
            if errs:
                st["staff_line_err"].append(float(np.median(errs)))
    # every staff starts with a drawn clef
    for s in range(gt["layout"]["n_staves"]):
        if not any(c["staff"] == s and not c.get("change") for c in gt["clefs"]):
            probs.append(f"staff {s} has no clef at the system start")
    # stems: centroid of the stem mask across the stem at its middle
    sm = (mask & _bit("stem")) != 0
    for s in gt["stems"]:
        if s.get("foreign"):
            continue
        y = int((s["y0"] + s["y1"]) / 2)
        if not (0 <= y < H) or s["y1"] - s["y0"] < 10:
            continue
        x = s["x"]
        c0, c1 = max(0, int(x) - 3), min(W, int(x) + 4)
        g = (1.0 - img[y, c0:c1].astype(np.float32) / 255.0) * sm[y, c0:c1]
        if g.sum() > 0:
            st["stem_err"].append(float((np.arange(c0, c1) + 0.5) @ g / g.sum() - x))
    # noteheads: their mask pixels inside the box
    nh = (mask & _bit("notehead_any")) != 0
    for o in gt["objects"]:
        if o["cls"] not in T.NOTEHEADS or o.get("foreign") or o.get("clipped"):
            continue
        x0, y0, x1, y1 = o["bbox"]
        a, b = int(np.floor(x0)), int(np.ceil(x1))
        c, d = int(np.floor(y0)), int(np.ceil(y1))
        inside = nh[c:d, a:b].sum()
        big = nh[max(0, c - 4):d + 4, max(0, a - 4):b + 4].sum()
        area = max(1, (b - a) * (d - c))
        st["head_fill"].append(inside / area)
        if big > 0:
            st["head_in"].append(inside / big)
    # notes visible
    for n in gt["notes"]:
        if not n.get("head"):     # cut away by the band (the app does the same)
            st["cut_notes"].append(1)
            continue
        x0, y0, x1, y1 = n["head"]
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            probs.append(f"note {n['id']} head outside image")
        if not n.get("visible"):
            st["clipped_notes"].append(1)
    # voices sum to the bar
    sums = defaultdict(F)
    for n in gt["notes"]:
        if n["grace"]:
            continue
    seen = set()
    for n in gt["notes"]:
        if n["grace"]:
            continue
        key = (n["measure"], n["layer_staff"], n["layer"], n["onset"])
        if key in seen:      # chord tones: one event
            continue
        seen.add(key)
        sums[(n["measure"], n["layer_staff"], n["layer"])] += F(n["dur"])
    for r in gt["rests"]:
        sums[(r["measure"], r["staff"], r["layer"])] += F(r["dur"])
    mlen = {m["index"]: m for m in gt["measures"]}
    for (mi, s, l), tot in sums.items():
        m = mlen.get(mi)
        if m is None:
            continue
        want = F(m["len_expected"]) if not m["pickup"] else F(m["len"])
        if tot != want:
            probs.append(f"m{mi} staff{s} layer{l}: voice sums to {tot}, bar is {want}")
    # pitch chain: clef + written pitch -> staff position seen in the image
    # (moved by the cut's band shift when the head lies past the midpoint)
    for n in gt["notes"]:
        if n.get("pos") is None or n.get("pos_written") is None:
            continue
        exp = n["pos_written"] - n.get("band_shift", 0) / 10.0
        ok = abs(n["pos"] - exp) <= 0.5
        st["pos_ok"].append(int(ok))
        if n.get("band_shift"):
            st["band_shifted"].append(1)
        if not ok:
            probs.append(f"note {n['id']} pos {n['pos']} expected {exp} (written {n['pos_written']})")
        # ottava: sounding = written + 12 * shift
        ag = n.get("accid_ges")
        if n.get("midi") is not None and ag is not None and n.get("oct") is not None:
            written = 12 * (n["oct"] + 1) + SEMI[STEPS.index(n["pname"])] + ALTER.get(ag, 0)
            k = n.get("ottava", 0)
            ok = n["midi"] - written == 12 * k
            st["ottava_ok"].append(int(ok))
            if not ok:
                probs.append(f"note {n['id']} midi {n['midi']} written {written} ottava {k}")
    out = {}
    for k, v in st.items():
        v = np.array(v, np.float64)
        if k.endswith("_err"):
            out[k] = {"n": len(v), "mean": round(float(v.mean()), 3), "max": round(float(np.abs(v).max()), 3)}
        else:
            out[k] = {"n": len(v), "mean": round(float(v.mean()), 3), "min": round(float(v.min()), 3)}
    return out, probs
