"""Evaluate a ReaderNet checkpoint on the held-out bench and on real chunks.

    python train\\eval_reader.py --ckpt sheet2synth\\reader\\models\\reader.pt
    python train\\eval_reader.py --ckpt ...\\runs\\r1\\best.pt --n-overlays 10 --real 12

Bench (C:\\Users\\augus\\s2s_data\\reader\\bench: pre-degraded systems with truth
json and mask): runs the SHIPPING path (sheet2synth.reader.net.load/infer on
CPU: folded BN, fp16-stored weights, channels-last, tiling) and reports
  * per-class detection precision / recall / F1 (centre within 0.3 interline,
    greedy matching by descending score), overall and by degradation kind;
  * per-mask-bit IoU / F1 at the original resolution (probability >= 0.5);
  * CPU time per system.
Writes <out>/bench_metrics.json, <out>/bench_report.txt and overlay PNGs
(<out>/bench_*.png: predictions vs truth; <out>/real_*.png: real chunks).

Overlay legend: masks tinted (staff/ledger blue, stems green, beams orange,
barlines purple, ties/slurs cyan, brackets/ottava lines olive, text grey,
cursor/noise pink). Detections: box + short label (green = matched truth,
orange = false positive). Missed truth objects: red circle + label.
"""
from __future__ import annotations

import argparse
import glob
import json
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

import reader_data as rd                              # noqa: E402
import taxonomy                                       # noqa: E402
from sheet2synth.reader import net as rnet            # noqa: E402

REPO = HERE.parent
DEFAULT_CKPT = REPO / "sheet2synth" / "reader" / "models" / "reader.pt"
BENCH = Path(r"C:\Users\augus\s2s_data\reader\bench")
REAL_GLOB = str(REPO / "_dev" / "qa2" / "runs" / "*" / "work" / "chunks" / "chunk_*.png")
TOL_IL = 0.3

SHORT = {
    "notehead_black": "q", "notehead_half": "h", "notehead_whole": "w", "notehead_breve": "br",
    "notehead_x": "x", "notehead_small_black": "sq", "notehead_small_half": "sh",
    "notehead_small_whole": "sw", "rest_whole": "R1", "rest_half": "R2", "rest_quarter": "R4",
    "rest_8th": "R8", "rest_16th": "R16", "rest_32nd": "R32", "rest_64th": "R64", "rest_multi": "Rm",
    "acc_sharp": "#", "acc_flat": "b", "acc_natural": "n", "acc_double_sharp": "x#",
    "acc_double_flat": "bb", "clef_G": "G", "clef_F": "F", "clef_C": "C", "clef_G8vb": "G8",
    "clef_G8va": "G8^", "clef_F8vb": "F8", "clef_perc": "perc", "ts_common": "c", "ts_cut": "C|",
    "dot_augmentation": ".", "dot_staccato": "st", "grace_slash": "/", "tuplet_other": "t?",
    "ottava_8va": "8va", "ottava_8vb": "8vb", "ottava_15ma": "15ma", "ottava_15mb": "15mb",
    "fermata": "ferm", "arpeggio": "arp", "trill": "tr", "ornament_other": "orn", "accent": ">",
    "tenuto": "-", "marcato": "^", "artic_other": "art", "repeat_dots": ":", "segno": "S",
    "coda": "O", "ending_number": "end", "tremolo": "trem", "measure_number": "m#",
    "dynamic": "dyn", "pedal_mark": "ped", "fingering": "fng", "brace": "{", "breath_caesura": "br,",
    "chord_symbol": "chd", "lyric": "lyr", "tempo_text": "tmp", "text_other": "txt", "hairpin": "<",
}


def short(name):
    if name in SHORT:
        return SHORT[name]
    if name.startswith("ts_"):
        return "T" + name[3:]
    if name.startswith("flag_"):
        n, d = name[5:].split("_")
        return "f" + n.rstrip("thndrs") + ("u" if d == "up" else "d")
    if name.startswith("tuplet_"):
        return "t" + name[7:]
    return name[:4]


MASK_COLORS = {   # BGR
    "staff_line": (230, 120, 0), "ledger_line": (255, 60, 60), "stem": (0, 170, 0),
    "beam": (0, 140, 255), "barline_thin": (200, 0, 160), "barline_thick": (140, 0, 120),
    "tie": (220, 200, 0), "slur": (180, 220, 0), "tuplet_bracket": (0, 130, 130),
    "ending_bracket": (0, 130, 130), "ottava_line": (0, 130, 130), "text": (150, 150, 150),
    "cursor_or_noise": (200, 120, 255),
}


def read_img(path, flags=cv2.IMREAD_GRAYSCALE):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flags)


def parse_truth(js):
    """json -> (n, 5) cls, cx, cy, w, h in image px (same schema as reader_data)."""
    return rd.parse_objects(js)


# ----------------------------------------------------------------------------
# metrics (shared logic with train_reader.DetStats, kept standalone here)

def greedy_tp(det_xy_sorted, gt_xy, tol):
    tp = np.zeros(len(det_xy_sorted), bool)
    match = np.full(len(det_xy_sorted), -1)
    if len(det_xy_sorted) == 0 or len(gt_xy) == 0:
        return tp, match
    used = np.zeros(len(gt_xy), bool)
    d2 = ((det_xy_sorted[:, None] - gt_xy[None]) ** 2).sum(-1)
    for i in range(len(det_xy_sorted)):
        row = np.where(used, np.inf, d2[i])
        j = int(np.argmin(row))
        if row[j] <= tol * tol:
            used[j] = True
            tp[i] = True
            match[i] = j
    return tp, match


def match_image(objects, truth, tol, K):
    """objects: list of (cls, name, cx, cy, w, h, score); truth (m, 5).
    Returns per-det tp flags, per-truth matched flags."""
    det = np.array([[o[0], o[2], o[3], o[6]] for o in objects], np.float64).reshape(-1, 4)
    det_tp = np.zeros(len(det), bool)
    gt_hit = np.zeros(len(truth), bool)
    for c in range(K):
        di = np.where(det[:, 0] == c)[0]
        gi = np.where(truth[:, 0] == c)[0] if len(truth) else np.zeros(0, int)
        if len(di) == 0 or len(gi) == 0:
            continue
        di = di[np.argsort(-det[di, 3])]
        tp, m = greedy_tp(det[di, 1:3], truth[gi, 1:3], tol)
        det_tp[di] = tp
        gt_hit[gi[m[m >= 0]]] = True
    return det_tp, gt_hit


class Acc:
    def __init__(self, K, M):
        self.tp = np.zeros(K, int)
        self.fp = np.zeros(K, int)
        self.fn = np.zeros(K, int)
        self.mi = np.zeros(M)
        self.mu = np.zeros(M)
        self.mtp = np.zeros(M)
        self.mfp = np.zeros(M)
        self.mfn = np.zeros(M)
        self.n = 0
        self.conf = {}        # (true cls, predicted cls) -> count, for misses explained by another class

    def add_det(self, objects, truth, det_tp, gt_hit, K, tol):
        for o, t in zip(objects, det_tp):
            (self.tp if t else self.fp)[o[0]] += 1
        for j in np.where(~gt_hit)[0]:
            c = int(truth[j, 0])
            self.fn[c] += 1
            # what (if anything) was predicted there instead?
            best = None
            for o in objects:
                d = (o[2] - truth[j, 1]) ** 2 + (o[3] - truth[j, 2]) ** 2
                if d <= tol * tol and o[0] != c and (best is None or d < best[0]):
                    best = (d, o[0])
            key = (c, best[1] if best else -1)
            self.conf[key] = self.conf.get(key, 0) + 1

    def add_mask(self, pred_on, tgt_on, i):
        self.mi[i] += np.count_nonzero(pred_on & tgt_on)
        self.mu[i] += np.count_nonzero(pred_on | tgt_on)
        self.mtp[i] += np.count_nonzero(pred_on & tgt_on)
        self.mfp[i] += np.count_nonzero(pred_on & ~tgt_on)
        self.mfn[i] += np.count_nonzero(~pred_on & tgt_on)

    def report(self, names, mnames):
        pc = {}
        for c, n in enumerate(names):
            tp, fp, fn = int(self.tp[c]), int(self.fp[c]), int(self.fn[c])
            p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
            pc[n] = {"n_gt": tp + fn, "tp": tp, "fp": fp, "fn": fn, "p": round(p, 4), "r": round(r, 4),
                     "f1": round(2 * p * r / max(1e-9, p + r), 4)}
        TP, FP, FN = self.tp.sum(), self.fp.sum(), self.fn.sum()
        P, R = TP / max(1, TP + FP), TP / max(1, TP + FN)
        pm = {}
        for i, n in enumerate(mnames):
            p = self.mtp[i] / max(1, self.mtp[i] + self.mfp[i])
            r = self.mtp[i] / max(1, self.mtp[i] + self.mfn[i])
            pm[n] = {"iou": round(float(self.mi[i] / max(1, self.mu[i])), 4),
                     "f1": round(float(2 * p * r / max(1e-9, p + r)), 4),
                     "p": round(float(p), 4), "r": round(float(r), 4),
                     "pos_px": int(self.mtp[i] + self.mfn[i])}
        conf = sorted(((v, names[k[0]], names[k[1]] if k[1] >= 0 else "(nothing)")
                       for k, v in self.conf.items()), reverse=True)[:40]
        return {"n_images": self.n,
                "det_micro": {"p": round(float(P), 4), "r": round(float(R), 4),
                              "f1": round(float(2 * P * R / max(1e-9, P + R)), 4)},
                "per_class": pc, "per_mask": pm,
                "top_misses": [{"count": v, "truth": a, "predicted": b} for v, a, b in conf]}


# ----------------------------------------------------------------------------
# overlays

def draw_overlay(img, res, truth=None, det_tp=None, gt_hit=None, names=None, seg_w=1100):
    g = rnet.to_gray(img)
    vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR).astype(np.float32)
    for name, col in MASK_COLORS.items():
        m = res["masks"].get(name)
        if m is None:
            continue
        on = m >= (128 if m.dtype == np.uint8 else 0.5)
        a = on.astype(np.float32)[..., None] * 0.55
        vis = vis * (1 - a) + np.array(col, np.float32) * a
    vis = np.clip(vis, 0, 255).astype(np.uint8)
    for k, o in enumerate(res["objects"]):
        c, n, cx, cy, w, h, s = o
        ok = det_tp is None or det_tp[k]
        col = (0, 150, 0) if (det_tp is not None and ok) else ((0, 120, 255) if det_tp is not None
                                                                else (200, 0, 200))
        x0, y0, x1, y1 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, 1)
        cv2.putText(vis, short(n), (x0, max(9, y0 - 2)), cv2.FONT_HERSHEY_PLAIN, 0.8, col, 1, cv2.LINE_AA)
    if truth is not None and gt_hit is not None:
        for j in np.where(~gt_hit)[0]:
            c, cx, cy = int(truth[j, 0]), truth[j, 1], truth[j, 2]
            cv2.circle(vis, (int(cx), int(cy)), 9, (0, 0, 230), 2)
            cv2.putText(vis, short(names[c]), (int(cx) + 8, int(cy) + 14), cv2.FONT_HERSHEY_PLAIN, 0.9,
                        (0, 0, 230), 1, cv2.LINE_AA)
    # split a long strip into stacked segments so it is readable when viewed
    H, W = vis.shape[:2]
    segs = [vis[:, x:x + seg_w] for x in range(0, W, seg_w)]
    if len(segs) > 1 and segs[-1].shape[1] < seg_w:
        segs[-1] = np.pad(segs[-1], ((0, 0), (0, seg_w - segs[-1].shape[1]), (0, 0)), constant_values=255)
    sep = np.full((6, seg_w if len(segs) > 1 else W, 3), 60, np.uint8)
    out = []
    for s in segs:
        out += [s, sep]
    return np.concatenate(out[:-1], 0)


def write_png(path, img):
    ok, enc = cv2.imencode(".png", img)
    enc.tofile(str(path))


# ----------------------------------------------------------------------------

def bench_items(bench, limit=None):
    items = [p for p in sorted(Path(bench).glob("*.json")) if Path(str(p)[:-5] + ".png").exists()]
    return items[:limit] if limit else items


def deg_kind(js):
    """Degradation kind recorded in a bench json (video / scan / clean), if any."""
    for k in ("degradation", "degrade", "kind"):
        v = js.get(k)
        if isinstance(v, dict):
            v = v.get("kind") or v.get("type")
        if v:
            return str(v)
    return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--bench", default=str(BENCH))
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-overlays", type=int, default=10)
    ap.add_argument("--real", type=int, default=12, help="number of real chunks to overlay")
    ap.add_argument("--real-glob", default=REAL_GLOB)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--thr", type=float, default=None, help="override all class thresholds")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ck = Path(args.ckpt)
    out = Path(args.out) if args.out else ck.parent / f"eval_{ck.stem}"
    out.mkdir(parents=True, exist_ok=True)
    model = rnet.load(str(ck), threads=args.threads)
    meta = model.meta
    names, mnames = meta["class_names"], meta["mask_names"]
    K, M = len(names), len(mnames)
    thr = [args.thr] * K if args.thr is not None else None
    print(f"checkpoint {ck} ({os.path.getsize(ck) / 1e6:.1f} MB), {K} classes, {M} masks, "
          f"train_info {json.dumps(meta.get('train_info', {}))[:300]}")

    rng = random.Random(args.seed)
    report = {"ckpt": str(ck), "train_info": meta.get("train_info", {})}
    items = bench_items(args.bench, args.limit) if Path(args.bench).exists() else []
    if items:
        acc = {"all": Acc(K, M)}
        times = []
        overlay_ids = set(rng.sample(range(len(items)), min(args.n_overlays, len(items))))
        for k, jp in enumerate(items):
            stem = str(jp)[:-5]
            js = json.loads(Path(jp).read_text(encoding="utf-8"))
            img = read_img(stem + ".png")
            il = rd.interline_of(js)
            truth = parse_truth(js)
            res = rnet.infer(model, img, interline=il, thresholds=thr)
            times.append(res["timing"]["total"])
            tol = TOL_IL * il
            det_tp, gt_hit = match_image(res["objects"], truth, tol, K)
            kind = deg_kind(js)
            for key in ("all", kind):
                a = acc.setdefault(key, Acc(K, M))
                a.n += 1
                a.add_det(res["objects"], truth, det_tp, gt_hit, K, tol)
            mp = stem + ".mask.png"
            if os.path.exists(mp):
                m16 = read_img(mp, cv2.IMREAD_UNCHANGED).astype(np.uint16)
                for i, n in enumerate(mnames):
                    bit = taxonomy.MASK_BITS.get(n, i)
                    tgt = (m16 >> bit) & 1 > 0
                    pred = res["masks"][n] >= 128
                    for key in ("all", kind):
                        acc[key].add_mask(pred, tgt, i)
            if k in overlay_ids:
                ov = draw_overlay(img, res, truth, det_tp, gt_hit, names)
                tag = "".join(ch if ch.isalnum() else "_" for ch in kind)
                write_png(out / f"bench_{Path(stem).name}_{tag}.png", ov)
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(items)} systems, {np.mean(times):.3f} s each", flush=True)
        report["bench"] = {key: a.report(names, mnames) for key, a in acc.items()}
        report["bench_time_s"] = {"mean": float(np.mean(times)), "median": float(np.median(times)),
                                  "p90": float(np.percentile(times, 90))}
    else:
        print(f"no bench at {args.bench}")

    # real chunks
    real = sorted(glob.glob(args.real_glob))
    if real and args.real:
        by_song = {}
        for p in real:
            by_song.setdefault(Path(p).parents[2].name, []).append(p)
        pick = []
        songs = sorted(by_song)
        while len(pick) < min(args.real, len(real)):
            for s in songs:
                if by_song[s] and len(pick) < args.real:
                    pick.append(by_song[s].pop(rng.randrange(len(by_song[s]))))
        rt = []
        report["real"] = []
        for i, p in enumerate(pick):
            img = read_img(p)
            res = rnet.infer(model, img, thresholds=thr)
            rt.append(res["timing"])
            song = Path(p).parents[2].name
            safe = "".join(ch if ch.isalnum() else "_" for ch in song)[:24]
            name = f"real_{i:02d}_{safe}_{Path(p).stem}.png"
            write_png(out / name, draw_overlay(img, res))
            counts = {}
            for o in res["objects"]:
                counts[o[1]] = counts.get(o[1], 0) + 1
            report["real"].append({"file": p, "overlay": name, "shape": list(img.shape),
                                   "timing": {k: round(v, 3) for k, v in res["timing"].items()},
                                   "counts": dict(sorted(counts.items(), key=lambda kv: -kv[1]))})
        report["real_time_s"] = {k: float(np.median([t[k] for t in rt])) for k in rt[0]}

    (out / "bench_metrics.json").write_text(json.dumps(report, indent=1, ensure_ascii=False),
                                            encoding="utf-8")
    lines = [f"checkpoint {ck}"]
    if "bench" in report:
        b = report["bench"]["all"]
        lines.append(f"bench: {b['n_images']} systems; det micro P {b['det_micro']['p']:.4f} "
                     f"R {b['det_micro']['r']:.4f} F1 {b['det_micro']['f1']:.4f}; CPU s/system "
                     f"mean {report['bench_time_s']['mean']:.3f} median {report['bench_time_s']['median']:.3f}")
        for key, r in report["bench"].items():
            if key != "all":
                lines.append(f"  [{key}] {r['n_images']} systems: det F1 {r['det_micro']['f1']:.4f} "
                             f"(P {r['det_micro']['p']:.4f} R {r['det_micro']['r']:.4f})")
        lines.append("per class (n_gt, P, R, F1), worst first:")
        pcs = sorted(((v["f1"], k, v) for k, v in b["per_class"].items() if v["n_gt"] > 0))
        for f1, k, v in pcs:
            lines.append(f"  {k:24s} n={v['n_gt']:6d}  P {v['p']:.3f}  R {v['r']:.3f}  F1 {v['f1']:.3f}")
        lines.append("masks (IoU, F1, P, R):")
        for k, v in b["per_mask"].items():
            if v["pos_px"]:
                lines.append(f"  {k:16s} IoU {v['iou']:.3f}  F1 {v['f1']:.3f}  P {v['p']:.3f}  R {v['r']:.3f}")
        lines.append("most frequent misses (truth -> predicted instead):")
        for m in b["top_misses"][:25]:
            lines.append(f"  {m['count']:5d}  {m['truth']} -> {m['predicted']}")
    if "real" in report:
        lines.append(f"real chunks: {len(report['real'])}, median CPU timing "
                     + json.dumps({k: round(v, 3) for k, v in report["real_time_s"].items()}))
        for r in report["real"]:
            top = ", ".join(f"{k} {v}" for k, v in list(r["counts"].items())[:8])
            lines.append(f"  {r['overlay']}: {r['shape']} {r['timing']['total']:.2f}s  {top}")
    txt = "\n".join(lines)
    (out / "bench_report.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
