"""Re-render the samples whose checks reported problems with the current
code and rewrite them (json always; image and mask only where they changed,
e.g. after a scoregen fix; bench images are re-degraded with their recorded
seed). Rendering is deterministic, so unaffected pixels stay identical. Used
after fixing a bug while a split was being written.

    python repair.py train|val|bench [--workers 8] [--manifest] [--ids 0001,0002]

--manifest also rewrites manifest.jsonl (only when no make_data.py run is
writing that split).
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_data import DATA, SEED_BASE  # noqa: E402


def _write(path, img, params=()):
    """Atomic image write (a trainer may be reading the split)."""
    tmp = path[:-4] + ".tmp.png"
    cv2.imwrite(tmp, img, list(params))
    os.replace(tmp, path)


def redo(job):
    import checks
    import render
    import scoregen
    split, seed, items = job
    i = seed - SEED_BASE[split]
    font = render.FONTS[i % len(render.FONTS)]
    rng = random.Random(seed)
    src0 = items[0][1]["source"]
    try:
        if src0["kind"] == "corpus":
            import corpus
            from make_data import _corpus_pick
            k = _corpus_pick(split, rng)
            mei, meta = corpus.excerpt(k, rng)
            source = dict(meta, seed=seed, index=k)
        else:
            mei, meta = scoregen.generate(seed)
            source = {"kind": "gen", "seed": seed, "style": meta["style"]}
        samples = render.render_score(mei, rng, font=font, source=source, check=False)
    except Exception as e:
        return [(rid, None, f"{type(e).__name__}: {e}") for rid, _ in items]
    by = {(s.gt["source"]["page"], s.gt["source"]["system"]): s for s in samples}
    out = []
    d = os.path.join(DATA, split)
    for rid, rec in items:
        s = by.get((rec["source"]["page"], rec["source"]["system"]))
        if s is None:
            out.append((rid, None, "system not found"))
            continue
        stats, probs = checks.check(s.img, s.mask, s.gt)
        s.gt["checks"]["problems"] = probs[:50]
        path = os.path.join(d, rid + ".json")
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
        clean_path = os.path.join(d, rid + (".clean.png" if split == "bench" else ".png"))
        old_img = cv2.imread(clean_path, cv2.IMREAD_GRAYSCALE)
        if old_img is None or old_img.shape != s.img.shape or (old_img != s.img).any():
            if split == "bench":
                import degrade
                dk = old["degradation"]["kind"]
                img, noise = degrade.degrade(s.img, np.random.default_rng(old["degradation"]["seed"]), dk, s.mask)
                _write(os.path.join(d, rid + ".png"), img)
                _write(clean_path, s.img)
                _write(os.path.join(d, rid + ".mask.png"), degrade.apply_noise_bit(s.mask, noise))
            else:
                _write(clean_path, s.img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                _write(os.path.join(d, rid + ".mask.png"), s.mask, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if "degradation" in old:
            s.gt["degradation"] = old["degradation"]
        with open(path + ".tmp", "w", encoding="utf-8") as f:   # atomic: a trainer may be reading
            json.dump(s.gt, f, separators=(",", ":"), ensure_ascii=False)
        os.replace(path + ".tmp", path)
        out.append((rid, len(probs), None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=list(SEED_BASE))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--ids", default=None, help="comma-separated ids to redo (default: samples with problems)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    d = os.path.join(DATA, a.split)
    with open(os.path.join(d, "manifest.jsonl"), encoding="utf-8") as f:
        man = [json.loads(line) for line in f]
    jobs = {}
    want = set(a.ids.split(",")) if a.ids else None
    for rec in man:
        if (rec["id"] in want) if want else rec.get("problems"):
            jobs.setdefault(rec["source"]["seed"], []).append((rec["id"], rec))
    print(f"{a.split}: redoing {sum(len(v) for v in jobs.values())} samples from {len(jobs)} scores")
    fixed = {}
    with mp.Pool(a.workers) as pool:
        for res in pool.imap_unordered(redo, [(a.split, s, v) for s, v in jobs.items()]):
            for rid, n, err in res:
                fixed[rid] = (n, err)
                if err or n:
                    print(rid, "still", n, "problems" if not err else err)
    ok = sum(1 for n, e in fixed.values() if not e and not n)
    print(f"repaired {ok} / {len(fixed)}")
    if a.manifest:
        for k, rec in enumerate(man):
            if rec["id"] in fixed and fixed[rec["id"]][1] is None:
                with open(os.path.join(d, rec["id"] + ".json"), encoding="utf-8") as f:
                    man[k] = record(json.load(f), rec["id"])
        with open(os.path.join(d, "manifest.jsonl"), "w", encoding="utf-8") as f:
            for rec in man:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def record(gt, rid):
    """The manifest line of a sample (same fields as make_data.work)."""
    rec = {"font": gt["render"]["font"], "n_staves": gt["layout"]["n_staves"], "size": gt["size"],
           "notes": len(gt["notes"]), "measures": len(gt["measures"]),
           "problems": len(gt["checks"].get("problems") or []), "source": gt["source"],
           "cut_notes": sum(1 for n in gt["notes"] if not n.get("head")),
           "band_shifted": sum(1 for n in gt["notes"] if n.get("band_shift"))}
    if "degradation" in gt:
        rec["degradation"] = gt["degradation"]["kind"]
    rec["id"] = rid
    return rec


if __name__ == "__main__":
    main()
