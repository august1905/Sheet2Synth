"""Write the reader's training data and the held-out benchmark.

    python make_data.py train --count 40000          # -> DATA/train/NNNNNN.{png,mask.png,json}
    python make_data.py val --count 1000             # -> DATA/val/...
    python make_data.py bench                        # -> DATA/bench/NNNN.{png,clean.png,mask.png,json}

Training/val images are clean (degrade.py runs on the fly in training).
Seeds: train scores use seeds 0.., val 5_000_000.., bench 9_000_000..;
corpus pieces with index % 10 == 0 are held out of train (val/bench only).
About 85 % procedural scores, 15 % corpus excerpts; fonts in rotation.
manifest.jsonl: one line per sample (id, source, font, staves, size, counts,
problems from checks.py).
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = r"C:\Users\augus\s2s_data\reader"
SEED_BASE = {"train": 0, "val": 5_000_000, "bench": 9_000_000}
P_CORPUS = 0.15


def job_spec(split, i):
    seed = SEED_BASE[split] + i
    r = random.Random(seed * 7919 + 13)
    kind = "corpus" if r.random() < P_CORPUS else "gen"
    return {"split": split, "i": i, "seed": seed, "kind": kind}


def _corpus_pick(split, r):
    import corpus
    idx = corpus.index()
    # .rntxt files are Roman-numeral analyses, not scores (positions stay
    # stable, so the held-out pieces stay the same)
    ok = [k for k in range(len(idx)) if (k % 10 == 0) == (split != "train")
          and not idx[k]["path"].endswith(".rntxt")]
    # balance groups a bit: chorales dominate the corpus
    groups = {}
    for k in ok:
        groups.setdefault(idx[k]["group"], []).append(k)
    g = r.choice(sorted(groups))
    return r.choice(groups[g])


def work(spec):
    import cv2
    import numpy as np
    import checks
    import render
    import scoregen
    t0 = time.time()
    seed = spec["seed"]
    font = render.FONTS[spec["i"] % len(render.FONTS)]
    rng = random.Random(seed)
    try:
        if spec["kind"] == "corpus":
            import corpus
            k = _corpus_pick(spec["split"], rng)
            mei, meta = corpus.excerpt(k, rng)
            source = dict(meta, seed=seed, index=k)
        else:
            mei, meta = scoregen.generate(seed)
            source = {"kind": "gen", "seed": seed, "style": meta["style"]}
        samples = render.render_score(mei, rng, font=font, source=source, check=spec.get("check", False))
    except Exception as e:
        return {"spec": spec, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-800:],
                "samples": [], "dt": time.time() - t0}
    if spec.get("one_per_score") and samples:
        samples = [samples[rng.randrange(len(samples))]]
    tmp = os.path.join(DATA, spec["split"], "_tmp")
    os.makedirs(tmp, exist_ok=True)
    out = []
    for k, s in enumerate(samples):
        stats, probs = checks.check(s.img, s.mask, s.gt)
        if spec["kind"] == "corpus" and any("voice sums" in p for p in probs):
            continue     # corpus import gaps (hidden rests, unmetered bars): keep the truth exact
        s.gt["checks"]["problems"] = probs[:50]
        stem = os.path.join(tmp, f"{seed}_{k}")
        rec = {"stem": stem, "font": s.gt["render"]["font"], "n_staves": s.gt["layout"]["n_staves"],
               "size": s.gt["size"], "notes": len(s.gt["notes"]), "measures": len(s.gt["measures"]),
               "problems": len(probs), "source": s.gt["source"],
               "cut_notes": sum(1 for n in s.gt["notes"] if not n.get("head")),
               "band_shifted": sum(1 for n in s.gt["notes"] if n.get("band_shift"))}
        if spec["split"] == "bench":
            import degrade
            dk = spec["degrade"]
            drng = np.random.default_rng(seed)
            img, noise = degrade.degrade(s.img, drng, dk, s.mask)
            mask = degrade.apply_noise_bit(s.mask, noise)
            s.gt["degradation"] = {"kind": dk, "seed": seed}
            cv2.imwrite(stem + ".png", img)
            cv2.imwrite(stem + ".clean.png", s.img)
            cv2.imwrite(stem + ".mask.png", mask)
            rec["degradation"] = dk
        else:
            cv2.imwrite(stem + ".png", s.img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            cv2.imwrite(stem + ".mask.png", s.mask, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        with open(stem + ".json", "w", encoding="utf-8") as f:
            json.dump(s.gt, f, separators=(",", ":"), ensure_ascii=False)
        out.append(rec)
    return {"spec": spec, "samples": out, "dt": time.time() - t0}


def run(split, count, workers, start=0, bench_kinds=None, only=None, log=print):
    d = os.path.join(DATA, split)
    os.makedirs(d, exist_ok=True)
    man_path = os.path.join(d, "manifest.jsonl")
    done = 0
    if os.path.exists(man_path):
        with open(man_path, encoding="utf-8") as f:
            done = sum(1 for _ in f)
    width = 4 if split == "bench" else 6
    t0 = time.time()
    n_err = 0

    def specs():
        # bounded: Pool.imap_unordered drains its input eagerly
        i, n = start, 0
        while n < (3 * count if split == "bench" else count):
            s = job_spec(split, i)
            if only and s["kind"] != only:    # a gen-only / corpus-only pass
                i += 1
                continue
            if split == "bench":
                s["one_per_score"] = True
                s["degrade"] = bench_kinds[i % len(bench_kinds)]
            yield s
            i += 1
            n += 1

    quota = None
    if split == "bench":
        quota = {"video": count // 2, "scan": count // 4, "clean": count - count // 2 - count // 4}
        if os.path.exists(man_path):
            with open(man_path, encoding="utf-8") as f:
                for line in f:
                    quota[json.loads(line)["degradation"]] -= 1
    man = open(man_path, "a", encoding="utf-8")
    nid = done
    scores = 0
    with mp.Pool(workers, maxtasksperchild=50) as pool:
        for res in pool.imap_unordered(work, specs(), chunksize=1):
            scores += 1
            if res.get("error"):
                n_err += 1
                if n_err <= 20:
                    log(f"error seed {res['spec']['seed']}: {res['error']}\n{res.get('tb', '')}")
            for rec in res["samples"]:
                if nid >= count:
                    break
                if quota is not None:
                    k = rec["degradation"]
                    if quota[k] <= 0:
                        for ext in (".png", ".mask.png", ".json", ".clean.png"):
                            if os.path.exists(rec["stem"] + ext):
                                os.remove(rec["stem"] + ext)
                        continue
                    quota[k] -= 1
                name = f"{nid:0{width}d}"
                for ext in (".png", ".mask.png", ".json", ".clean.png"):
                    src = rec["stem"] + ext
                    if os.path.exists(src):
                        os.replace(src, os.path.join(d, name + ext))
                rec = dict(rec, id=name)
                rec.pop("stem")
                man.write(json.dumps(rec, ensure_ascii=False) + "\n")
                nid += 1
            if scores % 50 == 0:
                man.flush()
                el = time.time() - t0
                rate = (nid - done) / max(1e-6, el)
                log(f"{split}: {nid}/{count} samples, {scores} scores, {n_err} errors, "
                    f"{rate:.2f} samples/s, eta {(count - nid) / max(1e-6, rate) / 60:.1f} min")
            if nid >= count:
                pool.terminate()
                break
    man.close()
    shutil.rmtree(os.path.join(d, "_tmp"), ignore_errors=True)
    el = time.time() - t0
    info = {"split": split, "samples": nid, "new": nid - done, "scores": scores, "errors": n_err,
            "seconds": round(el, 1), "samples_per_s": round((nid - done) / max(1e-6, el), 3), "workers": workers}
    with open(os.path.join(d, "throughput.json"), "w") as f:
        json.dump(info, f, indent=1)
    log(json.dumps(info))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["train", "val", "bench"])
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--start", type=int, default=0, help="first score index (resume with a new range)")
    ap.add_argument("--only", choices=["gen", "corpus"], default=None,
                    help="only the procedural or only the corpus jobs of the index range (two passes "
                         "over the same range cover every job exactly once)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.split == "bench":
        # 150 video, 75 scan, 75 clean
        kinds = ["video", "video", "scan", "clean"]
        run("bench", a.count or 300, a.workers, a.start, bench_kinds=kinds, only=a.only)
    else:
        run(a.split, a.count or (40000 if a.split == "train" else 1000), a.workers, a.start, only=a.only)


if __name__ == "__main__":
    main()
