"""Audiveris baseline on the reader benchmark. Run with the APP's Python:

    python train/bench_audiveris.py [--parallel 3]

Each bench image goes through sheet2synth.omr.run (Audiveris hidden, batch
mode) and sheet2synth.score.read_chunk, exactly as the app reads a chunk
(pass 1: every bench system starts with its own clef), and is scored
against its truth with scoring.compare. Writes
DATA/bench/audiveris_results.json (per image + summary by degradation) and
prints the summary table.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from sheet2synth import omr, score  # noqa: E402
import scoring  # noqa: E402

DATA = r"C:\Users\augus\s2s_data\reader"
BENCH = os.path.join(DATA, "bench")


def table(summary):
    cols = ["systems", "notes", "pitch_onset", "pitch_onset_dur", "pitch_onset_dur_staff", "grace_pitch_onset",
            "exact_bar_rate", "bar_len_ok_rate", "bar_count_ok_rate", "mean_abs_bar_count_diff", "read_failed"]
    lines = ["| set | systems | notes | F1 pitch+onset | F1 +dur | F1 +dur+staff | grace F1 | exact bars | "
             "bar len ok | bar count ok | mean abs bar diff | failed reads |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in summary.items():
        lines.append(f"| {k} | {s['systems']} | {s['notes']} | {s['pitch_onset']['F1']:.3f} | "
                     f"{s['pitch_onset_dur']['F1']:.3f} | {s['pitch_onset_dur_staff']['F1']:.3f} | "
                     f"{s['grace_pitch_onset']['F1']:.3f} | {s['exact_bar_rate']:.3f} | {s['bar_len_ok_rate']:.3f} | "
                     f"{s['bar_count_ok_rate']:.3f} | {s['mean_abs_bar_count_diff']:.2f} | {s['read_failed']} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    with open(os.path.join(BENCH, "manifest.jsonl"), encoding="utf-8") as f:
        man = [json.loads(l) for l in f]
    if a.limit:
        man = man[:a.limit]
    imgs = [os.path.join(BENCH, m["id"] + ".png") for m in man]
    out_root = os.path.join(BENCH, "audiveris_omr")
    t0 = time.time()
    parts = [imgs[k::a.parallel] for k in range(a.parallel)]

    def go(k):
        return omr.run(parts[k], os.path.join(out_root, f"w{k}"), log=lambda *x: print(f"[w{k}]", *x, flush=True),
                       batch=20)

    res = {}
    with ThreadPoolExecutor(a.parallel) as ex:
        for r in ex.map(go, range(a.parallel)):
            res.update(r)
    t_omr = time.time() - t0
    per, counts = [], {}
    for m, p in zip(man, imgs):
        with open(os.path.join(BENCH, m["id"] + ".json"), encoding="utf-8") as f:
            gt = json.load(f)
        n_st = gt["layout"]["n_staves"]
        try:
            data = score.read_chunk(res.get(p) or [], n_st)
        except Exception as e:
            data = None
        truth = scoring.truth_measures(gt)
        c = scoring.compare(data, truth)
        kind = gt["degradation"]["kind"]
        counts.setdefault(kind, []).append(c)
        per.append({"id": m["id"], "kind": kind, "n_staves": n_st, "mxl": [os.path.relpath(x, BENCH) for x in res.get(p) or []],
                    "counts": c})
    summary = {k: scoring.summarize(v) for k, v in sorted(counts.items())}
    summary["overall"] = scoring.summarize([c for v in counts.values() for c in v])
    out = {"engine": "audiveris (sheet2synth.omr.run + score.read_chunk)", "omr_seconds": round(t_omr, 1),
           "seconds_per_image": round(t_omr / max(1, len(imgs)) * a.parallel, 2), "parallel": a.parallel,
           "summary": summary, "table": table(summary), "per_image": per}
    with open(os.path.join(BENCH, "audiveris_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(out["table"])
    print(f"OMR wall time {t_omr:.0f} s for {len(imgs)} images ({a.parallel} Audiveris processes)")


if __name__ == "__main__":
    main()
