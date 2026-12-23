"""Score listeners on the held-out test sets.

    python eval_listener.py --models bytedance,runs/stage1/best.pt [--sets t1,t2,t3] [--limit 0]

T1  rendered test clips: test-only instruments (jRhodes3d, 20 % of Surge and
    Dexed patches, held-out home-synth patches) on test-split MIDI
T2  MAESTRO v3 test recordings (real Disklavier audio), 60 s excerpts
T3  BabySlakh keyboard parts (piano, electric piano, organ, synth; never
    trained on): each part alone, and inside the full band mix (recall only)
Per set and family: note-onset precision / recall / F1 (50 ms, mir_eval) and
the extra notes by kind (double, re-strike, overtone, neighbour, octave
below, other). Results: DATA/eval/<model>.json and a table on stdout.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import listener_data as D  # noqa: E402

EVAL = os.path.join(D.DATA, "eval")
SLAKH = os.path.join(D.DATA, r"eval\babyslakh\babyslakh_16k")
HARM = (12, 19, 24, 28, 31)


def family_of_program(prog):
    if prog <= 3:
        return "acoustic"
    if prog <= 5:
        return "epiano"
    if prog <= 7:
        return "keys"
    if 16 <= prog <= 23:
        return "organ"
    if 80 <= prog <= 95:
        return "synth"
    return None


SLAKH_PLUGINS = {"acoustic": ("the_gentleman", "the_grandeur", "grand_piano", "upright_piano", "alicias_keys",
                             "concert_grand", "the_giant_modern_studio", "ragtime_piano"),
                 "epiano": ("wurly_ep", "scarbee_mark_i", "scarbee_a_200", "scarbee_pianet"),
                 "keys": ("scarbee_clavinet_full",)}


def family_of_plugin(name):
    """Slakh's program numbers don't always match the patch it rendered with."""
    base = name.lower().replace(".nkm", "")
    return next((f for f, names in SLAKH_PLUGINS.items() if base in names), None)


def match(est, ref, tol=0.05):
    """mir_eval onset matching -> (pairs, unmatched est indices)."""
    import mir_eval
    if not est or not ref:
        return [], list(range(len(est)))
    hz = lambda p: 440.0 * 2 ** ((np.asarray(p, float) - 69) / 12)
    ri = np.array([[n[0], n[0] + 0.1] for n in ref])
    ei = np.array([[n[0], n[0] + 0.1] for n in est])
    m = mir_eval.transcription.match_notes(ri, hz([n[2] for n in ref]), ei, hz([n[2] for n in est]),
                                           onset_tolerance=tol, offset_ratio=None)
    used = {j for _, j in m}
    return m, [j for j in range(len(est)) if j not in used]


def classify_extra(n, ref):
    """Why an unmatched transcribed note is there, judged against the true notes."""
    t, p = n[0], n[2]
    if not ref:
        return "other"
    r = np.asarray(ref, float)
    on, off, rp = r[:, 0], r[:, 1], r[:, 2]
    sounding = (on <= t + 0.03) & (off >= t)
    near = np.abs(on - t) <= 0.06
    if ((rp == p) & (np.abs(on - t) <= 0.35)).any():
        return "double"
    if ((rp == p) & sounding).any():
        return "re-strike"
    if ((near | sounding) & np.isin(p - rp, HARM)).any():
        return "overtone"
    if (near & (np.abs(p - rp) <= 2)).any():
        return "neighbour"
    if (near & (p - rp == -12)).any():
        return "octave below"
    return "other"


class Acc:
    def __init__(self):
        self.d = {}

    def add(self, key, est, ref, recall_only=False):
        a = self.d.setdefault(key, {"hit": 0, "est": 0, "ref": 0, "extra": {}, "recall_only": recall_only})
        m, extra = match(est, ref)
        a["hit"] += len(m)
        a["est"] += len(est)
        a["ref"] += len(ref)
        if not recall_only:
            for j in extra:
                k = classify_extra(est[j], ref)
                a["extra"][k] = a["extra"].get(k, 0) + 1

    def table(self):
        out = {}
        for k, a in sorted(self.d.items()):
            p, r = a["hit"] / max(a["est"], 1), a["hit"] / max(a["ref"], 1)
            row = {"recall": round(r, 4), "ref_notes": a["ref"]}
            if not a["recall_only"]:
                row.update(precision=round(p, 4), f1=round(2 * p * r / max(p + r, 1e-9), 4),
                           extra_per_100=round(100 * (a["est"] - a["hit"]) / max(a["ref"], 1), 1),
                           extra_kinds={x: round(100 * v / max(a["ref"], 1), 1) for x, v in
                                        sorted(a["extra"].items(), key=lambda kv: -kv[1])})
            out[k] = row
        return out


def transcribe(y, model):
    from sheet2synth import listener as L
    return L.transcribe_array(y, model, "cuda", batch=8)["notes"]


def in_range(notes, t0, t1):
    return [n for n in notes if t0 <= n[0] < t1]


def t1(model, acc, limit):
    cs = D.ClipSource("test")
    idx = list(cs.idx)[:limit or None]
    for i in idx:
        y = D._read(os.path.join(cs.dir, cs.meta["file"][i]), 0, int(30 * D.SR))
        notes, ped = cs.labels(i)
        ref = in_range(notes.tolist(), 0.0, 29.9)
        est = in_range(transcribe(y, model), 0.0, 29.9)
        fam, eng = cs.meta["family"][i], cs.meta["engine"][i]
        acc.add(f"T1/{fam}", est, ref)
        acc.add(f"T1/{fam}/{eng}", est, ref)
        added = os.path.basename(cs.meta["file"][i])[0].isalpha()     # tagged clips: the added instruments
        acc.add(f"T1/{fam}/{'added' if added else 'first'}", est, ref)


def t2(model, acc, limit, excerpt=60.0):
    ms = D.MaestroSource("test")
    rows = list(range(0, len(ms), 4))[:limit or None]
    for i in rows:
        t0 = min(30.0, max(0.0, ms.dur[i] - excerpt))
        y = D._read(D.maestro_paths(ms.rows[i])[0], int(t0 * D.SR), int(excerpt * D.SR))
        notes, _ = ms.labels(i)
        ref = [(a - t0, b - t0, p, v) for a, b, p, v in notes.tolist() if t0 <= a < t0 + excerpt - 0.1]
        est = in_range(transcribe(y, model), 0.0, excerpt - 0.1)
        acc.add("T2/real-piano", est, ref)


def slakh_parts():
    import yaml
    for tr in sorted(glob.glob(os.path.join(SLAKH, "Track*"))):
        with open(os.path.join(tr, "metadata.yaml"), encoding="utf-8") as f:
            meta = yaml.safe_load(f)
        for sid, s in (meta.get("stems") or {}).items():
            if s.get("is_drum"):
                continue
            fam = family_of_plugin(s.get("plugin_name", "")) or family_of_program(int(s.get("program_num", -1)))
            wav, mid = os.path.join(tr, "stems", f"{sid}.wav"), os.path.join(tr, "MIDI", f"{sid}.mid")
            if fam and os.path.exists(wav) and os.path.exists(mid):
                yield tr, sid, fam, s.get("plugin_name", ""), wav, mid


def t3(model, acc, limit):
    import soundfile as sf
    import listener_render as R
    parts = list(slakh_parts())[:limit or None]
    mixes = {}
    for tr, sid, fam, plugin, wav, mid in parts:
        y, sr = sf.read(wav, dtype="float32", always_2d=True)
        assert sr == D.SR, (wav, sr)
        y = y.mean(1)
        notes, _ = R.read_midi(mid)
        dur = len(y) / D.SR
        ref = in_range(notes, 0.0, dur - 0.1)
        if len(ref) < 10:
            continue
        acc.add(f"T3/{fam}", in_range(transcribe(y, model), 0.0, dur - 0.1), ref)
        if tr not in mixes:
            m, _ = sf.read(os.path.join(tr, "mix.wav"), dtype="float32", always_2d=True)
            mixes = {tr: in_range(transcribe(m.mean(1), model), 0.0, dur - 0.1)}
        acc.add(f"T3-in-mix/{fam}", mixes[tr], ref, recall_only=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="bytedance")
    ap.add_argument("--sets", default="t1,t2,t3")
    ap.add_argument("--limit", type=int, default=0, help="items per set (0 = all)")
    a = ap.parse_args()
    os.makedirs(EVAL, exist_ok=True)
    results = {}
    for model in a.models.split(","):
        path = model if model == "bytedance" or os.path.isabs(model) else os.path.join(D.DATA, model)
        name = "bytedance" if model == "bytedance" else re.sub(r"[\\/:]+", "_", model.replace(".pt", ""))
        acc = Acc()
        t = time.time()
        for s in a.sets.split(","):
            try:
                {"t1": t1, "t2": t2, "t3": t3}[s](path, acc, a.limit)
            except FileNotFoundError as e:
                print(f"{name}: skipping {s} ({e})")
        res = acc.table()
        res["_seconds"] = round(time.time() - t)
        results[name] = res
        out = os.path.join(EVAL, name + ".json")
        try:                                   # keep scores from earlier runs on other sets
            with open(out, encoding="utf-8") as f:
                res = {**json.load(f), **res}
        except (OSError, ValueError):
            pass
        with open(out + ".part", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        os.replace(out + ".part", out)
    keys = sorted({k for r in results.values() for k in r if not k.startswith("_")})
    names = list(results)
    print(f"{'set/family':30s}" + "".join(f"{n[:22]:>24s}" for n in names))
    for k in keys:
        cells = []
        for n in names:
            r = results[n].get(k)
            if not r:
                cells.append("")
            elif "f1" in r:
                cells.append(f"F1 {r['f1']:.3f} (+{r['extra_per_100']:.0f}/100)")
            else:
                cells.append(f"recall {r['recall']:.3f}")
        print(f"{k:30s}" + "".join(f"{c:>24s}" for c in cells))


if __name__ == "__main__":
    main()
