"""True accuracy of the whole conversion, measured against performances whose
every note is known.

    python train/bench_truth.py [--songs dna,synth_solo] [--insts piano,ep_fm,...] [--listeners ours,bytedance]

The bench songs have no hand-made truth, so this makes some. For each song:

1. truth: the app aligns the song's own score to its real recording (cached
   transcription) once; the result - every sheet note, with the performer's
   tempo curve, note lengths and loudness - plus a little human timing jitter
   (sd 7 ms) is the truth performance;
2. each instrument (held-out patches the listener never trained on, plus a
   General MIDI piano for reference) plays the truth -> audio;
3. each listener transcribes that audio and the app aligns the song's score to
   it exactly as a conversion would (same anchors, split and timing mode),
   once with the score as read and once with planted misreads (2% of the
   notes moved by a semitone, a tone or an octave, the audio unchanged);
4. the app's notes are scored against the truth: onset F1 at 50 ms and 25 ms
   (right pitch and time), timing error of the matched notes, wrong pitches,
   and for the planted misreads how many the recording corrected.

Writes ~/s2s_data/truth/<song>/<inst>.flac (to listen to) and results.jsonl.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
OUT = os.path.join(os.path.expanduser("~"), "s2s_data", "truth")
REGISTRY = os.path.join(os.path.expanduser("~"), "s2s_data", "listener", "registry.json")
SR16 = 16000

INSTS = {   # name -> registry id (all held out from training except the GM piano)
    "piano": "fluid:gm0",
    "ep_fm": "home:120", "ep_dx": "dexed:ep0", "ep_surge": "surge:Keys/DX EP",
    "clav": "homekeys:180", "harpsi": "homekeys:144",
    "organ_tonewheel": "homekeys:126", "organ_pipe": "homekeys:0", "organ_dx": "dexed:organ0",
    "organ_surge": "surge:Keys/House Organ",
    "synth_dx": "dexed:rand110", "synth_poly": "surge:Polysynths/Oberheim Dreams",
    "synth_pluck": "surge:Plucks/Simple PW", "synth_pad": "surge:Pads/Moody Statement",
    "synth_slowpad": "home:126",
}
LISTENERS = {"ours": "ours", "bytedance": "bytedance",
             "s2full": os.path.join(os.path.expanduser("~"), "s2s_data", "listener", "runs", "stage2", "w04000.pt")}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def song_folder(name):
    import bench_e2e
    return bench_e2e.SONGS.get(name) or bench_e2e.KEYS_SONGS[name]


def load_song(name):
    folder = song_folder(name)
    with open(os.path.join(folder, "work", "score_notes.json")) as f:
        return folder, json.load(f)


def run_align(sn, tr, notes=None):
    """align.align exactly as pipeline._align_and_write calls it -> result (None if it fails)."""
    from sheet2synth import align, pipeline
    quiet = lambda *a, **k: None
    kw = {"timing": sn.get("timing") or "sheet", "time_sig": tuple(sn["time"]) if sn.get("time") else None}
    notes = notes if notes is not None else sn["notes"]
    if sn.get("anchors"):
        return align.align(notes, sn["measures"], tr, sn.get("anchors"), sn.get("split", 60), quiet, None, **kw)
    return pipeline._align_free(notes, sn["measures"], tr, sn.get("split", 60), quiet, None, **kw)


def make_truth(name, seed=0):
    """The song's own alignment to its real recording -> truth notes (audio seconds)."""
    path = os.path.join(OUT, name, "truth.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    from sheet2synth import audio
    folder, sn = load_song(name)
    tr = audio.load_cached(os.path.join(folder, "work", "transcription.npz"))
    res = run_align(sn, tr)
    rng = np.random.default_rng(seed)
    off = res["offset"]
    notes = []
    for x in res["notes"]:
        j = float(np.clip(rng.normal(0, 0.007), -0.02, 0.02))
        on = x["on"] + off + j
        notes.append({"on": round(on, 4), "off": round(max(x["off"] + off + j, on + 0.06), 4),
                      "pitch": int(x["pitch"]), "vel": int(x["vel"] or 70),
                      "beat": round(float(x.get("_b0", x["beat"])), 4)})
    truth = {"notes": sorted(notes, key=lambda n: (n["on"], n["pitch"])),
             "pedal": [[a + off, b + off] for a, b in res["pedal"]],
             "real_stats": {k: res["stats"].get(k) for k in ("matched_pct", "bars_repaired", "misreads_fixed")}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(truth, f)
    return truth


def render_truth(name, inst_name, truth):
    path = os.path.join(OUT, name, f"{inst_name}.flac")
    import soundfile as sf
    if os.path.exists(path):
        return sf.read(path, dtype="float32")[0]
    import listener_render as R
    from scipy.signal import resample_poly
    with open(REGISTRY, encoding="utf-8") as f:
        reg = json.load(f)
    reg = {e["id"]: e for e in (reg if isinstance(reg, list) else reg.values())}
    inst = reg[INSTS[inst_name]]
    notes = [(n["on"], n["off"], n["pitch"], n["vel"]) for n in truth["notes"]]
    ped = [tuple(p) for p in truth["pedal"]] if inst["family"] in ("acoustic", "epiano") else []
    dur = max(b for _, b, _, _ in notes) + 3.0
    y = R.render(inst, notes, ped, dur)
    sr = R.engine_sr(inst)
    if sr != SR16:
        y = resample_poly(y, SR16 // 100, sr // 100).astype(np.float32)
    y = (y / max(1e-6, float(np.abs(y).max())) * 0.7).astype(np.float32)
    sf.write(path, y, SR16, subtype="PCM_16")
    return y


def plant(sn, truth, rate=0.02, seed=1, unsure=False):
    """A copy of the score's notes with rate of them moved (pitch +-1, +-2, +-12);
    returns (notes, {(beat, wrong pitch): truth pitch}). unsure: the planted
    notes lose the reader's pitch confidence (a misread the reader doubted)."""
    rng = np.random.default_rng(seed)
    tset = {(n["beat"], n["pitch"]) for n in truth["notes"]}
    at = {}
    for n in sn["notes"]:
        at.setdefault(round(n["start"], 4), set()).add(n["pitch"])
    notes, planted = [], {}
    for n in sn["notes"]:
        n = dict(n)
        b = round(n["start"], 4)
        if (b, n["pitch"]) in tset and rng.random() < rate:
            for d in rng.permutation([1, -1, 2, -2, 12, -12]):
                q = n["pitch"] + int(d)
                if 21 <= q <= 108 and q not in at[b]:
                    planted[(b, q)] = n["pitch"]
                    at[b].add(q)
                    n["pitch"] = q
                    if unsure:
                        n["pconf"] = None
                    break
        notes.append(n)
    return notes, planted


def score(res, truth, planted=None):
    """The app's notes vs the truth."""
    import mir_eval
    est = [(x["on"] + res["offset"], int(x["pitch"])) for x in res["notes"]]
    ref = [(n["on"], n["pitch"]) for n in truth["notes"]]
    hz = lambda p: 440.0 * 2 ** ((np.asarray(p, float) - 69) / 12)
    iv = lambda xs: np.array([[t, t + 0.1] for t, _ in xs])
    out = {"truth_notes": len(ref), "app_notes": len(est)}
    for tol in (0.05, 0.025):
        m = mir_eval.transcription.match_notes(iv(ref), hz([p for _, p in ref]), iv(est), hz([p for _, p in est]),
                                               onset_tolerance=tol, offset_ratio=None)
        p, r = len(m) / max(1, len(est)), len(m) / max(1, len(ref))
        out[f"f1_{int(tol * 1000)}ms"] = round(2 * p * r / max(1e-9, p + r), 4)
        if tol == 0.05:
            err = np.array([est[j][0] - ref[i][0] for i, j in m])
            out["median_err_ms"] = round(1000 * float(np.median(np.abs(err))), 1) if len(err) else None
            out["p95_err_ms"] = round(1000 * float(np.percentile(np.abs(err), 95)), 1) if len(err) else None
            hit_r = {i for i, _ in m}
            hit_e = {j for _, j in m}
            # unmatched truth notes with an app note at their time but another pitch
            wrong, late = {"octave": 0, "other": 0}, 0
            et = np.array([t for t, _ in est])
            for i, (t, pr) in enumerate(ref):
                if i in hit_r:
                    continue
                near = [j for j in np.flatnonzero(np.abs(et - t) <= 0.05) if j not in hit_e]
                same = [j for j in np.flatnonzero(np.abs(et - t) <= 0.25) if j not in hit_e and est[j][1] == pr]
                if same:
                    late += 1
                elif near:
                    d = min(abs(est[j][1] - pr) for j in near)
                    wrong["octave" if d % 12 == 0 else "other"] += 1
            out["missed_pct"] = round(100 * (len(ref) - len(m)) / max(1, len(ref)), 2)
            out["mistimed_50_250ms"] = late
            out["wrong_pitch_octave"], out["wrong_pitch_other"] = wrong["octave"], wrong["other"]
    if planted:
        by_beat = {}
        for x in res["notes"]:
            by_beat.setdefault(round(float(x.get("_b0", x["beat"])), 4), []).append(int(x["pitch"]))
        fixed = sum(1 for (b, q), p in planted.items() if p in by_beat.get(b, []) and q not in by_beat.get(b, []))
        out["planted"] = len(planted)
        out["planted_fixed"] = fixed
    st = res["stats"]
    out.update({k: st.get(k) for k in ("matched_pct", "misreads_fixed", "octave_shifts", "bars_repaired")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", default="dna")
    ap.add_argument("--insts", default=",".join(INSTS))
    ap.add_argument("--listeners", default="ours")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    ap.add_argument("--adapt", type=int, default=0, help="also: fine-tune the listener on the recording "
                    "against the first alignment's notes for this many steps, listen and align again")
    ap.add_argument("--adapt-rounds", type=int, default=1)
    ap.add_argument("--adapt-part", default="all", choices=("all", "top", "head"))
    ap.add_argument("--adapt-device", default=None, help="device for self-training (default: --device)")
    ap.add_argument("--adapt-crop", type=float, default=-1, help="seconds (cached parts only); -1: the device default")
    ap.add_argument("--mask-unheard", action="store_true",
                    help="self-training: leave the sheet notes the first listen didn't hear open (no label)")
    ap.add_argument("--adapt-from", default="as_read", choices=("as_read", "planted", "planted_unsure"),
                    help="which sheet the self-training labels come from (the planted ones carry misreads)")
    ap.add_argument("--skip-base", action="store_true", help="adapt runs: skip the planted variants of the first pass")
    a = ap.parse_args()
    from sheet2synth import listener as L
    res_path = os.path.join(OUT, "results.jsonl")
    for name in a.songs.split(","):
        _, sn = load_song(name)
        truth = make_truth(name)
        log(f"{name}: truth {len(truth['notes'])} notes; real recording {truth['real_stats']}")
        planted_notes, planted = plant(sn, truth)
        unsure_notes, _ = plant(sn, truth, unsure=True)
        for inst in a.insts.split(","):
            t0 = time.time()
            y = render_truth(name, inst, truth)
            t_render = time.time() - t0
            for lst in a.listeners.split(","):
                t1 = time.time()
                model = L.resolve(LISTENERS[lst]) if lst in LISTENERS else lst
                tr = L.transcribe_array(y, model, a.device, batch=4)
                rec = {"song": name, "inst": inst, "listener": lst, "tag": a.tag,
                       "heard": len(tr["notes"]), "render_s": round(t_render), "listen_s": round(time.time() - t1)}
                first = None
                kinds = {"as_read": (None, None), "planted": (planted_notes, planted),
                         "planted_unsure": (unsure_notes, planted)}
                for kind, (notes, pl) in kinds.items():
                    if a.skip_base and kind not in ("as_read", a.adapt_from):
                        rec[kind] = {}
                        continue
                    try:
                        r = run_align(sn, tr, notes)
                        rec[kind] = score(r, truth, pl)
                        if kind == a.adapt_from:
                            first = r
                    except Exception as e:  # noqa: BLE001
                        rec[kind] = {"error": f"{type(e).__name__}: {e}"}
                cur = first
                a_notes, a_pl = kinds[a.adapt_from]
                rec["adapt_from"], rec["adapt_part"] = a.adapt_from, a.adapt_part
                rec["adapt_steps"], rec["mask_unheard"] = a.adapt, a.mask_unheard
                for rnd in range(a.adapt_rounds if a.adapt and cur else 0):
                    from sheet2synth.listener import adapt as A
                    t2 = time.time()
                    tr2, _ = A.learn(y, cur, model, a.adapt_device or a.device, log=lambda *m: None,
                                     part=a.adapt_part, steps=a.adapt, trust_unheard=not a.mask_unheard,
                                     crop=a.adapt_crop)
                    key = "adapted" if rnd == 0 else f"adapted{rnd + 1}"
                    try:
                        cur = run_align(sn, tr2, a_notes)
                        rec[key] = score(cur, truth, a_pl)
                        if a.adapt_from == "as_read":
                            rec[key + "_unsure"] = score(run_align(sn, tr2, unsure_notes), truth, planted)
                    except Exception as e:  # noqa: BLE001
                        rec[key] = {"error": f"{type(e).__name__}: {e}"}
                        cur = None
                    rec[key]["adapt_s"] = round(time.time() - t2)
                    ad = rec[key]
                    log(f"  {inst:16s} {lst:9s} {key}: F1@50 {ad.get('f1_50ms')}  F1@25 {ad.get('f1_25ms')}  "
                        f"missed {ad.get('missed_pct')}%  oct {ad.get('wrong_pitch_octave')} "
                        f"other {ad.get('wrong_pitch_other')}  planted fixed {ad.get('planted_fixed')}/{ad.get('planted')}"
                        f"  ({ad['adapt_s']} s)")
                    if cur is None:
                        break
                with open(res_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                s, p, u = rec["as_read"], rec["planted"], rec["planted_unsure"]
                log(f"  {inst:16s} {lst:9s} F1@50 {s.get('f1_50ms')}  F1@25 {s.get('f1_25ms')}  "
                    f"missed {s.get('missed_pct')}%  oct {s.get('wrong_pitch_octave')} other {s.get('wrong_pitch_other')}  "
                    f"med {s.get('median_err_ms')} ms  | planted fixed {p.get('planted_fixed')}/{p.get('planted')} "
                    f"F1@50 {p.get('f1_50ms')} | unsure fixed {u.get('planted_fixed')} F1@50 {u.get('f1_50ms')}")


if __name__ == "__main__":
    main()
