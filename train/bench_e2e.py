"""Whole-conversion benchmark of the sheet-reading engines on real songs.

    python train/bench_e2e.py [--engines audiveris,reader,both] [--songs a,b] [--out DIR]

For each song (a finished song folder: work/video.mp4 or its source video,
work/audio.*, work/transcription.npz) and each engine, the app converts the
song's video again into OUT/<engine>/<song>/ with `--engine <engine>`: the
same frames, the cached audio and transcription, so only the sheet reading
differs. The song folders are only read. Per run it records what the
recording says about the reading (no hand-made truth exists for these):

- bars, bars whose notes don't add up after the sheet check (left to the
  recording's timing), the sheet check's fixes;
- sheet notes, matched % (heard where the sheet has them), sheet notes never
  heard, pitch fixes the recording made (misreads_fixed), notes moved within
  their bar, heard notes not in the sheet;
- seconds for the whole run and for the sheet reading (systems found ->
  audio).

Writes OUT/summary.json and prints a table per song.
"""
import argparse
import datetime
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# where the finished song folders are (a git worktree has none: point it at
# the main checkout with $S2S_SONGS_ROOT)
SONGS_ROOT = os.environ.get("S2S_SONGS_ROOT") or ROOT
QA = os.path.join(SONGS_ROOT, "_dev", "qa2", "runs")
SONGS = {   # name -> finished song folder (read only)
    "gymnopedie": os.path.join(QA, "Erik Satie, Gymnopédie No. 1"),
    "anomalie": os.path.join(QA, "anomalie"),
    "ballade": os.path.join(QA, "ballade_long"),
    "cute": os.path.join(QA, "cute_local"),
    "hugo": os.path.join(QA, "hugo_nocturne"),
    "season": os.path.join(QA, "season the music\U0001f9c2"),
    "sunny": os.path.join(QA, "sunny"),
    "skating": os.path.join(SONGS_ROOT, "Vince Guaraldi Trio - Skating (Piano Transcription)"),
    # jazz hand font, meter changing bar by bar (7/8 6/8 3/8 4/8 3/4 4/4), key changes
    "delusion": os.path.join(SONGS_ROOT, "No One Can Keep Up With This 7 8… (Hiromi Transcription)"),
    # two voices per staff with ties between them, ties chained over 3 notes and over system breaks
    "hisaishi": os.path.join(SONGS_ROOT, "The Name of Life Joe Hisaishi Transcription and Harmonic Analysis"),
}
# keyboard (not piano) videos the user picked, converted once with the app into ~/s2s_data (--songs dna,...):
# a Rhodes/keys transcription, a keys medley, an organ solo and a synth solo
KEYS_ROOT = os.path.join(os.path.expanduser("~"), "s2s_data", "reader", "keys_songs")
KEYS_SONGS = {n: os.path.join(KEYS_ROOT, n) for n in ("dna", "guitarcenter", "organ_solo", "synth_solo")}
LOCAL_VIDEO = {"cute": os.path.join(SONGS_ROOT, "_dev", "qa2", "app", "media", "cute_av.mp4")}
STATS = ("score_notes", "matched_pct", "score_only", "misreads_fixed", "moved_in_bar", "octave_shifts",
         "audio_only_ignored", "onset_f1_50ms", "ties_merged")


def video_of(name, folder):
    v = os.path.join(folder, "work", "video.mp4")
    return v if os.path.exists(v) else LOCAL_VIDEO.get(name)


def run_one(name, folder, engine, out_root, py, listener=None):
    out = os.path.join(out_root, engine, name)
    shutil.rmtree(out, ignore_errors=True)
    work = os.path.join(out, "work")
    os.makedirs(work)
    for p in glob.glob(os.path.join(glob.escape(folder), "work", "audio.*")) + \
            [os.path.join(folder, "work", "transcription.npz")]:
        if os.path.exists(p) and not p.endswith((".part", ".ytdl")):
            shutil.copy2(p, work)
    src = video_of(name, folder)
    cmd = [py, "-u", "-X", "utf8", "-m", "sheet2synth", src, "-o", out, "--engine", engine,
           "--title", name, "--no-guitar"] + (["--listener", listener] if listener else [])
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    lines = []
    with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as p:
        for line in p.stdout:
            lines.append((time.time() - t0, line.rstrip()))
    secs = time.time() - t0
    with open(os.path.join(out_root, engine, name + ".log"), "w", encoding="utf-8") as f:
        f.write("\n".join(f"{t:8.1f} {l}" for t, l in lines) + f"\nexit={p.returncode} seconds={secs:.0f}\n")
    rec = {"song": name, "engine": engine, "exit": p.returncode, "seconds": round(secs)}
    t_sys = next((t for t, l in lines if l.startswith("systems:")), None)
    t_aud = next((t for t, l in lines if l.startswith(("audio:", "transcription:"))), None)
    if t_sys is not None and t_aud is not None:
        rec["read_seconds"] = round(t_aud - t_sys)
    for t, l in lines:
        m = re.match(r"sheet check: (\d+) bar\(s\) in (\d+) system", l)
        if m:
            rec["bad_bars_before"] = int(m.group(1))
        m = re.match(r"sheet check: (\d+) of (\d+) fixed", l)
        if m:
            rec["bad_bars_after"] = int(m.group(2)) - int(m.group(1))
        if "don't add up; left to the recording" in l:
            rec["bad_bars_after"] = rec.get("bad_bars_before")
        # the reader's other readings, chosen by the recording: bars read again, then checked again
        m = re.match(r"recording: (\d+) of (\d+) (?:doubtful|unsure) bar\(s\) read .*; "
                     r"(\d+) bar\(s\) don't add up", l)
        if m:
            rec["readings_heard"], rec["readings_checked"] = int(m.group(1)), int(m.group(2))
            rec["bad_bars_after"] = int(m.group(3))
        m = re.match(r"OMR failed on (\d+) system", l)
        if m:
            rec["failed_systems"] = int(m.group(1))
    rec.setdefault("bad_bars_before", 0)
    rec.setdefault("bad_bars_after", rec["bad_bars_before"])
    try:
        with open(os.path.join(work, "align_report.json"), encoding="utf-8") as f:
            st = json.load(f)["stats"]
        rec.update({k: st.get(k) for k in STATS})
        with open(os.path.join(work, "score_notes.json"), encoding="utf-8") as f:
            rec["bars"] = len(json.load(f)["measures"])
    except (OSError, ValueError, KeyError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["tail"] = [l for _, l in lines[-8:]]
    return rec


def table(recs):
    cols = ["engine", "bars", "bad_bars_before", "bad_bars_after", "readings_heard", "score_notes", "matched_pct",
            "score_only", "misreads_fixed", "moved_in_bar", "audio_only_ignored", "onset_f1_50ms", "read_seconds", "seconds"]
    out = []
    for song in dict.fromkeys(r["song"] for r in recs):
        out.append(f"\n### {song}\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
        for r in recs:
            if r["song"] == song:
                out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="audiveris,reader,both")
    ap.add_argument("--songs", default=",".join(SONGS))
    ap.add_argument("--out", default=os.path.join(os.path.expanduser("~"), "s2s_data", "reader", "e2e"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--listener", default="",
                    help="bytedance, ours or a listener checkpoint; results go to <out>-listener-<name> "
                         "so the default listener's results stay")
    a = ap.parse_args()
    if a.listener:
        a.out = a.out.rstrip("\\/") + "-listener-" + re.sub(r"[^\w.-]+", "_", os.path.basename(a.listener))
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "summary.json")
    try:
        with open(path, encoding="utf-8") as f:
            recs = json.load(f)
    except (OSError, ValueError):
        recs = []
    for name in a.songs.split(","):
        folder = SONGS.get(name) or KEYS_SONGS[name]
        if not video_of(name, folder):
            print(f"{name}: no video, skipped")
            continue
        for engine in a.engines.split(","):
            print(f"{datetime.datetime.now():%H:%M:%S} {name} / {engine} ...", flush=True)
            rec = run_one(name, folder, engine, a.out, a.python, a.listener or None)
            rec["when"] = f"{datetime.datetime.now():%Y-%m-%d %H:%M}"
            recs = [r for r in recs if (r["song"], r["engine"]) != (name, engine)] + [rec]
            with open(path, "w", encoding="utf-8") as f:
                json.dump(recs, f, indent=1)
            print("   ", {k: rec.get(k) for k in ("exit", "bars", "bad_bars_after", "matched_pct", "score_only",
                                                  "misreads_fixed", "read_seconds", "seconds", "error")},
                  flush=True)
    print(table(recs))


if __name__ == "__main__":
    main()
