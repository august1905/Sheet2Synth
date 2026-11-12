"""sheet2synth: YouTube sheet-music video -> Synthesia MIDI + guitar tab."""
import argparse
import json
import os
import re
import sys
import time

import cv2
import numpy as np

from . import guitar, omr, prefix, score, video

CLEF_TH = 0.7


def fetch(src, work, want_audio=False, log=print):
    if os.path.exists(src):
        return src, (src if want_audio else None)
    import yt_dlp
    vid = os.path.join(work, "video.%(ext)s")
    fmt = ("bestvideo[height<=1080][vcodec^=avc1]/bestvideo[height<=1080][ext=mp4]/"
           "best[height<=1080][ext=mp4]/best")
    with yt_dlp.YoutubeDL({"format": fmt, "outtmpl": vid, "quiet": True,
                           "noprogress": True}) as y:
        info = y.extract_info(src, download=True)
        vpath = y.prepare_filename(info)
    apath = None
    if want_audio:
        with yt_dlp.YoutubeDL({"format": "bestaudio[ext=m4a]/bestaudio",
                               "outtmpl": os.path.join(work, "audio.%(ext)s"),
                               "quiet": True, "noprogress": True}) as y:
            info = y.extract_info(src, download=True)
            apath = y.prepare_filename(info)
    log(f"downloaded: {info.get('title', '')}")
    return vpath, apath


def parse_time_sig(s):
    if not s:
        return None
    a, b = s.split("/")
    return int(a), int(b)


def run(args, log=print):
    out = os.path.abspath(args.out)
    work = os.path.join(out, "work")
    cdir = os.path.join(work, "chunks")
    os.makedirs(cdir, exist_ok=True)
    t_start = time.time()

    vpath, apath = fetch(args.source, work, args.audio, log)

    segments, layout = video.extract(vpath, args.staves, args.step, args.start, args.end,
                                     args.keep_color, log)
    if not segments:
        raise SystemExit("No grand staff found in the video. Try --staves 1 or check the video.")
    chunks = video.make_chunks(segments, layout)
    S = video.CANON_S

    # 1. which chunks already start with a clef?
    for i, ch in enumerate(chunks):
        scores = [prefix.detect_clef(ch["img"], top, S)[1] for top in layout.tops]
        ch["has_clef"] = min(scores) >= CLEF_TH
        ch["path"] = os.path.join(cdir, f"chunk_{i + 1:04d}.png")
        cv2.imwrite(ch["path"], ch["img"])
    log(f"systems: {len(chunks)} ({sum(c['has_clef'] for c in chunks)} with clef)")

    fifths = prefix.parse_key(args.key) if args.key else None
    time_sig = parse_time_sig(args.time)
    clefs = (args.clefs.split(",") if args.clefs else ["treble", "bass"] + ["bass"] * 8)[:args.staves]

    # 2. OMR pass 1: chunks that carry their own clef/key
    odir = os.path.join(work, "omr")
    first = [c for c in chunks if c["has_clef"]]
    res = omr.run([c["path"] for c in first], odir, log) if first else {}
    for c in first:
        c["data"] = score.read_chunk(res.get(c["path"]) or [], args.staves)
        if c["data"]:
            if fifths is None and c["data"]["fifths"] is not None:
                fifths = c["data"]["fifths"]
            if time_sig is None and c["data"]["time"]:
                time_sig = c["data"]["time"]

    # 3. OMR pass 2: chunks without clef get clef + key + time drawn in
    rest = [c for c in chunks if not c["has_clef"]]
    if rest:
        if fifths is None:
            log("key unknown: assuming C major (use --key, e.g. --key Eb)")
            fifths = 0
        last_clefs = list(clefs)
        for c in chunks:
            if c["has_clef"] and c.get("data") and not args.clefs:
                lc = c["data"]["clefs_last"]
                last_clefs = [lc[k] or last_clefs[k] for k in range(args.staves)]
            if not c["has_clef"]:
                pre = prefix.build_prefix(layout.h, layout.tops, S, last_clefs, fifths,
                                          time_sig)
                img = np.hstack([pre, c["img"]])
                c["path"] = c["path"].replace(".png", "_p.png")
                cv2.imwrite(c["path"], img)
                c["clefs"] = list(last_clefs)
        res = omr.run([c["path"] for c in rest], odir, log)
        for c in rest:
            c["data"] = score.read_chunk(res.get(c["path"]) or [], args.staves)

    good = [c for c in chunks if c.get("data")]
    bad = len(chunks) - len(good)
    if bad:
        log(f"OMR failed on {bad} system(s); see {cdir}")
    if not good:
        raise SystemExit("OMR produced nothing.")

    # 4. stitch + outputs
    notes, meta, beats = score.stitch(good, time_sig, args.expand_repeats)
    if args.bpm:
        bpm = int(round(args.bpm))
    else:
        scrolling = any(float(sg.col_time.max() - sg.col_time.min()) > 3 * args.step
                        for sg in segments)
        bpm = (score.estimate_bpm_scroll(segments, sum(beats)) if scrolling else None) \
            or score.estimate_bpm(good, beats)
    score.apply_swing(notes, args.swing)
    mid = os.path.join(out, "synthesia.mid")
    score.write_midi(notes, mid, bpm, time_sig)
    try:
        score.write_musicxml(good, os.path.join(out, "score.musicxml"), args.staves, fifths,
                             time_sig, clefs, args.expand_repeats)
    except Exception as e:  # never block the MIDI on notation export
        log(f"musicxml export skipped: {e}")
    if not args.no_guitar:
        guitar.write_guitar(notes, meta, os.path.join(out, "guitar"), bpm, time_sig,
                            flats=(fifths or 0) <= 0)
    if args.audio and apath:
        from . import audio
        audio.transcribe(apath, os.path.join(out, "synthesia_from_audio.mid"),
                         split=args.split, log=log)
    info = {"bpm": bpm, "key_fifths": fifths, "time": time_sig, "measures": len(meta),
            "notes": len(notes), "systems": len(chunks), "failed_systems": bad,
            "seconds": round(time.time() - t_start)}
    with open(os.path.join(work, "info.json"), "w") as f:
        json.dump(info, f, indent=1)
    log(f"done: {mid}")
    return info


def build_parser():
    ap = argparse.ArgumentParser(
        prog="sheet2synth",
        description="YouTube sheet-music video -> Synthesia MIDI + guitar tab")
    ap.add_argument("source", help="YouTube URL or local video file")
    ap.add_argument("-o", "--out", default="sheet2synth_out")
    ap.add_argument("--key", help="key if the video cuts off the key signature, e.g. Eb, F#m, -3")
    ap.add_argument("--time", help="time signature, e.g. 4/4")
    ap.add_argument("--clefs", help="clefs per staff, e.g. treble,bass")
    ap.add_argument("--staves", type=int, default=2, help="staves per system (piano = 2)")
    ap.add_argument("--bpm", type=float, help="tempo (default: estimated from page turns)")
    ap.add_argument("--swing", type=float, default=0.0, help="swing eighths, e.g. 0.62")
    ap.add_argument("--step", type=float, default=0.5, help="seconds between sampled frames")
    ap.add_argument("--start", type=float, default=0.0, help="start time (s)")
    ap.add_argument("--end", type=float, default=None, help="end time (s)")
    ap.add_argument("--expand-repeats", action="store_true")
    ap.add_argument("--keep-color", action="store_true", help="don't remove coloured cursors")
    ap.add_argument("--no-guitar", action="store_true")
    ap.add_argument("--audio", action="store_true",
                    help="also transcribe the audio (needs piano_transcription_inference)")
    ap.add_argument("--split", type=int, default=60, help="hand split note for --audio (60 = C4)")
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        try:
            from . import gui
        except ImportError:
            build_parser().print_help()
            return
        gui.main()
        return
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
