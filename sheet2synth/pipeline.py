"""sheet2synth: sheet music -> Synthesia MIDI + guitar tab.

Sources: a YouTube link or video of scrolling / page-turning sheet music, or
sheet-music files (PDF, page images, MusicXML, MIDI) with an optional
performance recording (--recording). The sheet decides which notes are
played; the audio (the video's, or the recording) decides when, how long and
how loud (see align.py)."""
import argparse
import datetime
import glob
import json
import os
import re
import shutil
import sys
import time
from fractions import Fraction

import cv2
import numpy as np

from . import guitar, omr, omrfix, prefix, score, sheets, video
from .sheets import AUDIO_EXTS, IMAGE_EXTS, MIDI_EXTS, MUSICXML_EXTS, PDF_EXTS

CLEF_TH = 0.7
STAGES = ("download", "frames", "omr", "transcribe", "align", "write", "done")
VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg")
SHEET_EXTS = PDF_EXTS + IMAGE_EXTS + MUSICXML_EXTS + MIDI_EXTS
SHEET_KINDS = ("pdf", "image", "musicxml", "midi")
PAGE_KINDS = ("pdf", "image")
DEFAULT_BPM = 100        # grid tempo of a sheet file with no tempo mark and no --bpm
HANDS_MIDI = "input_hands.mid"   # work/: a MIDI source with hand tracks (its unaligned synthesia.mid)
URL_RE = re.compile(r"(?i)^([a-z][a-z0-9+.\-]*://|www\.|youtu\.be/|(m\.|music\.)?youtube\.com/)")


def source_kind(src):
    """"youtube" (any link), "video", "pdf", "image", "musicxml", "midi",
    "audio" or "unknown", by extension. "unknown" is handled as before (a
    local file is read as a video, anything else goes to yt-dlp)."""
    s = str(src or "").strip()
    if URL_RE.match(s):
        return "youtube"
    ext = os.path.splitext(s)[1].lower()
    for kind, exts in (("video", VIDEO_EXTS), ("pdf", PDF_EXTS), ("image", IMAGE_EXTS),
                       ("musicxml", MUSICXML_EXTS), ("midi", MIDI_EXTS), ("audio", AUDIO_EXTS)):
        if ext in exts:
            return kind
    return "unknown"


class Cancelled(Exception):
    """run()/realign() stopped because the cancel event was set."""


def _hooks(progress, cancel):
    def check():
        if cancel is not None and cancel.is_set():
            raise Cancelled("cancelled")

    def prog(stage, frac, detail="", final=False):
        if not final:  # once the outputs are being written, finish them
            check()
        if progress:
            progress(stage, float(min(1.0, max(0.0, frac))), detail)
    return prog, check


def fetch(src, work, log=print, prog=None, check=None):
    """Video (for the sheet) + audio (the timing truth). Returns
    (video_path, audio_path or None, title)."""
    from . import audio
    if not os.path.exists(src) and "://" not in src and (
            os.path.isabs(src) or os.path.splitext(src)[1].lower() in VIDEO_EXTS):
        raise FileNotFoundError(f"video file not found: {src}")
    if os.path.exists(src):
        old = [p for p in glob.glob(os.path.join(glob.escape(work), "audio.*"))
               if not p.endswith(".part")]
        apath = old[0] if old else audio.extract(src, os.path.join(work, "audio"))
        if prog:
            prog("download", 1.0)
        return src, apath, os.path.splitext(os.path.basename(src))[0]
    fmt = ("bestvideo[height<=1080][vcodec^=avc1]/bestvideo[height<=1080][ext=mp4]/"
           "best[height<=1080][ext=mp4]/best")
    seen = set()
    vpath, info = _ytdl(src, work, fmt, "video", "video", 0.0, 0.8, log, prog, check, seen)
    try:
        apath, _ = _ytdl(src, work, "bestaudio[ext=m4a]/bestaudio", "audio", "audio", 0.8, 1.0,
                         log, prog, check, seen)
    except Exception as e:
        if isinstance(e, Cancelled):
            raise
        log(f"audio download failed ({e}); the MIDI will not be aligned")
        apath = None
    log(f"downloaded: {info.get('title', '')}")
    return vpath, apath, info.get("title") or "Untitled"


def _ytdl(src, work, fmt, name, part, w0, w1, log, prog, check, seen=None):
    """yt-dlp download of `src` in format `fmt` to work/<name>.<ext>; progress
    in the "download" stage from w0 to w1. Returns (path, info)."""
    import yt_dlp
    seen = set() if seen is None else seen

    def hook(d):
        if check:
            check()
        tot = d.get("total_bytes") or d.get("total_bytes_estimate")
        if prog and tot and d.get("downloaded_bytes") is not None:
            prog("download", w0 + (w1 - w0) * d["downloaded_bytes"] / tot, part)

    class _Log:  # yt-dlp messages go to our log, not the console
        def debug(self, msg):
            pass

        info = debug

        def warning(self, msg):
            if msg not in seen:
                seen.add(msg)
                log(f"yt-dlp: {msg}")

        def error(self, msg):
            log(f"yt-dlp error: {msg}")

    opts = {"format": fmt, "outtmpl": os.path.join(work, name + ".%(ext)s"), "quiet": True,
            "noprogress": True, "progress_hooks": [hook], "logger": _Log(),
            # DASH m4a needs ffmpeg to "fix"; WebView2/Chromium and PyAV play it as is
            "fixup": "never"}
    if shutil.which("node"):  # YouTube's JS challenges (yt-dlp-ejs); deno is the default
        opts["js_runtimes"] = {"node": {}}
    try:
        with yt_dlp.YoutubeDL(opts) as y:
            info = y.extract_info(src, download=True)
            return y.prepare_filename(info), info
    except yt_dlp.utils.DownloadError:
        if check:
            check()
        raise


def _audio_files(work):
    return [p for p in glob.glob(os.path.join(glob.escape(work), "audio.*"))
            if not p.endswith((".part", ".ytdl"))]


def fetch_recording(src, work, log=print, prog=None, check=None):
    """The performance recording that times a sheet-file conversion -> work/
    audio.<ext>: a YouTube link (audio only), a video file (its audio track) or
    an audio file (copied as is). Returns the path. A second run into the same
    folder with the same recording reuses it (and its cached transcription)."""
    from . import audio
    src = str(src).strip()
    marker = os.path.join(work, "recording.json")
    have = _audio_files(work)
    try:
        with open(marker, encoding="utf-8") as f:
            same = json.load(f).get("source") == src
    except (OSError, ValueError, AttributeError):
        same = False
    if same and have:
        log(f"recording: {os.path.basename(have[0])} (already fetched)")
        if prog:
            prog("download", 1.0)
        return have[0]
    for p in have + [os.path.join(work, "transcription.npz")]:   # another recording's
        try:
            os.remove(p)
        except OSError:
            pass
    kind = source_kind(src)
    if os.path.isfile(src):
        import av
        try:
            with av.open(src) as f:
                has_audio = bool(f.streams.audio)
        except Exception as e:  # noqa: BLE001  (av.error.*: not a media file)
            raise ValueError(f"cannot read the recording {os.path.basename(src)} ({e})") from None
        if not has_audio:
            raise ValueError(f"the recording has no audio track: {src}")
        if kind == "audio":
            apath = os.path.join(work, "audio" + os.path.splitext(src)[1].lower())
            shutil.copyfile(src, apath)
        else:  # a video: its audio track (remuxed, no re-encode)
            apath = audio.extract(src, os.path.join(work, "audio"))
    elif kind == "youtube":
        apath, info = _ytdl(src, work, "bestaudio[ext=m4a]/bestaudio", "audio", "recording",
                            0.0, 1.0, log, prog, check)
        log(f"recording downloaded: {info.get('title', '')}")
    else:
        raise FileNotFoundError(f"recording not found: {src}")
    if not apath or not os.path.isfile(apath):
        raise ValueError(f"no audio could be taken from the recording {src}")
    with open(marker, "w", encoding="utf-8") as f:
        json.dump({"source": src}, f, ensure_ascii=False)
    log(f"recording: {src} -> work/{os.path.basename(apath)}")
    if prog:
        prog("download", 1.0)
    return apath


def parse_time_sig(s):
    if not s:
        return None
    a, b = s.split("/")
    return int(a), int(b)


def _time_arg(s):
    """--time is checked up front, not after the download and frame scan."""
    try:
        a, b = parse_time_sig(s)
    except ValueError:
        a = b = 0
    if not (1 <= a <= 32 and b in (1, 2, 4, 8, 16, 32)):
        raise argparse.ArgumentTypeError(f"time signature must look like 4/4 or 6/8, not {s!r}")
    return s


def _key_arg(s):
    try:
        n = prefix.parse_key(s)
    except (ValueError, IndexError):
        n = None
    if n is None or not -7 <= n <= 7:
        raise argparse.ArgumentTypeError(f"unknown key {s!r} (e.g. Eb, F#m, -3)")
    return s


def _inputs(args):
    """Check the sources up front (before any folder is made). Returns
    (kind, files, recording): files = [source] + more for sheet pages."""
    kind = source_kind(args.source)
    more = [str(m) for m in (getattr(args, "more", None) or [])]
    rec = str(getattr(args, "recording", None) or "").strip() or None
    if kind == "audio":
        raise ValueError("an audio file needs sheet music: use it as --recording "
                         "(e.g. sheet2synth score.pdf --recording performance.mp3)")
    if more and kind not in PAGE_KINDS:
        raise ValueError("more files after the source are only for sheet pages (PDF or images), "
                         f"not for a {kind if kind != 'unknown' else 'video'} source")
    for m in more:
        if source_kind(m) not in PAGE_KINDS:
            raise ValueError(f"not a PDF or an image page: {m}")
    if rec and kind not in SHEET_KINDS:
        raise ValueError("--recording goes with sheet-music files (PDF, images, MusicXML, MIDI); "
                         "a video is timed by its own audio")
    if rec and source_kind(rec) in SHEET_KINDS:
        raise ValueError(f"--recording must be a YouTube link, a video or an audio file, not {rec}")
    files = [args.source] + more
    if kind in SHEET_KINDS:
        for p in files:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"sheet file not found: {p}")
    return kind, files, rec


def run(args, log=print, progress=None, cancel=None):
    """Full conversion. Returns the song.json dict."""
    prog, check = _hooks(progress, cancel)
    kind, files, rec = _inputs(args)
    out = os.path.abspath(args.out)
    work = os.path.join(out, "work")
    cdir = os.path.join(work, "chunks")
    os.makedirs(work if kind in ("musicxml", "midi") else cdir, exist_ok=True)
    t_start = time.time()
    if kind in SHEET_KINDS:
        return _run_sheet(args, kind, files, rec, out, work, cdir, log, prog, check, t_start)

    prog("download", 0.0)
    vpath, apath, title = fetch(args.source, work, log, prog, check)
    title = args.title or title

    prog("frames", 0.0)
    segments, layout = video.extract(vpath, args.staves, args.step, args.start, args.end,
                                     args.keep_color, log,
                                     progress=lambda f: prog("frames", f), check=check)
    if not segments:
        raise SystemExit("No grand staff found in the video. Try --staves 1 or check the video.")
    chunks = video.make_chunks(segments, layout)
    S = video.CANON_S

    # 1. which chunks already start with a clef?
    for i, ch in enumerate(chunks):
        vis = ch.get("visible") or [True] * len(layout.tops)   # a staff cut off by the frame edge
        tops = ch.get("tops") or layout.tops                   # (a system at its own staff gap)
        scores = [prefix.detect_clef(ch["img"], top, S)[1] for top, v in zip(tops, vis) if v]
        ch["has_clef"] = min(scores) >= CLEF_TH
        ch["path"] = os.path.join(cdir, f"chunk_{i + 1:04d}.png")
        video.imwrite(ch["path"], ch["img"])
    log(f"systems: {len(chunks)} ({sum(c['has_clef'] for c in chunks)} with clef)")
    _thumb(vpath, chunks, os.path.join(work, "thumb.jpg"))

    r = _omr_and_stitch(chunks, layout, args, work, cdir, log, prog, check)
    r = _hear_readings(r, args, work, apath, log, prog, check, video=True)
    good, notes, meta, beats = r["good"], r["notes"], r["meta"], r["beats"]
    fifths, time_sig, clefs = r["fifths"], r["time_sig"], r["clefs"]
    if args.bpm:
        bpm = int(round(args.bpm))
    else:
        scrolling = any(float(sg.col_time.max() - sg.col_time.min()) > 3 * args.step
                        for sg in segments)
        bpm = (score.estimate_bpm_scroll(segments, sum(beats)) if scrolling else None) \
            or score.estimate_bpm(good, beats)
    anchors = _anchors(good, meta)
    info = {"bpm": bpm, "key_fifths": fifths, "time": time_sig, "measures": len(meta),
            "notes": len(notes), "systems": len(chunks), "failed_systems": r["bad"]}
    return _finish(args, out, work, title, kind, notes, meta, fifths, time_sig, bpm, anchors,
                   lambda p: score.write_musicxml(good, p, args.staves, fifths, time_sig, clefs,
                                                  args.expand_repeats),
                   apath, info, log, prog, check, t_start, extra=_heard_extra(r))


def _anchors(good, meta):
    """(beat, display time) of each system's first bar: the video's own timing."""
    return sorted({(round(meta[mi]["start"], 4), round(float(good[m["chunk"]]["t"]), 3))
                   for mi, m in enumerate(meta)
                   if mi == 0 or meta[mi - 1]["chunk"] != m["chunk"]})


def _heard_extra(r):
    return {"readings_heard": r["heard"]} if r.get("heard") is not None else {}


def _omr_and_stitch(chunks, layout, args, work, cdir, log, prog, check):
    """OMR the chunk images (the engine --engine picks; a chunk without its
    own clef is read with clef/key/time drawn in front) and stitch their bars."""
    fifths = prefix.parse_key(args.key) if args.key else None
    time_sig = parse_time_sig(args.time)
    clefs = (args.clefs.split(",") if args.clefs else ["treble", "bass"] + ["bass"] * 8)[:args.staves]

    odir = os.path.join(work, "omr")
    prog("omr", 0.0)
    engine = omr.resolve_engine(getattr(args, "engine", None), log)
    if engine in ("reader", "both"):
        read, fifths, time_sig = _reader_pass(chunks, layout, args, odir, fifths, time_sig, clefs,
                                              log, prog, check, engine)
    else:
        read, fifths, time_sig = _audiveris_passes(chunks, layout, args, odir, fifths, time_sig,
                                                   clefs, log, prog, check)
    return _check_and_stitch(chunks, read, args, odir, cdir, fifths, time_sig, clefs, engine,
                             log, prog, check)


def _clef_word(c):
    """A clef of the reader's state, (sign, line, octave), as prefix names it."""
    return "bass" if c and str(c[0]).upper() == "F" else "treble"


_CLEF_STATE = {"treble": ("G", 2, 0), "bass": ("F", 4, 0)}


def _reader_pass(chunks, layout, args, odir, fifths, time_sig, clefs, log, prog, check,
                 engine="reader"):
    """The homemade reader on every chunk in order, carrying clefs, key,
    time, ties and ottava lines from one system to the next. It reads each
    chunk as it is: a chunk without its own clef takes the clef, key and
    time carried in. (A clef + key + time drawn in front, as for Audiveris,
    stands before the system's own when the clef check misses a clef in a
    font it does not know -- Hiromi's "Delusion": every system then read
    two key and time signatures.) Engine "both" (or Audiveris installed and
    a whole page to read): Audiveris reads the whole pages (the reader reads
    one system at a time) and the systems the reader could not read, with
    the prefix drawn in."""
    S = video.CANON_S
    has_aud = omr.find_audiveris() is not None
    st = {}
    if fifths is not None:
        st["fifths"] = fifths
    if time_sig:
        st["time"] = list(time_sig)
    last = [list(_CLEF_STATE.get(c, ("G", 2, 0))) for c in clefs]   # per staff of the system
    read, n_staves = {}, len(clefs)
    for i, c in enumerate(chunks):
        check()
        vis = c.get("visible") or [True] * n_staves
        if len(vis) != n_staves:
            vis = [True] * n_staves
        st["clefs"] = [last[k] for k in range(n_staves) if vis[k]]
        if not all(vis):   # staff-indexed carries don't map onto a cut system
            st.pop("ties", None)
            st.pop("ottava", None)
        page_to_aud = bool(c.get("whole_page")) and has_aud
        res = {} if page_to_aud else omr.read([c["path"]], odir, log, check=check, state=st)
        if page_to_aud or (engine == "both" and not res.get(c["path"])):
            if not page_to_aud:
                log(f"reader: {os.path.basename(c['path'])} not read; Audiveris reads it")
            if not c["has_clef"] and layout is not None:
                cl = [_clef_word(x) for x in st["clefs"]]
                tops = c.get("tops") or layout.tops
                pre = prefix.build_prefix(c["img"].shape[0], [x for x, v in zip(tops, vis) if v], S, cl,
                                          st.get("fifths") or 0,
                                          tuple(st["time"]) if st.get("time") else None)
                c["path"] = c["path"].replace(".png", "_p.png")
                video.imwrite(c["path"], np.hstack([pre, c["img"]]))
                c["clefs"] = cl
            res = omr.run([c["path"]], odir, log, check=check)
        read.update(res)
        new = iter(st.get("clefs") or [])
        for k in range(n_staves):
            if vis[k]:
                got = next(new, None)
                if got and not args.clefs:   # --clefs: the clefs drawn in stay the given ones
                    last[k] = list(got)
        if not all(vis):
            st.pop("ties", None)
            st.pop("ottava", None)
        c["data"] = _read(c, res, args.staves)
        if c["data"]:
            if fifths is None and c["data"]["fifths"] is not None:
                fifths = c["data"]["fifths"]
            if time_sig is None and c["data"]["time"]:
                time_sig = c["data"]["time"]
        prog("omr", 0.9 * (i + 1) / max(1, len(chunks)))
    if fifths is None:
        log("key unknown: assuming C major (use --key, e.g. --key Eb)")
        fifths = 0
    return read, fifths, time_sig


def _audiveris_passes(chunks, layout, args, odir, fifths, time_sig, clefs, log, prog, check):
    """Audiveris: pass 1 reads the chunks that carry their own clef/key,
    pass 2 the others with clef + key + time drawn in front."""
    S = video.CANON_S
    first = [c for c in chunks if c["has_clef"]]
    rest = [c for c in chunks if not c["has_clef"]]
    n_all = max(1, len(chunks))
    res = omr.run([c["path"] for c in first], odir, log, check=check,
                  progress=lambda d, n: prog("omr", 0.9 * d / n_all)) if first else {}
    read = dict(res)
    for c in first:
        c["data"] = _read(c, res, args.staves)
        if c["data"]:
            if fifths is None and c["data"]["fifths"] is not None:
                fifths = c["data"]["fifths"]
            if time_sig is None and c["data"]["time"]:
                time_sig = c["data"]["time"]

    # 3. OMR pass 2: chunks without clef get clef + key + time drawn in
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
                vis = c.get("visible") or [True] * len(layout.tops)
                tops = c.get("tops") or layout.tops
                pre = prefix.build_prefix(c["img"].shape[0], [x for x, v in zip(tops, vis) if v], S,
                                          [x for x, v in zip(last_clefs, vis) if v], fifths, time_sig)
                img = np.hstack([pre, c["img"]])
                c["path"] = c["path"].replace(".png", "_p.png")
                video.imwrite(c["path"], img)
                c["clefs"] = list(last_clefs)
        res = omr.run([c["path"] for c in rest], odir, log, check=check,
                      progress=lambda d, n: prog("omr", 0.9 * (len(first) + d) / n_all))
        read.update(res)
        for c in rest:
            c["data"] = _read(c, res, args.staves)
    return read, fifths, time_sig


def _check_and_stitch(chunks, read, args, odir, cdir, fifths, time_sig, clefs, engine, log, prog,
                      check):
    """Drop failed and recaptured systems, run the sheet check, stitch."""
    good = [c for c in chunks if c.get("data")]
    bad = len(chunks) - len(good)
    if bad:
        log(f"OMR failed on {bad} system(s); see {cdir}")
    if not good:
        raise SystemExit("OMR produced nothing.")
    good = drop_recaptures(good, log)

    # 4. stitch + notation outputs (grid timing)
    read_ts = time_sig is not None
    if not read_ts:
        time_sig = score.infer_time_sig(good)
        if time_sig:
            log(f"time signature not read: {time_sig[0]}/{time_sig[1]} from the bar lengths "
                "(use --time to set it)")
    notes, meta, beats = _check_conf_stitch(good, read, args, odir, time_sig, read_ts, engine, log,
                                            prog, check)
    bpm_read = next((c["data"]["bpm"] for c in good if c["data"].get("bpm")), None)
    return {"good": good, "bad": bad, "notes": notes, "meta": meta, "beats": beats,
            "fifths": fifths, "time_sig": time_sig, "clefs": clefs, "bpm_read": bpm_read,
            "read": read, "odir": odir, "engine": engine, "read_ts": read_ts}


def _check_conf_stitch(good, read, args, odir, time_sig, read_ts, engine, log, prog, check):
    """The sheet check, the reader's pitch confidence, the stitch."""
    if time_sig:
        check_bars(good, read, time_sig, odir, args.staves, log, check,
                   lambda f, detail: prog("omr", 0.9 + 0.1 * f, detail), engine=engine)
    if engine != "audiveris":
        attach_confidence(good, read)
    return score.stitch(good, time_sig, args.expand_repeats, pad_short=read_ts)


def _transcription(work, apath, log, prog, check, listener=None):
    """The recording's notes: work/transcription.npz if this listener made it,
    else transcribed (and saved there)."""
    from . import audio
    cache = os.path.join(work, "transcription.npz")
    prog("transcribe", 0.0)
    if os.path.exists(cache) and audio.cached_listener(cache) == audio.listener_tag(listener):
        tr = audio.load_cached(cache)
        log(f"transcription: cached ({len(tr['notes'])} notes)")
    else:
        tr = audio.transcribe(apath, log, progress=lambda f: prog("transcribe", f),
                              check=check, listener=listener)
        audio.save(tr, cache)
    return tr


def _hear_readings(r, args, work, apath, log, prog, check, video=True):
    """Bars the homemade reader was unsure of, that don't add up or that the
    recording plays elsewhere than written, read the way the recording
    plays them, among the other readings the reader wrote (see readings.py):
    a first alignment of the reader's choices, the readings scored against
    the recording, the chosen ones spliced in and the systems checked and
    stitched again. Returns r updated (r["heard"]: bars read again), or r as
    it was (no reader, no recording, --no-align, nothing clearly better)."""
    from . import align, readings
    if r.get("engine") not in ("reader", "both") or not apath or args.no_align or not r["meta"]:
        return r
    good, read = r["good"], r["read"]
    try:
        tr = _transcription(work, apath, log, prog, check, getattr(args, "listener", None))
        if not tr["notes"]:
            return r
        kw = {"timing": getattr(args, "timing", "sheet"), "time_sig": r["time_sig"]}
        quiet = []
        if video:
            res = align.align(r["notes"], r["meta"], tr, _anchors(good, r["meta"]), args.split,
                              quiet.append, check, **kw)
        else:
            res = _align_free(r["notes"], r["meta"], tr, args.split, quiet.append, check, **kw)
        chosen, evals = readings.choose(good, read, r["meta"], res, tr, log,
                                        out_json=os.path.join(r["odir"], "readings.json"))
    except (Cancelled, KeyboardInterrupt):
        raise
    except Exception as e:  # noqa: BLE001  (the reader's choices stand)
        log(f"recording: other readings not checked ({type(e).__name__}: {e})")
        return r
    n = readings.apply(good, read, chosen) if chosen else 0

    doubtful = sum(1 for e in evals if e["why"])

    def said(k):
        log(f"recording: {k} of {doubtful} doubtful bar(s) read the way the recording plays them; "
            f"{sum(c.get('n_bad', 0) for c in good)} bar(s) don't add up")
    if not n:
        said(0)
        return dict(r, heard=0)
    # every system as read (the sheet check starts from the readings, as the first time)
    for ci, c in enumerate(good):
        if ci in chosen or c.get("omr_fixed"):
            data = _read(c, read, args.staves)
            if data:
                c["data"] = data
                c.pop("omr_fixed", None)
    notes, meta, beats = _check_conf_stitch(good, read, args, r["odir"], r["time_sig"], r["read_ts"],
                                            r["engine"], log, prog, check)
    said(n)
    return dict(r, notes=notes, meta=meta, beats=beats, heard=n)


def check_bars(good, read, time_sig, odir, n_staves, log=print, check=None, progress=None,
               engine="audiveris"):
    """Every bar the OMR read is checked against the meter of its section;
    systems with bars that don't add up are fixed (omrfix) and read again
    (by Audiveris, with other settings; engine "reader": not read again).
    progress(fraction, detail) while they are read again."""
    ts_len = 4.0 * time_sig[0] / time_sig[1]
    all_meas = score.bars_with_meters(good)
    if not all_meas:
        return
    per = {}
    for m, L in zip(all_meas, score.bar_nominals(all_meas, ts_len)):
        per.setdefault(m["chunk"], {})[m.get("index", len(per.get(m["chunk"], {})))] = L
    items, lengths = [], {}
    for ci, c in enumerate(good):
        paths = read.get(c["path"]) or []
        if len(paths) == 1 and per.get(ci):
            # one length per bar of the MusicXML (an empty bar, left out of the
            # stitch: the system's most common one)
            ls = list(per[ci].values())
            common = max(set(ls), key=ls.count)
            items.append((c["path"], paths[0]))
            lengths[c["path"]] = [per[ci].get(i, common) for i in range(max(per[ci]) + 1)]
    if not items:
        return
    # a short first bar (pickup) and a short last bar are written that way
    protect = {items[0][0]: {0}}
    protect.setdefault(items[-1][0], set()).add(-1)

    def run_omr(images, out, scale, switches, done=None):
        return omr.run(images, out, log=lambda *a: None, check=check, scale=scale, switches=switches,
                       batch=10, progress=done)

    bad = {}
    fixed = omrfix.improve(items, lengths, odir, run_omr, log, check, protect, progress,
                           variants=() if engine == "reader" else omrfix.VARIANTS, bad=bad)
    for c in good:
        # bars that don't add up, by their place in the reading (where the check
        # joined bars, the reading's bars are not the check's: only counted)
        b, renumbered = bad.get(c["path"], ((), False))
        c["n_bad"], c["same_bars"] = len(b), not renumbered
        c["bad_bars"] = set() if renumbered else set(b)
        if c["path"] in fixed:
            data = _read(c, {c["path"]: [fixed[c["path"]]]}, n_staves)
            if data:
                c["data"] = data
                c["omr_fixed"] = True


def attach_confidence(good, read):
    """Each note the homemade reader read gets its pitch confidence ("pconf"
    in the .reader.json beside its MusicXML), for the alignment: the
    recording may change the pitch only of a note the reader is unsure of. A system the
    sheet check changed keeps it only where its bars are still the reader's
    (same count) and the note is the one the reader read (same onset and
    pitch). Returns the number of notes with a pitch confidence."""
    n = 0
    for c in good:
        paths = read.get(c["path"]) or []
        rep = os.path.splitext(paths[0])[0] + ".reader.json" if len(paths) == 1 else None
        if not rep or not os.path.exists(rep):
            continue
        try:
            with open(rep, encoding="utf-8") as f:
                rm = json.load(f)["measures"]
        except (OSError, ValueError, KeyError):
            continue
        ms = c["data"]["measures"]
        if c.get("omr_fixed") and len(ms) != len(rm):
            continue
        for m in ms:
            i = m.get("index", -1)
            if not 0 <= i < len(rm):
                continue
            conf = {}
            for x in rm[i].get("notes") or []:
                if x.get("grace") or x.get("pconf") is None:
                    continue
                try:
                    k = (round(float(Fraction(x["onset"])), 3), int(x["midi"]))
                except (ValueError, KeyError, ZeroDivisionError):
                    continue
                conf[k] = max(conf.get(k, 0.0), float(x["pconf"]))
            m["pconf"] = conf
            n += len(conf)
    return n


def _finish(args, out, work, title, kind, notes, meta, fifths, time_sig, bpm, anchors,
            write_score, apath, info, log, prog, check, t_start, tempos=None, extra=None):
    """Notation outputs on the grid (quantized MIDI, score.musicxml, guitar),
    work/score_notes.json, then the audio alignment and synthesia.mid."""
    score.apply_swing(notes, args.swing)
    score.write_midi(notes, os.path.join(out, "synthesia_quantized.mid"), bpm, time_sig,
                     tempos=tempos)
    try:
        write_score(os.path.join(out, "score.musicxml"))
    except Exception as e:  # never block the MIDI on notation export
        log(f"musicxml export skipped: {e}")
    if not args.no_guitar:
        guitar.write_guitar(notes, meta, os.path.join(out, "guitar"), bpm, time_sig,
                            flats=(fifths or 0) <= 0)
    sn = {"schema": 1, "title": title, "source": args.source, "bpm": bpm,
          "key_fifths": fifths, "time": list(time_sig) if time_sig else None,
          "split": args.split, "timing": getattr(args, "timing", "sheet"), "notes": notes,
          "listener": getattr(args, "listener", None), "learn": getattr(args, "learn", None),
          "measures": [{"start": m["start"], "len": m["len"], "chunk": m["chunk"],
                        "nominal": m.get("nominal")} for m in meta],
          "anchors": anchors, "source_kind": kind}
    if tempos:
        sn["tempos"] = [list(t) for t in tempos]
    sn.update(extra or {})
    with open(os.path.join(work, "score_notes.json"), "w") as f:
        json.dump(sn, f)
    prog("omr", 1.0)

    info = dict(info, source_kind=kind, **{k: sn[k] for k in ("pages",) if k in sn})
    song = _align_and_write(out, sn, apath, None if args.no_align else "auto", log, prog,
                            check, created=None, info=info, t_start=t_start)
    return song


# ---------------------------------------------------------------- sheet files
def _run_sheet(args, kind, files, rec, out, work, cdir, log, prog, check, t_start):
    """PDF / images (OMR), MusicXML or MIDI, timed by --recording if given."""
    prog("download", 0.0)
    apath = fetch_recording(rec, work, log, prog, check) if rec else None
    prog("download", 1.0)
    extra = {}
    if rec:
        extra["recording"] = rec if source_kind(rec) == "youtube" or not os.path.exists(rec) \
            else os.path.abspath(rec)
    if len(files) > 1:
        extra["more"] = [os.path.abspath(p) for p in files[1:]]
    if args.no_align and apath:
        log("--no-align: the recording is kept but not used for timing")
    if kind in PAGE_KINDS:
        return _run_pages(args, kind, files, out, work, cdir, apath, extra, log, prog, check, t_start)
    return _run_score_file(args, kind, files[0], out, work, apath, extra, log, prog, check, t_start)


def _sheet_bpm(args_bpm, score_bpm, default=DEFAULT_BPM):
    """Grid tempo of a sheet file: --bpm, else the score's own tempo, else the default."""
    if args_bpm:
        return int(round(args_bpm)), "--bpm"
    if score_bpm:
        return int(round(score_bpm)), "the score's tempo mark"
    return default, "default: the score has no tempo mark (set one with --bpm)"


def _run_pages(args, kind, files, out, work, cdir, apath, extra, log, prog, check, t_start):
    prog("frames", 0.0)
    n_pages = sheets.count_pages(files)
    chunks, pi = [], -1
    for pi, src in enumerate(sheets.iter_pages(files, check)):
        check()
        pg = sheets.prepare_page(src, args.staves)
        if pi == 0:
            try:
                video.imwrite(os.path.join(work, "thumb.jpg"), sheets.page_thumbnail(pg.img),
                              [cv2.IMWRITE_JPEG_QUALITY, 85])
            except Exception:  # noqa: BLE001
                pass
        crops = pg.crops()
        geo = (f"interline {pg.interline:.1f} px, scaled x{pg.scale:.2f}" if pg.interline
               else "no staff size found") + (f", skew {pg.angle:+.2f} deg" if pg.angle else "")
        whole = not crops
        if whole:   # Audiveris looks for the systems itself
            crops = [pg.img]
            log(f"{src.label}: " + (f"{len(pg.staves)} staves but no {args.staves}-staff systems"
                                    if pg.staves else "no staves found")
                + f" ({geo}); the whole page goes to the OMR")
        else:
            left = len(pg.staves) - sum(len(s) for s in pg.systems)
            log(f"{src.label}: {len(crops)} systems ({geo})"
                + (f", {left} staves outside a system skipped" if left > 0 else ""))
        for crop in crops:
            path = os.path.join(cdir, f"chunk_{len(chunks) + 1:04d}.png")
            video.imwrite(path, crop)
            chunks.append({"img": None, "t": 0.0, "page": pi + 1, "has_clef": True, "path": path,
                           "whole_page": whole})
        prog("frames", (pi + 1) / max(1, n_pages))
    if not chunks:
        raise ValueError("the sheet files have no pages")
    n_pages = max(n_pages, pi + 1)
    log(f"pages: {n_pages}, systems: {len(chunks)}")

    r = _omr_and_stitch(chunks, None, args, work, cdir, log, prog, check)
    r = _hear_readings(r, args, work, apath, log, prog, check, video=False)
    good, notes, meta = r["good"], r["notes"], r["meta"]
    fifths, time_sig, clefs = r["fifths"], r["time_sig"], r["clefs"]
    bpm, how = _sheet_bpm(args.bpm, r["bpm_read"])
    log(f"tempo: {bpm} bpm ({how})")
    title = args.title or os.path.splitext(os.path.basename(files[0]))[0]
    extra = dict(extra, pages=n_pages, **_heard_extra(r))
    info = {"bpm": bpm, "key_fifths": fifths, "time": time_sig, "measures": len(meta),
            "notes": len(notes), "systems": len(chunks), "failed_systems": r["bad"]}
    return _finish(args, out, work, title, kind, notes, meta, fifths, time_sig, bpm, [],
                   lambda p: score.write_musicxml(good, p, args.staves, fifths, time_sig, clefs,
                                                  args.expand_repeats),
                   apath, info, log, prog, check, t_start, extra=extra)


def _run_score_file(args, kind, path, out, work, apath, extra, log, prog, check, t_start):
    """MusicXML / MIDI: the notes are read, not recognized (no OMR)."""
    prog("frames", 1.0)
    prog("omr", 0.0, "reading the score")
    name = os.path.basename(path)
    if kind == "musicxml":
        d = sheets.read_musicxml(path, args.split, args.expand_repeats, log)
    else:
        d = sheets.read_midi(path, args.split, parse_time_sig(args.time))
        if args.expand_repeats:
            log("--expand-repeats: a MIDI file has no repeat signs; played as written")
    check()
    notes, meta = d["notes"], d["measures"]
    if not notes:
        raise ValueError(f"no notes in {name}")
    fifths = prefix.parse_key(args.key) if args.key else d["key_fifths"]
    time_sig = tuple(d["time"]) if d["time"] else parse_time_sig(args.time)
    title = args.title or d.get("title") or os.path.splitext(name)[0]
    log(f"{name}: {len(notes)} notes, {len(meta)} measures, key {fifths}, time "
        f"{'%d/%d' % time_sig if time_sig else '?'}; hands: {d['hands']}")
    tempos = d["tempos"]
    if args.bpm:
        bpm, how = _sheet_bpm(args.bpm, None)
        tempos = None
    elif kind == "midi":
        bpm, how = int(round(d["bpm"])), "the MIDI file's tempo"
    else:
        bpm, how = _sheet_bpm(None, tempos[0][1] if tempos else None)
    if tempos and len(tempos) > 1:
        how += f", {len(tempos)} tempo changes kept in synthesia_quantized.mid"
    log(f"tempo: {bpm} bpm ({how})")
    if kind == "midi":   # the unaligned synthesia.mid: the input itself, with hand tracks
        sheets.write_hands_midi(d, os.path.join(work, HANDS_MIDI))
        write_score = lambda p: sheets.midi_to_musicxml(  # noqa: E731
            os.path.join(out, "synthesia_quantized.mid"), p, fifths)
    else:
        write_score = lambda p: sheets.copy_musicxml(path, p)  # noqa: E731
    info = {"bpm": bpm, "key_fifths": fifths, "time": time_sig, "measures": len(meta),
            "notes": len(notes), "systems": 0, "failed_systems": 0}
    return _finish(args, out, work, title, kind, notes, meta, fifths, time_sig, bpm, [],
                   write_score, apath, info, log, prog, check, t_start,
                   tempos=tempos if tempos and len(tempos) > 1 else None, extra=extra)


def _system_sig(data):
    """What a system says, bar by bar: (onset, pitches) of every staff."""
    out = []
    for m in data.get("measures") or []:
        bar = []
        for st in m.get("staves") or []:
            if st:
                bar.append(tuple((round(float(e[0]), 3), tuple(sorted(e[2]))) for e in st.get("events") or []))
            else:
                bar.append(None)
        out.append((round(float(m.get("len") or 0), 3), tuple(bar)))
    return out


def _same_bar(x, y):
    """Same bar read twice: OMR of two captures of one image differs a little
    (a rhythm value, one note), so compare the pitches it holds."""
    if x == y:
        return True
    from collections import Counter
    px = Counter(p for st in x[1] if st for e in st for p in e[1])
    py = Counter(p for st in y[1] if st for e in st for p in e[1])
    if not px and not py:
        return True
    inter, union = sum((px & py).values()), sum((px | py).values())
    return union > 0 and inter / union >= 0.75


def _same_system(a, b, min_share=0.66):
    if not a or len(a) != len(b):
        return False
    return sum(_same_bar(x, y) for x, y in zip(a, b)) >= min_share * len(a)


def drop_recaptures(chunks, log=print):
    """A run of systems read again right after itself, sooner than its music
    can be played, is the same page captured twice (a page turn the image
    comparison missed), not a repeat: drop the second copy. Regression
    (Skating: a page of 12 bars was captured at 90 s and again at 94-95 s; the
    performance plays it once, and the alignment crushed 19 bars into 8 s at
    446 BPM). A repeat the video shows by turning back comes after the music was
    played and is kept."""
    ts = [c.get("t") for c in chunks]
    if len(chunks) < 2 or any(t is None for t in ts):
        return chunks
    sig = [_system_sig(c["data"]) for c in chunks]
    beats = [sum(float(m.get("len") or 0) for m in c["data"].get("measures") or []) for c in chunks]
    span, total = float(ts[-1]) - float(ts[0]), sum(beats[:-1])
    if span <= 0 or total <= 0:
        return chunks       # no display times (sheet files): nothing to tell
    spb = span / total      # the video's average seconds per beat
    drop, j = set(), 1
    while j < len(chunks):
        hit = 0
        for L in range(min(j, len(chunks) - j, 4), 0, -1):   # run [j-L, j) shown again as [j, j+L)
            if all(_same_system(sig[j - L + k], sig[j + k]) for k in range(L)):
                played, dt = sum(beats[j - L:j]) * spb, float(ts[j]) - float(ts[j - L])
                # dt > 0.5 s: shown at another moment (identical systems on one page,
                # a written-out repeat, are shown together: dt = 0, and kept)
                if 0.5 < dt < 0.6 * played:
                    hit = L
                break
        if hit:
            drop.update(range(j, j + hit))
            log(f"system(s) {j + 1}-{j + hit} are the previous {hit} again, {float(ts[j]) - float(ts[j - hit]):.1f} s "
                f"later (their music takes ~{sum(beats[j - hit:j]) * spb:.0f} s): the same page captured twice, dropped")
            j += hit
        else:
            j += 1
    return [c for k, c in enumerate(chunks) if k not in drop]


def _read(c, res, n_staves):
    """OMR result of a chunk; a system cut off by the frame edge was read as one
    staff, which goes in its own place (bass only -> left hand)."""
    vis = c.get("visible")
    data = score.read_chunk(res.get(c["path"]) or [], sum(vis) if vis else n_staves)
    if data and vis:
        for m in data["measures"]:
            it = iter(m["staves"])
            m["staves"] = [next(it, None) if v else None for v in vis]
        for k in ("clefs_first", "clefs_last"):
            it = iter(data[k])
            data[k] = [next(it, None) if v else None for v in vis]
    return data


def realign(out_dir, log=print, progress=None, cancel=None):
    """Re-run transcription (if not cached) + alignment + outputs from
    work/score_notes.json, skipping download and OMR. Returns song.json."""
    prog, check = _hooks(progress, cancel)
    out = os.path.abspath(out_dir)
    work = os.path.join(out, "work")
    if not os.path.isfile(os.path.join(work, "score_notes.json")):
        raise FileNotFoundError(f"not a Sheet2Synth song folder (no work/score_notes.json): {out}")
    with open(os.path.join(work, "score_notes.json")) as f:
        sn = json.load(f)
    aud = [p for p in glob.glob(os.path.join(glob.escape(work), "audio.*"))  # "[Score]" titles
           if not p.endswith((".part", ".ytdl"))]
    if not aud:
        raise RuntimeError(f"no audio in {work}")
    old = {}
    try:
        with open(os.path.join(out, "song.json"), encoding="utf-8") as f:
            old = json.load(f)
    except (OSError, ValueError):
        pass
    try:
        with open(os.path.join(work, "info.json")) as f:
            info = json.load(f)
    except (OSError, ValueError):
        info = {}
    return _align_and_write(out, sn, aud[0], "auto", log, prog, check,
                            created=old.get("created"), info=info, t_start=time.time())


def _align_and_write(out, sn, apath, mode, log, prog, check, created, info, t_start):
    from . import align, audio
    work = os.path.join(out, "work")
    notes, meta = sn["notes"], sn["measures"]
    time_sig = tuple(sn["time"]) if sn.get("time") else None
    mid = os.path.join(out, "synthesia.mid")
    quant = os.path.join(out, "synthesia_quantized.mid")
    if not os.path.exists(quant):
        score.write_midi(notes, quant, sn["bpm"], time_sig, tempos=sn.get("tempos"))
    res = tr = None
    if mode and apath:
        try:
            tr = _transcription(work, apath, log, prog, check, sn.get("listener"))
            audio.write_midi(tr, os.path.join(work, "transcription.mid"))
            prog("align", 0.0)

            def run_align(t, f0=0.0, f1=0.35):
                kw = {"timing": sn.get("timing") or "sheet", "time_sig": time_sig,
                      "progress": lambda f: prog("align", f0 + (f1 - f0) * f)}
                if sn.get("anchors"):
                    return align.align(notes, meta, t, sn.get("anchors"), sn.get("split", 60), log, check, **kw)
                # a sheet file: no display times to anchor on
                return _align_free(notes, meta, t, sn.get("split", 60), log, check, **kw)
            res = run_align(tr)
            if res is not None:
                res, tr = _second_listen(work, sn, apath, tr, res, run_align, log, prog, check)
        except (Cancelled, KeyboardInterrupt):
            raise
        except Exception as e:
            log(f"alignment skipped ({type(e).__name__}: {e}); writing the grid MIDI")
            res = None
    elif mode:
        log("no audio: synthesia.mid = the MIDI file with hand tracks (its own timing)"
            if os.path.isfile(os.path.join(work, HANDS_MIDI)) else "no audio: writing the grid MIDI")

    prog("write", 0.0)
    stats = None
    if res:
        grid = align.write_midi(res, mid, res.get("meta") or meta, time_sig)
        back = align.midi_notes(mid)
        err = align.placement_error(res["notes"], back)
        log(f"tempo map: {len(grid['tempos'])} beats, max placement error {err * 1000:.2f} ms")
        # vs the piano part of the transcription (after the intro, sheet pitches)
        pitches = {x["pitch"] for x in res["notes"]}
        # (a sheet file has no display times: its intro ends where the MIDI starts)
        t_ref = res["t_cut"] if sn.get("anchors") else max(res["t_cut"], res["offset"] - 0.5)
        ref = [(a, p) for a, _, p, _ in tr["notes"] if a >= t_ref and p in pitches]
        f = align.onset_f1([(x[0] + res["offset"], x[2]) for x in back], ref)
        stats = dict(res["stats"], onset_f1_50ms=f["f1"],
                     median_abs_err_ms=f["median_abs_err_ms"], p95_abs_err_ms=f["p95_abs_err_ms"],
                     max_placement_err_ms=round(err * 1000, 3))
        if sn.get("readings_heard") is not None:   # bars the recording had read another way
            stats["readings_heard"] = sn["readings_heard"]
        with open(os.path.join(work, "align_report.json"), "w") as fh:
            json.dump({"stats": stats, **res["report"]}, fh, indent=1)
        tempos = np.array(grid["tempos"], float)
        bpm = int(round(60e6 / np.median(tempos))) if len(tempos) else sn["bpm"]
        n_out = len(back)
    else:
        # a MIDI source keeps its own timing; everything else the notation grid
        hands = os.path.join(work, HANDS_MIDI)
        shutil.copyfile(hands if os.path.isfile(hands) else quant, mid)
        bpm, n_out = sn["bpm"], len(notes)
        grid = {"lead_bars": 0}
    prog("write", 0.6, final=True)

    import mido
    song = {
        "schema": 1, "title": sn.get("title") or os.path.basename(out),
        "source": sn.get("source"),
        "source_kind": sn.get("source_kind") or source_kind(sn.get("source") or ""),
        "created": created or datetime.datetime.now().isoformat(timespec="seconds"),
        "duration": round(float(mido.MidiFile(mid).length), 2), "bpm": bpm,
        "key_fifths": sn.get("key_fifths"), "time": list(time_sig) if time_sig else None,
        "measures": len(meta), "notes": n_out, "aligned": bool(res), "align": stats,
        "first_bar": 1 - grid.get("lead_bars", 0),  # sheet bar number of MIDI bar 1
        "audio_offset": round(res["offset"], 4) if res else None,
        "audio": _rel(out, apath), "thumbnail": _rel(out, os.path.join(work, "thumb.jpg")),
        "files": {k: v for k, v in (("midi", "synthesia.mid"), ("player", "player.html"),
                                    ("score", "score.musicxml"), ("tab", "guitar_tab.txt"))
                  if os.path.exists(os.path.join(out, v)) or k == "player"},
    }
    for k in ("recording", "more", "pages"):   # sheet-file conversions
        if sn.get(k):
            song[k] = sn[k]
    info = dict(info, aligned=bool(res), align=stats,
                seconds=round(time.time() - t_start))
    with open(os.path.join(work, "info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    with open(os.path.join(out, "song.json"), "w", encoding="utf-8") as fh:
        json.dump(song, fh, indent=1, ensure_ascii=False)
    try:
        from . import player
        player.write_player(out)
    except Exception as e:  # B's module may not exist yet
        log(f"player.html skipped: {type(e).__name__}: {e}")
    if not os.path.exists(os.path.join(out, "player.html")):
        song["files"].pop("player", None)
        with open(os.path.join(out, "song.json"), "w", encoding="utf-8") as fh:
            json.dump(song, fh, indent=1, ensure_ascii=False)
    prog("done", 1.0, final=True)
    log(f"done: {mid}")
    return song


LEARN_MODES = ("auto", "on", "off")
LEARN_BELOW = 92.0   # auto without a GPU: learn when the first listen matched less of the sheet (%)


def _learn_mode(sn):
    m = (sn.get("learn") or os.environ.get("S2S_LEARN") or "auto").strip().lower()
    return m if m in LEARN_MODES else "auto"


def _second_listen(work, sn, apath, tr, res, run_align, log, prog, check):
    """Learn the recording's own sound, listen again, align again (see
    listener/adapt.py). The first alignment's notes - every sheet note, timed
    by the recording - teach the listener this organ registration or synth
    patch. "auto": always with a GPU (a few minutes), on a CPU only when the
    first listen heard the sheet poorly or the instrument doubles its notes.
    Returns (alignment, transcription): the second ones, or the first (also
    when the second heard less of the sheet: Sunny, Anomalie, Delusion)."""
    from . import audio
    mode = _learn_mode(sn)
    if mode == "off":
        return res, tr
    try:
        import torch
        cuda = torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return res, tr
    st = res.get("stats") or {}
    if mode == "auto" and not cuda and st.get("matched_pct", 100.0) >= LEARN_BELOW \
            and not st.get("timbre_doubling"):
        return res, tr
    from .listener import adapt as A
    part, steps, crop = A.default_plan("cuda" if cuda else "cpu")
    tag = f"{audio.listener_tag(sn.get('listener'))}+learned:{part}{steps}" + (f"c{crop:g}" if crop else "")
    cache = os.path.join(work, "transcription_learned.npz")
    try:
        if os.path.exists(cache) and audio.cached_listener(cache) == tag:
            tr2 = audio.load_cached(cache)
            log(f"second listen: cached ({len(tr2['notes'])} notes)")
        else:
            from . import listener as L
            name = audio.resolve_listener(sn.get("listener"))
            model = "bytedance" if name == "bytedance" else L.resolve(name)
            tr2, _ = A.learn(audio.load(apath), res, model, log=log, check=check,
                             progress=lambda f: prog("align", 0.35 + 0.55 * f, "learning the recording's sound"))
            if tr2 is None:
                return res, tr
            tr2["listener"] = tag
            audio.save(tr2, cache)
        res2 = run_align(tr2, 0.9, 1.0)
    except (Cancelled, KeyboardInterrupt):
        raise
    except Exception as e:  # noqa: BLE001 - the first listen stands
        log(f"second listen skipped ({type(e).__name__}: {e})")
        return res, tr
    if res2 is None:
        return res, tr
    first, second = st.get("matched_pct") or 0.0, res2["stats"].get("matched_pct") or 0.0
    if second < first:   # taught with the sheet's own notes, it should hear more of them, not fewer
        log(f"second listen: {first}% -> {second}% of the sheet heard; the first listen stands")
        st["second_listen_refused_pct"] = second
        return res, tr
    res2["stats"]["first_listen_matched_pct"] = st.get("matched_pct")
    res2["stats"]["second_listen"] = tag
    log(f"second listen: {st.get('matched_pct')}% -> {res2['stats']['matched_pct']}% of the sheet heard")
    return res2, tr2


def _pace_anchors(res, meta):
    """Pseudo display times from an alignment: each bar at the time it was
    found, shifted to start at 0 (so align's intro cut, min(time) - 1 s, cuts
    nothing). align renders the score at this pace as it does at a video's."""
    b = np.array([m["start"] for m in meta], float)
    bm = res.get("beat_map")          # bars the timing repaired moved the later beats
    t = np.maximum.accumulate(np.asarray(res["warp"](bm(b) if bm else b), float))
    t -= t.min()
    return [(float(x), round(float(y), 3)) for x, y in zip(b, t)]


def _align_free(notes, meta, tr, split, log, check, passes=4, **kw):
    """Alignment without display times (sheet files). Pass 1 renders the score
    at one nominal tempo (its DTW follows 0.5-2x of it, and its free start skips
    a spoken / silent intro); further passes render it at the pace the last
    pass found, which reaches tempo changes a single nominal tempo can't
    (Hugo's Nocturne: 87% -> 92% matched; the video's display times give 95%).
    The pass matching the most sheet notes wins; it stops after two passes
    without a gain."""
    from . import align
    outer = kw.pop("progress", None) or (lambda f: None)

    def part(i):   # pass i of at most passes + 1: its own slice of the bar, never backwards
        return lambda f: outer((i + f) / (passes + 1))
    lines = []
    best = cur = align.align(notes, meta, tr, [], split, lines.append, check, progress=part(0), **kw)
    best_lines, first, misses, done = lines, best["stats"]["matched"], 0, 0
    for i in range(passes):
        check()
        outer((i + 1) / (passes + 1))
        anchors = _pace_anchors(cur, meta)
        if len(anchors) < 3 or anchors[-1][1] < 5:
            break
        lines = []
        try:
            r = align.align(notes, meta, tr, anchors, split, lines.append, check, progress=part(i + 1), **kw)
        except (Cancelled, KeyboardInterrupt):
            raise
        except Exception as e:  # noqa: BLE001  (keep the result we have)
            log(f"align: pace pass skipped ({type(e).__name__}: {e})")
            break
        done += 1
        if (r["stats"]["matched"], -r["stats"]["dtw_cost"]) > \
                (best["stats"]["matched"], -best["stats"]["dtw_cost"]):
            best, best_lines, misses = r, lines, 0
        else:
            misses += 1
            if misses >= 2:
                break
        cur = r
    for ln in best_lines:
        log(ln)
    n = best["stats"]["score_notes"]
    log(f"align: no display times (sheet file): {done} pace pass(es), matched "
        f"{first} -> {best['stats']['matched']} of {n} sheet notes")
    best["stats"]["pace_passes"] = done
    return best


def _rel(out, path):
    if not path or not os.path.exists(path):
        return None
    try:
        rel = os.path.relpath(path, out)
    except ValueError:  # other drive
        return None
    return None if rel.startswith("..") else rel.replace(os.sep, "/")


def _thumb(vpath, chunks, path, width=640):
    """A representative sheet frame from the video (fallback: a system image)."""
    try:
        img = video.grab_frame(vpath, chunks[len(chunks) // 3]["t"] + 0.5) if chunks else None
        if img is None and chunks:
            img = chunks[0]["img"]
        if img is None:
            return
        h, w = img.shape[:2]
        img = cv2.resize(img, (width, max(1, int(round(h * width / w)))),
                         interpolation=cv2.INTER_AREA)
        video.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    except Exception:
        pass


def build_parser():
    ap = argparse.ArgumentParser(
        prog="sheet2synth",
        description="Sheet music -> Synthesia MIDI + guitar tab. Source: a YouTube link or "
                    "video of sheet music, or a sheet-music file: PDF, page image(s), "
                    "MusicXML or MIDI (with --recording to take a performance's timing). "
                    "`sheet2synth realign <out dir>` re-runs only the audio alignment.")
    ap.add_argument("source", help="YouTube URL, video file, PDF, page image, "
                                   "MusicXML (.musicxml/.xml/.mxl) or MIDI (.mid) file")
    ap.add_argument("more", nargs="*", metavar="page",
                    help="more sheet pages (PDF or image files) after the first, in order")
    ap.add_argument("--recording", metavar="URL_OR_FILE",
                    help="a performance of the sheet music (YouTube link, video or audio file: "
                         + " ".join(AUDIO_EXTS) + "): the MIDI takes its timing, "
                         "loudness and pedal")
    ap.add_argument("-o", "--out", default="sheet2synth_out")
    ap.add_argument("--title", help="song title (default: the video title or file name)")
    ap.add_argument("--key", type=_key_arg, help="key if the video cuts off the key signature, e.g. Eb, F#m, -3")
    ap.add_argument("--time", type=_time_arg, help="time signature, e.g. 4/4")
    ap.add_argument("--clefs", help="clefs per staff, e.g. treble,bass")
    ap.add_argument("--staves", type=int, default=2, help="staves per system (piano = 2)")
    ap.add_argument("--bpm", type=float,
                    help="tempo of the grid MIDI (default: estimated from a video; a sheet "
                         f"file's tempo mark, else {DEFAULT_BPM})")
    ap.add_argument("--swing", type=float, default=0.0, help="swing eighths, e.g. 0.62")
    ap.add_argument("--step", type=float, default=0.5, help="seconds between sampled frames")
    ap.add_argument("--start", type=float, default=0.0, help="start time (s)")
    ap.add_argument("--end", type=float, default=None, help="end time (s)")
    ap.add_argument("--expand-repeats", action="store_true")
    ap.add_argument("--keep-color", action="store_true", help="don't remove coloured cursors")
    ap.add_argument("--no-guitar", action="store_true")
    ap.add_argument("--no-align", action="store_true",
                    help="don't align to the audio: synthesia.mid = grid timing (old behaviour)")
    ap.add_argument("--audio", action="store_true", help=argparse.SUPPRESS)  # now always on
    ap.add_argument("--engine", choices=omr.ENGINES, default=None,
                    help="sheet reader: audiveris, reader (built in) or both (the reader, with "
                         "Audiveris reading again the bars that don't add up); default: "
                         "$S2S_OMR_ENGINE, else " + omr.DEFAULT_ENGINE)
    ap.add_argument("--listener", default=None,
                    help="note listener: ours (sheet2synth/listener/models/listener.pt), bytedance or a "
                         "listener checkpoint; default: $S2S_LISTENER, else ours (bytedance if its weights "
                         "are missing)")
    ap.add_argument("--learn", choices=LEARN_MODES, default=None,
                    help="second listen: learn the recording's own sound from the first alignment and "
                         "listen again (organs, synths, electric pianos). auto (default; $S2S_LEARN): "
                         "always with a CUDA GPU, on a CPU when the first listen heard the sheet poorly")
    ap.add_argument("--timing", choices=("sheet", "performance"), default="sheet",
                    help="sheet (default): every note at its written rhythm, on the recording's tempo; "
                         "performance: each heard note when it was played")
    ap.add_argument("--split", type=int, default=60,
                    help="hand split (60 = C4) for extra notes heard in the audio and for "
                         "MusicXML/MIDI notes not on a hand's staff or track")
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
    if argv[0] == "realign" and len(argv) == 2:
        _cli(lambda: realign(argv[1]))
        return
    # intermixed: pages may also follow options ("a.png -o out b.png")
    args = build_parser().parse_intermixed_args(argv)
    out = os.path.abspath(args.out)
    made = not os.path.exists(out)
    try:
        _cli(lambda: run(args))
    except BaseException:
        # failed or interrupted: remove the half-made folder this run created
        if made and os.path.isdir(out) and not os.path.isfile(os.path.join(out, "synthesia.mid")):
            shutil.rmtree(out, ignore_errors=True)
        raise


def _cli(fn):
    """Run fn for the command line: a one-line message and exit code 1 instead
    of a traceback (SHEET2SYNTH_DEBUG=1 shows the traceback)."""
    try:
        return fn()
    except KeyboardInterrupt:
        raise SystemExit("\ninterrupted") from None
    except Exception as e:  # noqa: BLE001
        if os.environ.get("SHEET2SYNTH_DEBUG"):
            raise
        msg = re.sub(r"\x1b\[[0-9;]*m", "", str(e)).strip() or type(e).__name__
        msg = re.sub(r"^ERROR:\s*", "", msg)
        if "is not a valid URL" in msg:
            msg = "not a video file or a link: " + re.sub(
                r"^\[\w+\]\s*", "", msg.split(" is not a valid URL")[0])
        raise SystemExit(f"error: {msg}") from None


if __name__ == "__main__":
    main()
