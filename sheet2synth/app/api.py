"""Python side of the desktop app, exposed to JavaScript through pywebview's js_api.

Every public method here is callable from JS as ``pywebview.api.<name>(...)`` and returns
JSON-serialisable data. Long work (conversion, re-alignment) runs in a worker thread; the
front end polls ``poll_job`` for progress and log lines. Private attributes start with ``_``
so pywebview does not try to expose them.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid

from .. import library as libmod

STAGES = ["download", "frames", "omr", "transcribe", "align", "write", "done"]
VIDEO_TYPES = ("Video files (*.mp4;*.mkv;*.webm;*.mov;*.avi;*.m4v)", "All files (*.*)")
# what the pipeline reads (pipeline.source_kind; kept here so the UI needn't import it)
KIND_EXTS = {
    "video": (".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg"),
    "pdf": (".pdf",),
    "image": (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"),
    "musicxml": (".musicxml", ".xml", ".mxl"),
    "midi": (".mid", ".midi"),
    "audio": (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac"),
}
SHEET_KINDS = ("pdf", "image", "musicxml", "midi")
SOURCE_TYPES = (
    "Sheet music or video (*.pdf;*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp;*.webp;*.musicxml;*.xml;*.mxl;"
    "*.mid;*.midi;*.mp4;*.mkv;*.webm;*.mov;*.avi;*.m4v)",
    "PDF sheet music (*.pdf)", "Sheet images (*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp;*.webp)",
    "MusicXML (*.musicxml;*.xml;*.mxl)", "MIDI (*.mid;*.midi)",
    "Video files (*.mp4;*.mkv;*.webm;*.mov;*.avi;*.m4v)", "All files (*.*)")
RECORDING_TYPES = ("Audio or video (*.mp3;*.wav;*.m4a;*.flac;*.ogg;*.opus;*.aac;*.mp4;*.mkv;*.webm;*.mov;*.avi;*.m4v)",
                   "All files (*.*)")


def file_kind(path: str) -> str:
    ext = os.path.splitext(str(path or ""))[1].lower()
    return next((k for k, exts in KIND_EXTS.items() if ext in exts), "unknown")
YT_RE = re.compile(r"(?:youtube\.com/(?:watch\?(?:.*&)?v=|shorts/|embed/|live/)|youtu\.be/)"
                   r"([A-Za-z0-9_-]{11})")


def youtube_id(url: str):
    m = YT_RE.search(url or "")
    return m.group(1) if m else None


OPTIONS_FILE = os.path.join("work", "convert_options.json")   # how the app made a song
CONVERT_OPTS = ("key", "time", "bpm", "swing", "start", "end", "guitar", "align", "more", "recording")


def _is_share(path) -> bool:
    """A network path (\\\\server\\share): merely looking at one sends the user's login there."""
    return str(path).strip().replace("\\", "/").startswith("//")


def reconvert_options(folder: str):
    """Options to convert a library song again: the ones it was made with (app
    conversions), else just its source from song.json. None without a usable
    source (old folders, a moved/deleted local video)."""
    opts = {}
    for name, pick in ((OPTIONS_FILE, lambda d: d),
                       ("song.json", lambda d: {"source": d.get("source"), "more": d.get("more"),
                                                "recording": d.get("recording")})):
        try:
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and d.get("source"):
            opts = pick(d)
            break
    paths = [opts.get("source"), opts.get("recording"), *(opts.get("more") if isinstance(opts.get("more"), list) else [])]
    if any(_is_share(p) for p in paths if p) and not _is_share(folder):
        return None          # this runs for every listed song, also ones from someone else
    src = str(opts.get("source") or "").strip()
    if not src or not (re.match(r"(?i)https?://", src) or os.path.isfile(src)):
        return None
    more = [m for m in (opts.get("more") or []) if isinstance(m, str) and m.strip()]
    if any(not os.path.isfile(m) for m in more):
        return None          # a page file moved: re-converting from page 1 only would lose music
    rec = str(opts.get("recording") or "").strip()
    return {k: v for k, v in dict(opts, source=src, more=more, recording=rec).items()
            if v not in (None, "", [])}


def youtube_info(url: str):
    """Title/channel via YouTube oEmbed (best effort, offline -> title None)."""
    yid = youtube_id(url)
    if not yid:
        return None
    q = urllib.parse.urlencode({"url": f"https://www.youtube.com/watch?v={yid}",
                                "format": "json"})
    try:
        with urllib.request.urlopen(f"https://www.youtube.com/oembed?{q}", timeout=5) as r:
            d = json.loads(r.read().decode("utf-8"))
        return {"id": yid, "title": d.get("title"), "author": d.get("author_name")}
    except Exception:
        return {"id": yid, "title": None, "author": None}


def video_preview(path: str, width: int = 480) -> dict:
    """{"duration": seconds, "thumb": JPEG data URL of a frame a third of the way
    in (where the sheet is usually on screen)} for a local video; {} if unreadable."""
    try:
        import base64
        import cv2
        cap = cv2.VideoCapture(path)
        try:
            if not cap.isOpened():
                return {}
            fps = cap.get(cv2.CAP_PROP_FPS) or 0
            n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            out = {"duration": round(n / fps, 1)} if fps > 0 and n > 0 else {}
            if n > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(n / 3))
            ok, fr = cap.read()
        finally:
            cap.release()
        if not ok or fr is None:
            return out
        h, w = fr.shape[:2]
        fr = cv2.resize(fr, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            out["thumb"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
        return out
    except Exception:
        return {}


def _jpeg_data_url(img, width=480):
    """PIL image -> small JPEG data URL."""
    import base64
    import io
    img = img.convert("RGB")
    if img.width > width:
        img = img.resize((width, max(1, round(img.height * width / img.width))))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def sheet_preview(path: str, kind: str, width: int = 480) -> dict:
    """{"pages", "thumb", "title", "composer", "measures", "duration", "notes"},
    as far as cheaply known; never raises."""
    out = {}
    try:
        if kind == "pdf":
            import pypdfium2 as pdfium
            with open(path, "rb") as f:
                doc = pdfium.PdfDocument(f.read())
            try:
                out["pages"] = len(doc)
                page = doc[0]
                pil = page.render(scale=width / max(1.0, page.get_width())).to_pil()
                out["thumb"] = _jpeg_data_url(pil.crop((0, 0, pil.width, min(pil.height, int(pil.width * 0.62)))), width)
            finally:
                doc.close()
        elif kind == "image":
            from PIL import Image, ImageOps
            with Image.open(path) as im:
                out["pages"] = int(getattr(im, "n_frames", 1) or 1)
                fr = ImageOps.exif_transpose(im.copy())
            out["thumb"] = _jpeg_data_url(fr.crop((0, 0, fr.width, min(fr.height, int(fr.width * 0.62)))), width)
        elif kind == "musicxml":
            import zipfile
            if path.lower().endswith(".mxl"):
                with zipfile.ZipFile(path) as z:
                    names = [n for n in z.namelist()
                             if not n.startswith("META-INF") and n.lower().endswith((".xml", ".musicxml"))]
                    head = z.read(names[0]).decode("utf-8", "replace") if names else ""
            else:
                with open(path, "rb") as f:
                    head = f.read().decode("utf-8", "replace")
            for key, rx in (("title", r"<work-title>([^<]+)</work-title>|<movement-title>([^<]+)</movement-title>"),
                            ("composer", r'<creator type="composer">([^<]+)</creator>')):
                m = re.search(rx, head)
                if m:
                    val = next(g for g in m.groups() if g).strip()
                    if val.lower() not in ("music21 fragment", "music21", "untitled", "untitled score", "title",
                                           "composer", "score", ""):
                        out[key] = val
            nums = re.findall(r'<measure\b[^>]*\bnumber="([^"]+)"', head)
            out["measures"] = len(dict.fromkeys(nums)) or None
        elif kind == "midi":
            import mido
            mf = mido.MidiFile(path)
            out["duration"] = round(float(mf.length), 1)
            out["notes"] = sum(1 for t in mf.tracks for m in t if m.type == "note_on" and m.velocity > 0)
    except Exception as e:  # noqa: BLE001 - a preview never blocks
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def safe_folder_name(title: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", title or "").strip(" .")
    name = re.sub(r"\s+", " ", name)[:120].strip(" .")
    if name.upper() in {"CON", "PRN", "AUX", "NUL"} or re.fullmatch(r"(?i)(COM|LPT)\d", name):
        name = "_" + name
    return name or time.strftime("Song %Y-%m-%d %H%M")


def unique_folder(root: str, name: str) -> str:
    path = os.path.join(root, name)
    n = 2
    while os.path.exists(path):
        path = os.path.join(root, f"{name} ({n})")
        n += 1
    return path


def open_path(path: str):
    if sys.platform == "win32":
        os.startfile(path)   # noqa: S606 - opens with the user's default app
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


def _safe_print(msg):
    try:
        print(msg, flush=True)
    except Exception:  # noqa: BLE001 - e.g. an emoji on a cp1252 console
        try:
            print(str(msg).encode("ascii", "replace").decode(), flush=True)
        except Exception:  # noqa: BLE001
            pass


def _call_supported(fn, *args, **kwargs):
    """Call fn with only the keyword arguments its signature accepts."""
    try:
        params = inspect.signature(fn).parameters
        if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
            kwargs = {k: v for k, v in kwargs.items() if k in params}
    except (TypeError, ValueError):
        pass
    return fn(*args, **kwargs)


class Job:
    def __init__(self, kind: str, title: str = "", song_id: str | None = None):
        self.id = uuid.uuid4().hex[:10]
        self.kind = kind
        self.title = title
        self.song_id = song_id
        self.state = "running"
        self.stage = "align" if kind == "realign" else STAGES[0]
        self.frac = 0.0
        self.detail = ""
        self.stage_frac = {s: 0.0 for s in STAGES}
        self.logs: list[str] = []
        self.started = time.time()
        self.ended = None
        self.result = None
        self.error = None
        self.cancel = threading.Event()
        self.progress_supported = False
        self._lock = threading.Lock()

    def log(self, msg):
        with self._lock:
            for line in str(msg).splitlines() or [""]:
                self.logs.append(line)
        self._log_heuristics(str(msg))

    def progress(self, stage, frac=0.0, detail=""):
        self.progress_supported = True
        with self._lock:
            if stage in self.stage_frac:
                i = STAGES.index(stage)
                for s in STAGES[:i]:      # earlier stages are complete
                    self.stage_frac[s] = 1.0
                self.stage_frac[stage] = max(0.0, min(1.0, float(frac or 0)))
            self.stage, self.frac, self.detail = stage, float(frac or 0), detail or ""

    def _log_heuristics(self, msg):
        """Coarse progress for pipelines that don't report progress() yet."""
        if self.progress_supported:
            return
        m = msg.lower()
        for key, stage, frac in (("downloaded", "frames", 0.0), ("systems:", "omr", 0.0),
                                 ("audiveris", "omr", 0.3), ("omr failed", "transcribe", 0.0),
                                 ("done:", "write", 1.0)):
            if key in m:
                with self._lock:
                    i = STAGES.index(stage)
                    for s in STAGES[:i]:
                        self.stage_frac[s] = 1.0
                    self.stage_frac[stage] = max(self.stage_frac[stage], frac)
                    self.stage, self.frac = stage, frac
                    self.detail = msg.strip()[:160]

    def snapshot(self, cursor: int = 0) -> dict:
        with self._lock:
            return {"id": self.id, "kind": self.kind, "title": self.title,
                    "song_id": self.song_id, "state": self.state, "stage": self.stage,
                    "frac": self.frac, "detail": self.detail,
                    "stages": dict(self.stage_frac), "logs": self.logs[cursor:],
                    "cursor": len(self.logs),
                    "elapsed": round((self.ended or time.time()) - self.started, 1),
                    "result": self.result, "error": self.error}


class Api:
    def __init__(self, library: libmod.Library, server=None):
        self._lib = library
        self._server = server
        self._window = None
        self._fullscreen = True
        self._job: Job | None = None
        self._jobs_lock = threading.Lock()
        self._queue: list[dict] = []   # conversions waiting for the running job
        self._jobs: dict[str, Job] = {}   # recent jobs by id (a queued start replaces _job)
        self._exports: dict[str, dict] = {}   # video exports by id
        self._exported: set[str] = set()       # files the exporter wrote (may be opened/revealed)
        if server is not None:
            server.on_upload = self._on_upload

    # ---------------------------------------------------------------- state
    def _song_out(self, s: dict) -> dict:
        s = dict(s)
        if self._server:
            sid = s["id"]
            s["urls"] = {k: self._server.url_for_song(sid, v) for k, v in (s.get("files") or {}).items()}
            s["audio_url"] = self._server.url_for_song(sid, s["audio"]) if s.get("audio") else None
            s["thumb_url"] = (self._server.url_for_song(sid, s["thumbnail"])
                              if s.get("thumbnail") else None)
            s["midi_url"] = self._server.url_for_song(sid, "synthesia.mid")
        yid = youtube_id(s.get("source") or "")
        s["youtube_id"] = yid
        s["can_reconvert"] = (not s.get("missing") and s.get("path") is not None
                              and reconvert_options(s["path"]) is not None)
        return s

    def get_state(self):
        return {"default_out": self._lib.root, "library": self.list_songs(),
                "index_path": self._lib.index_path, "fullscreen": self._fullscreen,
                "job": self._job.snapshot(len(self._job.logs)) if self._job else None,
                "platform": sys.platform}

    def list_songs(self):
        self._lib.refresh()
        return [self._song_out(s) for s in self._lib.list()]

    def rescan(self):
        self._lib.scan_root()
        return self.list_songs()

    # -------------------------------------------------------------- dialogs
    def pick_video(self):
        import webview
        r = self._window.create_file_dialog(webview.FileDialog.OPEN, file_types=VIDEO_TYPES)
        return r[0] if r else None

    def pick_source(self):
        """Sheet music (PDF, page images, MusicXML, MIDI) or a video; several image
        files are several pages, in the order of their names."""
        import webview
        r = self._window.create_file_dialog(webview.FileDialog.OPEN, allow_multiple=True,
                                            file_types=SOURCE_TYPES)
        return sorted(r, key=lambda p: os.path.basename(p).lower()) if r else None

    def pick_recording(self):
        import webview
        r = self._window.create_file_dialog(webview.FileDialog.OPEN, file_types=RECORDING_TYPES)
        return r[0] if r else None

    def pick_folder(self, initial: str = ""):
        import webview
        r = self._window.create_file_dialog(webview.FileDialog.FOLDER, directory=initial or "")
        return r[0] if r else None

    def youtube_info(self, url: str):
        return youtube_info(url)

    def file_info(self, path: str):
        try:
            st = os.stat(path)
            info = {"path": path, "name": os.path.basename(path), "size": st.st_size,
                    "exists": os.path.isfile(path)}
        except OSError:
            return {"path": path, "name": os.path.basename(path), "size": 0, "exists": False}
        info["kind"] = file_kind(path)
        if info["exists"]:
            if info["kind"] in SHEET_KINDS:
                info.update(sheet_preview(path, info["kind"]))
            elif info["kind"] != "audio":
                info.update(video_preview(path))
        return info

    # ----------------------------------------------------------------- jobs
    def _start_job(self, job: Job, target, *args, queue_item=None):
        with self._jobs_lock:
            if self._job and self._job.state == "running":
                if queue_item is None:
                    return {"ok": False, "error": "Another job is still running."}
                self._queue.append(queue_item)   # one heavy job at a time: wait in line
                return {"ok": True, "queued": len(self._queue), "queue": self.queue()}
            self._job = job
            self._jobs[job.id] = job
            for old in list(self._jobs)[:-20]:
                del self._jobs[old]
            self._job_thread = threading.Thread(target=self._run_job, args=(job, target) + args,
                                                daemon=True, name=f"s2s-{job.kind}")
            self._job_thread.start()
        return {"ok": True, "job": job.snapshot()}

    def shutdown(self, timeout: float = 20.0) -> bool:
        """Called when the window closes: cancel a running job and wait for it, so
        its Audiveris (a separate Java process) is killed rather than left running
        in the background after the app is gone. True when nothing is left running."""
        t = getattr(self, "_job_thread", None)
        self._queue.clear()   # nothing new may start while the app closes
        if self._job and self._job.state == "running":
            self._job.cancel.set()
        if t is not None and t.is_alive():
            t.join(timeout)
            return not t.is_alive()
        return True

    def _run_job(self, job: Job, target, *args):
        try:
            from .. import pipeline
        except Exception as e:   # missing heavy deps etc.
            job.error = f"Could not load the pipeline: {e}"
            job.state = "error"
            job.ended = time.time()
            return
        cancelled_exc = getattr(pipeline, "Cancelled", None)
        try:
            target(pipeline, job, *args)
            job.progress("done", 1.0, "")
            job.state = "done"
        except BaseException as e:   # noqa: BLE001 - report everything to the UI
            if (cancelled_exc and isinstance(e, cancelled_exc)) or job.cancel.is_set():
                job.state = "cancelled"
                job.log("Cancelled.")
            else:
                import traceback  # full trace for bug reports: terminal + app.log,
                self.client_error(f"{job.kind} job failed ({job.title}):\n"  # written
                                  + "".join(traceback.format_exception(e)))   # before the
                job.error = str(e) or e.__class__.__name__                    # UI sees the
                job.log(f"Error: {job.error}")                                # error state
                job.state = "error"
        finally:
            job.ended = time.time()
            self._start_next()

    # ---------------------------------------------------------------- queue
    def queue(self):
        """Conversions waiting for the running job, in order."""
        return [{"id": q["id"], "title": q["title"], "source": q["opts"]["source"]}
                for q in list(self._queue)]

    def unqueue(self, qid: str):
        with self._jobs_lock:
            n = len(self._queue)
            self._queue[:] = [q for q in self._queue if q["id"] != qid]
            return {"ok": len(self._queue) < n, "queue": self.queue()}

    def _start_next(self):
        """After a job ends (done, failed or cancelled), start the next queued one."""
        with self._jobs_lock:
            if not self._queue or (self._job and self._job.state == "running"):
                return
            q = self._queue.pop(0)
        # (a re-align started in the same instant makes it wait in line again)
        self._begin_convert(q["opts"], q["given"], queue_item=q)

    def build_argv(self, opts: dict, out_dir: str, parser=None) -> list:
        """CLI argv for pipeline.build_parser() from the UI options."""
        argv = [opts["source"].strip(), *[str(m) for m in (opts.get("more") or [])], "-o", out_dir]
        known = set(getattr(parser, "_option_string_actions", {}) or {}) if parser else None

        def ok(flag):
            return known is None or flag in known

        for k in ("key", "time", "bpm", "swing", "start", "end"):
            v = str(opts.get(k) or "").strip()
            if v and ok(f"--{k}"):
                argv += [f"--{k}", v]
        if str(opts.get("recording") or "").strip() and ok("--recording"):
            argv += ["--recording", str(opts["recording"]).strip()]
        if opts.get("title") and ok("--title"):
            argv += ["--title", str(opts["title"])]
        if opts.get("guitar") is False and ok("--no-guitar"):
            argv.append("--no-guitar")
        if opts.get("align") is False and ok("--no-align"):
            argv.append("--no-align")
        if str(opts.get("engine") or "").strip() and ok("--engine"):
            argv += ["--engine", str(opts["engine"]).strip()]
        return argv

    def start_convert(self, opts: dict):
        src = (opts or {}).get("source", "").strip()
        if not src:
            return {"ok": False, "error": "Paste a YouTube link or choose sheet music or a video first."}
        is_url = bool(re.match(r"(?i)https?://", src))
        if not is_url and not os.path.isfile(src):
            return {"ok": False, "error": f"File not found: {src}"}
        if not is_url:
            src = os.path.abspath(src)
        if not is_url and file_kind(src) == "audio":
            return {"ok": False, "error": "An audio file needs sheet music: choose the sheet music, "
                                          "then add the recording as the performance to follow."}
        more = [os.path.abspath(str(m).strip()) for m in (opts.get("more") or []) if str(m).strip()]
        for m in more:
            if not os.path.isfile(m):
                return {"ok": False, "error": f"File not found: {m}"}
        rec = str(opts.get("recording") or "").strip()
        if rec and not re.match(r"(?i)https?://", rec) and not os.path.isfile(rec):
            return {"ok": False, "error": f"Recording not found: {rec}"}
        if rec and not re.match(r"(?i)https?://", rec):
            rec = os.path.abspath(rec)
        if is_url or file_kind(src) in ("video", "unknown"):
            rec, more = "", []      # a video brings its own performance (and is one file)
        opts = dict(opts, source=src, more=more, recording=rec)
        title = (opts.get("title") or "").strip()
        if not title and not is_url:
            title = os.path.splitext(os.path.basename(src))[0]
        opts = dict(opts, source=src)
        yid = youtube_id(src)
        item = {"id": uuid.uuid4().hex[:8], "opts": opts, "given": title,   # given: real title or ""
                "title": title or (f"YouTube video {yid}" if yid else src)}
        return self._begin_convert(opts, title, queue_item=item)   # starts, or waits in line

    def _begin_convert(self, opts, title, queue_item=None):
        root = (opts.get("out") or "").strip() or self._lib.root
        job = Job("convert", title or "New song")
        return self._start_job(job, self._convert, opts, root, title, queue_item=queue_item)

    def _convert(self, pipeline, job: Job, opts, root, title):
        if not title:
            info = self.youtube_info(opts["source"]) or {}
            title = info.get("title") or ""
            job.title = title or job.title
        os.makedirs(root, exist_ok=True)
        out_dir = unique_folder(root, safe_folder_name(title))
        job.log(f"Output folder: {out_dir}")
        self._run_into(pipeline, job, opts, out_dir, title)
        song = self._lib.add(out_dir)
        job.song_id = song["id"]
        job.result = self._song_out(song)

    def start_reconvert(self, song_id: str):
        """Convert a library song again from its source (video link or file) with
        the current pipeline, e.g. after a fix in the sheet reading. The new
        version replaces the old one in the same folder and library entry; the
        old one goes to the Recycle Bin only once the new one is complete."""
        e = self._lib.get(song_id)
        if not e or not os.path.isdir(e["path"]):
            return {"ok": False, "error": "That song folder is missing."}
        opts = reconvert_options(e["path"])
        if not opts:
            return {"ok": False, "error": "This song has no source link or video file to convert again."}
        title = (e.get("meta") or {}).get("title") or os.path.basename(e["path"])
        job = Job("reconvert", title, e["id"])
        return self._start_job(job, self._reconvert, e["path"], opts, title)

    def _reconvert(self, pipeline, job: Job, path, opts, title):
        import shutil
        parent, name = os.path.split(path)
        tmp = unique_folder(parent, "_reconvert " + name)   # "_": never auto-imported
        job.log(f"Re-converting into {tmp}")
        try:
            self._run_into(pipeline, job, opts, tmp, title)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        from send2trash import send2trash
        try:
            send2trash(path)
        except Exception as ex:
            raise RuntimeError(f"The new version is ready in {tmp}, but the old folder could not "
                               f"be moved to the Recycle Bin ({ex}). Close anything using it "
                               "(Synthesia, Explorer) and re-convert again.") from None
        try:
            os.replace(tmp, path)
        except OSError as ex:
            raise RuntimeError(f"The new version is in {tmp} but could not be renamed ({ex}); "
                               "the old one is in the Recycle Bin.") from None
        job.log("Old version moved to the Recycle Bin.")
        song = self._lib.add(path)
        job.result = self._song_out(song)

    def _run_into(self, pipeline, job: Job, opts, out_dir, title):
        """Run the pipeline into out_dir (a folder this job creates); a failed or
        cancelled run removes it. Remembers the options for a later re-convert."""
        parser = pipeline.build_parser()
        argv = self.build_argv(dict(opts, title=title or None), out_dir, parser)
        job.log("sheet2synth " + " ".join(f'"{a}"' if " " in a else a for a in argv))
        try:
            args = parser.parse_args(argv)
        except SystemExit as e:
            raise RuntimeError(f"Invalid options ({e})") from None
        try:
            _call_supported(pipeline.run, args, log=job.log, progress=job.progress,
                            cancel=job.cancel)
            if not libmod.is_song_folder(out_dir):
                raise RuntimeError("The pipeline finished but wrote no synthesia.mid.")
        except BaseException:
            # cancelled or failed: remove the half-made folder this job created
            # (unique_folder guarantees it didn't exist before), so retries keep
            # the plain name and the output root doesn't fill with debris
            if os.path.isdir(out_dir) and not libmod.is_song_folder(out_dir):
                import shutil
                shutil.rmtree(out_dir, ignore_errors=True)
            raise
        try:
            keep = {k: opts[k] for k in CONVERT_OPTS if opts.get(k) not in (None, "", [])}
            with open(os.path.join(out_dir, OPTIONS_FILE), "w", encoding="utf-8") as f:
                json.dump({"source": opts["source"], **keep}, f, indent=1, ensure_ascii=False)
        except OSError:
            pass

    def start_realign(self, song_id: str):
        path = self._lib.path_of(song_id)
        if not path or not libmod.can_realign(path):
            return {"ok": False, "error": "This song has no saved score notes and audio to re-align."}
        e = self._lib.get(song_id)
        job = Job("realign", (e.get("meta") or {}).get("title", ""), song_id)
        return self._start_job(job, self._realign, path)

    def _realign(self, pipeline, job: Job, path):
        if not hasattr(pipeline, "realign"):
            raise RuntimeError("This version of the pipeline has no realign().")
        _call_supported(pipeline.realign, path, log=job.log, progress=job.progress,
                        cancel=job.cancel)
        song = self._lib.add(path)
        job.result = self._song_out(song)

    def poll_job(self, cursor: int = 0, job_id: str | None = None):
        """Snapshot of job_id (the one the UI is showing, even after the queue
        moved on to the next) or of the current job. "latest" is the current
        job's id: different from "id" when a queued song has started."""
        job = (self._jobs.get(job_id) if job_id else None) or self._job
        if not job:
            return None
        snap = job.snapshot(int(cursor or 0))
        snap["latest"] = self._job.id if self._job else None
        return snap

    def cancel_job(self):
        if self._job and self._job.state == "running":
            self._job.cancel.set()
            self._job.log("Cancelling at the next checkpoint...")
            return True
        return False

    # -------------------------------------------------------- song actions
    def _song_file(self, song_id: str, key: str):
        e = self._lib.get(song_id)
        if not e or not os.path.isdir(e["path"]):
            return None
        rel = ((e.get("meta") or {}).get("files") or {}).get(key)
        return libmod.song_file(e["path"], key, rel)

    def _open(self, path):
        if not path:
            return {"ok": False, "error": "File not found."}
        try:
            open_path(path)
            return {"ok": True}
        except OSError as e:
            return {"ok": False, "error": str(e)}

    def open_folder(self, song_id: str):
        p = self._lib.path_of(song_id)
        return self._open(p if p and os.path.isdir(p) else None)

    def open_out_root(self, path: str = ""):
        p = path or self._lib.root
        return self._open(p if os.path.isdir(p) else None)

    def open_midi(self, song_id: str):
        return self._open(self._song_file(song_id, "midi"))

    def open_score(self, song_id: str):
        return self._open(self._song_file(song_id, "score"))

    def open_player_html(self, song_id: str):
        return self._open(self._song_file(song_id, "player"))

    def add_folder(self, path: str = ""):
        """Add a song folder (picked in a dialog when no path is given)."""
        path = path or self.pick_folder(self._lib.root)
        if not path:
            return {"ok": False, "cancelled": True}
        if not libmod.is_song_folder(path):
            return {"ok": False, "error": f"No {libmod.SONG_MARKER} in that folder."}
        return {"ok": True, "song": self._song_out(self._lib.add(path))}

    def remove_song(self, song_id: str):
        return {"ok": self._lib.remove(song_id)}

    def trash_song(self, song_id: str):
        try:
            return {"ok": self._lib.trash(song_id)}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def relink_song(self, song_id: str):
        e = self._lib.get(song_id)
        if not e:
            return {"ok": False, "error": "Unknown song."}
        start = os.path.dirname(e["path"]) if os.path.isdir(os.path.dirname(e["path"])) else ""
        new = self.pick_folder(start)
        if not new:
            return {"ok": False, "cancelled": True}
        try:
            return {"ok": True, "song": self._song_out(self._lib.relink(song_id, new))}
        except (ValueError, KeyError) as ex:
            return {"ok": False, "error": str(ex)}

    # --------------------------------------------------------- video export
    # The front end renders + encodes the frames (S2SPlayer.exportVideo) and POSTs
    # the stream to <server>/upload/<id>/{video,audio}; finishing muxes the MP4
    # into <song folder>/videos/.
    def export_begin(self, song_id: str, info: dict):
        import base64
        from .. import export as exp
        folder = self._lib.path_of(song_id)
        if not folder or not os.path.isdir(folder):
            return {"ok": False, "error": "The song folder is missing."}
        if not self._server:
            return {"ok": False, "error": "No local server."}
        try:
            meta = dict(info or {})
            meta["description"] = base64.b64decode(meta.get("description") or "")
            e = self._lib.get(song_id) or {}
            name = exp.video_name(meta.get("title") or e.get("title") or os.path.basename(folder),
                                  meta.get("design") or "video", int(meta["height"]), int(meta["fps"]),
                                  int(meta["height"]) > int(meta["width"]))
            out = os.path.join(folder, "videos", name)
            stem, k = out[:-4], 2
            while os.path.exists(out):
                out, k = f"{stem} ({k}).mp4", k + 1
            sess = exp.ExportSession(meta, out)
        except Exception as ex:  # noqa: BLE001
            return {"ok": False, "error": f"{type(ex).__name__}: {ex}"}
        eid = uuid.uuid4().hex[:12]
        with self._jobs_lock:
            for old in [k for k, v in self._exports.items() if v["session"].state in ("done", "error", "cancelled")]:
                self._exports.pop(old, None)
            self._exports[eid] = {"session": sess, "song_id": song_id, "folder": folder, "path": out}
        self._exported.add(os.path.normcase(os.path.abspath(out)))
        return {"ok": True, "id": eid, "url": self._server.base + "upload/" + eid + "/", "path": out}

    def _on_upload(self, eid: str, part: str, query: dict, body: bytes) -> bool:
        x = self._exports.get(eid)
        if not x:
            return False
        if part == "video":
            x["session"].add_video(body)
        elif part == "audio":
            x["session"].add_audio(body, int(query.get("sr") or 48000))
        else:
            return False
        return True

    def export_finish(self, eid: str, audio: str = "piano"):
        x = self._exports.get(eid)
        if not x:
            return {"ok": False, "error": "Unknown export."}
        sess = x["session"]
        e = self._lib.get(x["song_id"]) or {}
        offset = e.get("audio_offset")
        if offset is None:
            try:
                with open(os.path.join(x["folder"], "song.json"), encoding="utf-8") as f:
                    offset = json.load(f).get("audio_offset")
            except (OSError, ValueError):
                offset = None

        def run():
            try:
                sess.finish(audio if audio in ("piano", "original", "none") else "none",
                            x["folder"], float(offset or 0.0), log=_safe_print)
            except Exception as ex:  # noqa: BLE001 - reported through export_status
                self.client_error(f"export failed: {sess.error or ex}")
        threading.Thread(target=run, daemon=True, name="s2s-export").start()
        return {"ok": True}

    def export_status(self, eid: str):
        x = self._exports.get(eid)
        if not x:
            return {"state": "unknown"}
        s = x["session"]
        return {"state": s.state, "progress": round(s.progress, 3), "error": s.error,
                "path": x["path"] if s.state == "done" else None,
                "size": os.path.getsize(x["path"]) if s.state == "done" and os.path.exists(x["path"]) else None}

    def export_cancel(self, eid: str):
        x = self._exports.pop(eid, None)
        if x:
            x["session"].cancel()
        return {"ok": True}

    def reveal_file(self, path: str):
        """Show a file the app wrote (an exported video) in Explorer."""
        p = os.path.abspath(path or "")
        if os.path.normcase(p) not in self._exported or not os.path.exists(p):
            return {"ok": False}
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", p])
        else:
            self._open(os.path.dirname(p))
        return {"ok": True}

    def open_file(self, path: str):
        p = os.path.abspath(path or "")
        if os.path.normcase(p) not in self._exported or not os.path.exists(p):
            return {"ok": False}
        self._open(p)
        return {"ok": True}

    # ---------------------------------------------------------- diagnostics
    def client_error(self, line: str):
        """Front-end errors (window.onerror, rejected promises, console.error):
        printed to the terminal and appended to app.log next to the library."""
        line = str(line)[:4000]
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            print(f"[app] {line}", file=sys.stderr, flush=True)
        except Exception:  # noqa: BLE001 - e.g. an emoji on a cp1252 console
            pass
        try:
            d = os.path.dirname(self._lib.index_path)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "app.log"), "a", encoding="utf-8") as f:
                f.write(f"{stamp} {line}\n")
        except OSError:
            pass
        return True

    # --------------------------------------------------------------- window
    def win_minimize(self):
        self._window.minimize()

    def win_maximize(self):
        self._window.maximize()

    def win_toggle_fullscreen(self):
        self._window.toggle_fullscreen()
        self._fullscreen = not self._fullscreen
        return self._fullscreen

    def win_set_fullscreen(self, on: bool):
        if bool(on) != self._fullscreen:
            return self.win_toggle_fullscreen()
        return self._fullscreen

    def win_close(self):
        if self._job and self._job.state == "running":
            self._job.cancel.set()
        self._window.destroy()
