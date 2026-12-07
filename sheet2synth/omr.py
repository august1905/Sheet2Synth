"""Read sheet-music images into MusicXML: Audiveris (free, open-source OMR,
run in batch mode) or the homemade reader (sheet2synth.reader).

Engines (run(engine=...), the --engine option, or $S2S_OMR_ENGINE):
- "audiveris": Audiveris reads every system; the sheet check reads systems
  with bars that don't add up again with other Audiveris settings.
- "reader": the homemade reader reads every system (seconds, no Java).
- "both": the reader reads every system; the sheet check has Audiveris read
  the systems with bars that don't add up, and takes those bars from it
  where its reading adds up.
An engine that can't run here (no Audiveris installed, no reader model)
falls back to the other."""
import glob
import os
import shutil
import subprocess
import sys
import time

ENGINES = ("audiveris", "reader", "both")
# the reader: on the 8 test songs (Dec 2026) 116 bars that don't add up vs
# Audiveris's 314, 88.0% of sheet notes heard as written vs 79.3%, 8x faster;
# "both" was no better than the reader alone and 5x slower
DEFAULT_ENGINE = "reader"

CANDIDATES = [
    r"C:\Program Files\Audiveris\Audiveris.exe",
    r"C:\Program Files\Audiveris\bin\Audiveris.bat",
    r"C:\Program Files (x86)\Audiveris\Audiveris.exe",
    "/Applications/Audiveris.app/Contents/MacOS/Audiveris",
    "/opt/audiveris/bin/Audiveris",
    "/usr/bin/audiveris",
]


def find_audiveris():
    env = os.environ.get("AUDIVERIS")
    if env and os.path.exists(env):
        return env
    for name in ("Audiveris", "audiveris"):
        p = shutil.which(name)
        if p:
            return p
    for c in CANDIDATES:
        if os.path.exists(c):
            return c
    for pat in (r"C:\Program Files\Audiveris*\**\Audiveris*.exe",
                os.path.expanduser("~/AppData/Local/Programs/Audiveris*/**/Audiveris*.exe")):
        hits = glob.glob(pat, recursive=True)
        if hits:
            return hits[0]
    return None


def reader_available():
    """Is the homemade reader's model here?"""
    try:
        from . import reader
        return reader.available()
    except Exception:   # noqa: BLE001 - a broken install falls back to Audiveris
        return False


def resolve_engine(engine=None, log=print):
    """The engine to use: the one asked for (else $S2S_OMR_ENGINE, else
    DEFAULT_ENGINE) if it can run here, else the other one."""
    e = (engine or os.environ.get("S2S_OMR_ENGINE") or DEFAULT_ENGINE).strip().lower()
    if e not in ENGINES:
        raise ValueError(f"unknown OMR engine {e!r} (choose from {', '.join(ENGINES)})")
    has_aud = find_audiveris() is not None
    if e in ("reader", "both") and not reader_available():
        if has_aud:
            log("the reader's model is missing: reading the sheet with Audiveris")
            return "audiveris"
    elif e == "audiveris" and not has_aud and reader_available():
        log("Audiveris not found: reading the sheet with the built-in reader")
        return "reader"
    elif e == "both" and not has_aud:
        log("Audiveris not found: the sheet check uses the reader only")
        return "reader"
    return e


def read(images, out_dir, log=print, progress=None, check=None, state=None):
    """The homemade reader on each image, in order; returns {image: [musicxml]}
    ([] = failed) like run(). state (a dict, updated in place) carries
    clefs, key, time, ties and ottava lines from one image to the next.
    progress(done, total) after each image."""
    from . import reader
    n = len(images)

    def prog(frac, detail=""):
        if progress:
            progress(int(round(frac * n)), n)
    return reader.read_images(images, out_dir, log=log, check=check, progress=prog, state=state)


def _kill(proc):
    if sys.platform == "win32":  # the launcher starts java: kill the whole tree
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        proc.kill()
    proc.wait()


def _arg_safe(s):
    """Can this path reach Audiveris (Java) intact on the command line? On
    Windows, arguments pass through the ANSI code page: characters outside it
    (emoji in a video title, CJK on a Western system, ...) arrive as '?'."""
    if sys.platform != "win32":
        return True
    try:
        s.encode("mbcs", "strict")
        return True
    except UnicodeEncodeError:
        return False


def _stage_dir():
    import tempfile
    base = tempfile.gettempdir()
    if not _arg_safe(base):  # e.g. a user name the code page can't spell
        base = os.path.join(os.environ.get("SystemDrive", "C:") + os.sep, "ProgramData")
    return tempfile.mkdtemp(prefix="s2s_omr_", dir=base)


def _scaled_copies(images, folder, scale):
    """The images resized by `scale` into `folder` (same file names)."""
    import cv2
    import numpy as np
    from .video import imwrite
    os.makedirs(folder, exist_ok=True)
    out = []
    for p in images:
        img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        q = os.path.join(folder, os.path.basename(p))
        imwrite(q, img)
        out.append(q)
    return out


def run(images, out_dir, log=print, batch=25, timeout_per_image=240, progress=None,
        check=None, scale=1.0, switches=()):
    """OMR each image; returns {image_path: [mxl paths]} (empty = failed).
    progress(done, total) after each batch; check() may raise to cancel.
    scale: read the images resized (1.5: a faint staff line or barline is
    found); switches: Audiveris processing switches to turn on (smallHeads,
    smallBeams: grace notes)."""
    exe = find_audiveris()
    if not exe:
        raise RuntimeError(
            "Audiveris not found. Install it (free) from "
            "https://github.com/Audiveris/audiveris/releases or set AUDIVERIS=path")
    os.makedirs(out_dir, exist_ok=True)
    if scale != 1.0:
        src = dict(zip(_scaled_copies(images, os.path.join(out_dir, "in"), scale), images))
        res = run(list(src), out_dir, log, batch, timeout_per_image, progress, check, 1.0, switches)
        return {src[k]: v for k, v in res.items()}
    consts = []
    for sw in switches:
        consts += ["-constant", f"org.audiveris.omr.sheet.ProcessingSwitches.{sw}=true"]
    result = {}
    for i in range(0, len(images), batch):
        part = images[i:i + batch]
        run_imgs, run_out, stage = part, out_dir, None
        if not all(_arg_safe(p) for p in part + [out_dir]):
            # the song folder's name can't be passed to Audiveris: run it in a
            # plain temporary folder and copy its output back
            stage = _stage_dir()
            run_out = os.path.join(stage, "omr")
            os.makedirs(run_out)
            run_imgs = []
            for img in part:
                run_imgs.append(os.path.join(stage, os.path.basename(img)))
                shutil.copy2(img, run_imgs[-1])
        cmd = [exe, "-batch", "-export", "-output", run_out] + consts + ["--"] + run_imgs
        log(f"OMR {i + 1}-{i + len(part)} of {len(images)}")
        try:
            with open(os.path.join(out_dir, "audiveris.log"), "ab") as lf:
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                        if sys.platform == "win32" else 0)
                t0 = time.time()
                while proc.poll() is None:
                    try:
                        if check:
                            check()
                    except BaseException:
                        _kill(proc)
                        raise
                    if time.time() - t0 > 60 + timeout_per_image * len(part):
                        _kill(proc)
                        log("OMR timed out on a batch; continuing")
                        break
                    time.sleep(0.3)
            if stage:
                shutil.copytree(run_out, out_dir, dirs_exist_ok=True)
        finally:
            if stage:
                shutil.rmtree(stage, ignore_errors=True)
        for img in part:
            stem = os.path.splitext(os.path.basename(img))[0]
            hits = []
            for d in (out_dir, os.path.join(out_dir, stem)):
                one = os.path.join(d, stem + ".mxl")
                if os.path.exists(one):
                    hits = [one]
                    break
                hits = sorted(glob.glob(os.path.join(glob.escape(d), stem + ".mvt*.mxl")),
                              key=lambda x: int(x.rsplit(".mvt", 1)[1].split(".")[0]))
                if hits:
                    break
            result[img] = hits
        if progress:
            progress(i + len(part), len(images))
    return result
