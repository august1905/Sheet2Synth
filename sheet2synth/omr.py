"""Run Audiveris (free, open-source OMR) in batch mode."""
import glob
import os
import shutil
import subprocess
import sys
import time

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


def run(images, out_dir, log=print, batch=25, timeout_per_image=240, progress=None,
        check=None):
    """OMR each image; returns {image_path: [mxl paths]} (empty = failed).
    progress(done, total) after each batch; check() may raise to cancel."""
    exe = find_audiveris()
    if not exe:
        raise RuntimeError(
            "Audiveris not found. Install it (free) from "
            "https://github.com/Audiveris/audiveris/releases or set AUDIVERIS=path")
    os.makedirs(out_dir, exist_ok=True)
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
        cmd = [exe, "-batch", "-export", "-output", run_out, "--"] + run_imgs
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
