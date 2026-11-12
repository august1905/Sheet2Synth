"""Run Audiveris (free, open-source OMR) in batch mode."""
import glob
import os
import shutil
import subprocess
import sys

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


def run(images, out_dir, log=print, batch=25, timeout_per_image=240):
    """OMR each image; returns {image_path: [mxl paths]} (empty = failed)."""
    exe = find_audiveris()
    if not exe:
        raise RuntimeError(
            "Audiveris not found. Install it (free) from "
            "https://github.com/Audiveris/audiveris/releases or set AUDIVERIS=path")
    os.makedirs(out_dir, exist_ok=True)
    result = {}
    for i in range(0, len(images), batch):
        part = images[i:i + batch]
        cmd = [exe, "-batch", "-export", "-output", out_dir, "--"] + part
        log(f"OMR {i + 1}-{i + len(part)} of {len(images)}")
        try:
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=60 + timeout_per_image * len(part),
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                           if sys.platform == "win32" else 0)
        except subprocess.TimeoutExpired:
            log("OMR timed out on a batch; continuing")
        for img in part:
            stem = os.path.splitext(os.path.basename(img))[0]
            hits = []
            for d in (out_dir, os.path.join(out_dir, stem)):
                one = os.path.join(d, stem + ".mxl")
                if os.path.exists(one):
                    hits = [one]
                    break
                hits = sorted(glob.glob(os.path.join(d, stem + ".mvt*.mxl")),
                              key=lambda x: int(x.rsplit(".mvt", 1)[1].split(".")[0]))
                if hits:
                    break
            result[img] = hits
    return result
