"""Persistent library of every song Sheet2Synth has transcribed.

The index lives at ``%APPDATA%\\Sheet2Synth\\library.json`` (``~/.sheet2synth`` elsewhere).
Entries are keyed by the song folder's absolute path and cache the song's metadata
(``song.json``, or ``work/info.json`` + folder name for folders made by older versions,
see docs/CONTRACTS.md section 1). The cache is refreshed whenever the metadata files change.

Removing a song from the library only touches the index. ``trash()`` sends the folder to
the Recycle Bin (send2trash) and never deletes permanently.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import tempfile
import threading
from datetime import datetime

SCHEMA = 1
# Bump when read_meta() gains or changes fields: cached entries made by an older
# version are then re-read once (their files didn't change, so nothing else would).
META_VERSION = 5   # 2: audio_offset, 3: first_bar, 4: source_kind / recording / pages, 5: checked values
INDEX_NAME = "library.json"
SONG_MARKER = "synthesia.mid"
# Folders under the output root that are never songs.
IGNORED_DIRS = {"_dev", "sheet2synth", "docs", "tests", ".git", "__pycache__", "node_modules"}
AUDIO_EXTS = (".m4a", ".webm", ".opus", ".wav", ".mp3", ".ogg", ".flac", ".aac")


def default_root() -> str:
    """Default output root, where conversions land (``~/Sheet2Synth``)."""
    return os.path.join(os.path.expanduser("~"), "Sheet2Synth")


def default_index_path() -> str:
    base = os.environ.get("APPDATA")
    if base:
        return os.path.join(base, "Sheet2Synth", INDEX_NAME)
    return os.path.join(os.path.expanduser("~"), ".sheet2synth", INDEX_NAME)


def norm_key(path: str) -> str:
    """Stable dictionary key for a folder path (absolute, normalized, case-folded on Windows)."""
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def song_id(path: str) -> str:
    return hashlib.sha1(norm_key(path).encode("utf-8")).hexdigest()[:12]


def _now_iso() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _sig(path):
    """(mtime_ns, size) of a file, or None when it doesn't exist."""
    try:
        st = os.stat(path)
        return [st.st_mtime_ns, st.st_size]
    except OSError:
        return None


def meta_signature(folder: str) -> dict:
    """Fingerprint of the files metadata is read from; a change triggers a refresh."""
    return {"v": META_VERSION,
            "song": _sig(os.path.join(folder, "song.json")),
            "info": _sig(os.path.join(folder, "work", "info.json")),
            "midi": _sig(os.path.join(folder, SONG_MARKER))}


# what each of a song's openable files may be: song.json can come from someone
# else, and "open" hands the file to Windows
FILE_TYPES = {"midi": (".mid", ".midi"), "player": (".html",), "score": (".musicxml", ".mxl", ".xml"),
              "tab": (".txt",)}


def inside(folder, rel):
    """Path of the existing file ``rel`` in ``folder``; None if it is missing or names
    anything outside (absolute, drive, UNC, "..", a link out). Bad names are refused
    before the disk or a network share is touched."""
    if not rel or not isinstance(rel, str) or "\x00" in rel or ":" in rel or rel[0] in "/\\":
        return None
    parts = rel.replace("\\", "/").split("/")
    if ".." in parts:
        return None
    path = os.path.join(folder, *parts)
    if not os.path.isfile(path):
        return None
    root, real = (os.path.normcase(os.path.realpath(p)) for p in (folder, path))
    return path if real.startswith(root.rstrip(os.sep) + os.sep) else None


def song_file(folder, key, rel):
    """inside(), for one of the song's openable files: only with its own file type."""
    if not isinstance(rel, str) or not rel.lower().endswith(FILE_TYPES.get(key, ())):
        return None
    return inside(folder, rel)


def _rel_if_exists(folder, rel):
    return rel.replace("\\", "/") if inside(folder, rel) else None


def _num(v, default=None):
    """v if it is a finite number, else default (the page shows these as they are)."""
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 1e12
    return v if ok else default


def _str(v):
    return v if isinstance(v, str) else None


def find_audio(folder: str):
    for p in sorted(glob.glob(os.path.join(glob.escape(folder), "work", "audio.*"))):
        if p.lower().endswith(AUDIO_EXTS) and os.path.isfile(p):
            return "work/" + os.path.basename(p)
    return None


def find_thumbnail(folder: str):
    if os.path.isfile(os.path.join(folder, "work", "thumb.jpg")):
        return "work/thumb.jpg"
    chunks = sorted(glob.glob(os.path.join(glob.escape(folder), "work", "chunks", "chunk_*.png")))
    plain = [c for c in chunks if re.fullmatch(r"chunk_\d+\.png", os.path.basename(c))]
    for c in (plain or chunks)[:1]:
        return "work/chunks/" + os.path.basename(c)
    return None


def midi_duration(path: str):
    try:
        import mido
        return round(float(mido.MidiFile(path).length), 2)
    except Exception:
        return None


def read_meta(folder: str) -> dict:
    """Normalized metadata for a song folder (song.json, else legacy fallback)."""
    folder = os.path.abspath(folder)
    song = _read_json(os.path.join(folder, "song.json"))
    info = _read_json(os.path.join(folder, "work", "info.json")) or {}
    if not isinstance(song, dict):
        song = None
    src = song if song is not None else info
    midi_path = os.path.join(folder, SONG_MARKER)

    created = _str(src.get("created")) if song else None
    if not created:
        try:
            created = datetime.fromtimestamp(os.path.getmtime(midi_path)).replace(
                microsecond=0).isoformat()
        except OSError:
            created = None
    duration = _num(src.get("duration")) if song else None
    if duration is None and os.path.isfile(midi_path):
        duration = midi_duration(midi_path)

    files = {"midi": SONG_MARKER, "player": "player.html", "score": "score.musicxml",
             "tab": "guitar_tab.txt"}
    if song and isinstance(song.get("files"), dict):
        files.update({k: v for k, v in song["files"].items() if isinstance(v, str)})
    files = {k: v for k, v in files.items() if song_file(folder, k, v)}

    time_sig = src.get("time")
    if not (isinstance(time_sig, (list, tuple)) and len(time_sig) == 2
            and all(_num(v) is not None for v in time_sig)):
        time_sig = None
    aligned = bool(song.get("aligned")) if song else False
    align = song.get("align") if (song and aligned and isinstance(song.get("align"), dict)) else None
    audio = (_rel_if_exists(folder, song.get("audio")) if song else None) or find_audio(folder)
    thumb = (_rel_if_exists(folder, song.get("thumbnail")) if song else None) or find_thumbnail(folder)

    return {
        "title": (_str(song.get("title")) if song else None) or os.path.basename(folder),
        "source": _str(src.get("source")) if song else None,
        "created": created,
        "duration": duration,
        "bpm": _num(src.get("bpm")),
        "key_fifths": _num(src.get("key_fifths")),
        "time": list(time_sig) if time_sig else None,
        "measures": _num(src.get("measures")),
        "notes": _num(src.get("notes")),
        "aligned": aligned,
        "align": align,
        "audio": audio,
        "audio_offset": float(_num((song or {}).get("audio_offset"), 0.0)),
        "first_bar": _num((song or {}).get("first_bar")),   # sheet number of MIDI bar 1 (None: unknown)
        "source_kind": (song or {}).get("source_kind") or ("youtube" if re.match(r"(?i)https?://", str((song or {}).get("source") or "")) else ("video" if song and song.get("source") else None)),
        "recording": (song or {}).get("recording"),
        "pages": _num((song or {}).get("pages")),
        "thumbnail": thumb,
        "files": files,
        "legacy": song is None,
    }


def is_song_folder(folder: str) -> bool:
    return os.path.isfile(os.path.join(folder, SONG_MARKER))


def can_realign(folder: str) -> bool:
    return (os.path.isfile(os.path.join(folder, "work", "score_notes.json"))
            and find_audio(folder) is not None)


def atomic_write_json(path: str, data) -> None:
    """Write JSON so readers only ever see the old or the new complete file."""
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".library-", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


class Library:
    def __init__(self, index_path: str | None = None, root: str | None = None):
        self.index_path = index_path or default_index_path()
        self.root = root or default_root()
        self._lock = threading.RLock()
        self.entries: dict[str, dict] = {}   # norm_key -> entry
        self.ignored: set[str] = set()       # norm_keys removed by the user (skip auto-import)
        self.load()

    # ----- persistence -------------------------------------------------
    def load(self) -> None:
        with self._lock:
            data = _read_json(self.index_path)
            self.entries, self.ignored = {}, set()
            if not isinstance(data, dict):
                if os.path.exists(self.index_path):   # corrupt: keep a copy, start fresh
                    try:
                        os.replace(self.index_path, self.index_path + ".corrupt")
                    except OSError:
                        pass
                return
            if int(data.get("schema", 0)) > SCHEMA:
                raise RuntimeError(f"library index {self.index_path} is from a newer version")
            for e in data.get("songs", []):
                if isinstance(e, dict) and e.get("path"):
                    e.setdefault("id", song_id(e["path"]))
                    e.setdefault("meta", {})
                    self.entries[norm_key(e["path"])] = e
            self.ignored = {norm_key(p) for p in data.get("ignored", []) if isinstance(p, str)}

    def save(self) -> None:
        with self._lock:
            songs = sorted(self.entries.values(), key=lambda e: e.get("added") or "")
            atomic_write_json(self.index_path, {
                "schema": SCHEMA, "root": self.root, "saved": _now_iso(),
                "songs": songs, "ignored": sorted(self.ignored)})

    # ----- mutations ---------------------------------------------------
    def add(self, folder: str, save: bool = True) -> dict:
        """Add (or refresh) a song folder. Explicit adds clear a previous removal."""
        folder = os.path.abspath(folder)
        key = norm_key(folder)
        with self._lock:
            self.ignored.discard(key)
            e = self.entries.get(key)
            if e is None:
                e = {"id": song_id(folder), "path": folder, "added": _now_iso()}
                self.entries[key] = e
            e["path"] = folder
            e["meta"] = read_meta(folder)
            e["sig"] = meta_signature(folder)
            if save:
                self.save()
            return self._public(e)

    def scan_root(self, root: str | None = None, save: bool = True) -> list[str]:
        """Auto-import every song folder directly under the output root. Returns new ids."""
        root = root or self.root
        new = []
        try:
            names = sorted(os.listdir(root))
        except OSError:
            return new
        with self._lock:
            for name in names:
                if name in IGNORED_DIRS or name.startswith((".", "_")):
                    continue
                folder = os.path.join(root, name)
                key = norm_key(folder)
                if key in self.entries or key in self.ignored:
                    continue
                if os.path.isdir(folder) and is_song_folder(folder):
                    new.append(self.add(folder, save=False)["id"])
            if new and save:
                self.save()
        return new

    def refresh(self, save: bool = True) -> list[str]:
        """Re-read metadata of entries whose song.json / info.json / MIDI changed."""
        changed = []
        with self._lock:
            for e in self.entries.values():
                if not os.path.isdir(e["path"]):
                    continue
                sig = meta_signature(e["path"])
                if sig != e.get("sig"):
                    e["meta"] = read_meta(e["path"])
                    e["sig"] = sig
                    changed.append(e["id"])
            if changed and save:
                self.save()
        return changed

    def remove(self, ident: str, save: bool = True) -> bool:
        """Remove from the index only (files untouched); auto-import will skip it."""
        with self._lock:
            key = self._key(ident)
            if key is None:
                return False
            del self.entries[key]
            self.ignored.add(key)
            if save:
                self.save()
            return True

    def relink(self, ident: str, new_folder: str) -> dict:
        new_folder = os.path.abspath(new_folder)
        if not is_song_folder(new_folder):
            raise ValueError(f"{new_folder} has no {SONG_MARKER}")
        with self._lock:
            key = self._key(ident)
            if key is None:
                raise KeyError(ident)
            old = self.entries.pop(key)
            nkey = norm_key(new_folder)
            e = self.entries.get(nkey) or {"id": song_id(new_folder), "added": old.get("added")}
            self.entries[nkey] = e
            self.ignored.discard(nkey)
            e["path"] = new_folder
            e["meta"] = read_meta(new_folder)
            e["sig"] = meta_signature(new_folder)
            self.save()
            return self._public(e)

    def trash(self, ident: str) -> bool:
        """Send the song folder to the Recycle Bin, then drop it from the index."""
        from send2trash import send2trash
        with self._lock:
            key = self._key(ident)
            if key is None:
                return False
            path = self.entries[key]["path"]
            if os.path.exists(path):
                if not is_song_folder(path):   # refuse to recycle something that isn't a song
                    raise ValueError(f"{path} is not a Sheet2Synth song folder")
                send2trash(path)
            del self.entries[key]
            self.ignored.discard(key)
            self.save()
            return True

    # ----- queries -----------------------------------------------------
    def _key(self, ident: str):
        if ident in self.entries:
            return ident
        k = norm_key(ident) if (os.sep in ident or "/" in ident) else None
        if k and k in self.entries:
            return k
        for key, e in self.entries.items():
            if e.get("id") == ident:
                return key
        return None

    def get(self, ident: str):
        with self._lock:
            key = self._key(ident)
            return self.entries.get(key) if key else None

    def path_of(self, ident: str):
        e = self.get(ident)
        return e["path"] if e else None

    def _public(self, e: dict) -> dict:
        exists = os.path.isdir(e["path"]) and is_song_folder(e["path"])
        return {"id": e["id"], "path": e["path"], "added": e.get("added"),
                "missing": not exists,
                "can_realign": exists and can_realign(e["path"]),
                **(e.get("meta") or {})}

    def list(self) -> list[dict]:
        with self._lock:
            return [self._public(e) for e in self.entries.values()]

    def ids_to_paths(self) -> dict[str, str]:
        with self._lock:
            return {e["id"]: e["path"] for e in self.entries.values()}

    def startup(self) -> "Library":
        """Import legacy/new folders from the root and refresh changed metadata."""
        with self._lock:
            self.scan_root(save=False)
            self.refresh(save=False)
            self.save()
        return self
