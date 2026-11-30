"""Tests for sheet2synth.library (persistent song index)."""
import json
import os
import time

import pytest

from sheet2synth import library as L


def _midi(path, seconds=2.0):
    import mido
    mf = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr.append(mido.Message("note_on", note=60, velocity=80, time=0))
    tr.append(mido.Message("note_off", note=60, velocity=0, time=int(seconds * 960)))
    mf.save(path)


def make_legacy(root, name, bpm=177):
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, "work", "chunks"))
    _midi(os.path.join(d, "synthesia.mid"))
    with open(os.path.join(d, "work", "info.json"), "w") as f:
        json.dump({"bpm": bpm, "key_fifths": 1, "time": [4, 4], "measures": 147, "notes": 3267}, f)
    for n in ("chunk_0002.png", "chunk_0001.png", "chunk_0001_p.png"):
        open(os.path.join(d, "work", "chunks", n), "wb").close()
    open(os.path.join(d, "score.musicxml"), "w").close()
    return d


def make_new(root, name, **song):
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, "work"))
    _midi(os.path.join(d, "synthesia.mid"))
    open(os.path.join(d, "work", "audio.m4a"), "wb").close()
    open(os.path.join(d, "work", "thumb.jpg"), "wb").close()
    data = {"schema": 1, "title": "Sunny", "source": "https://www.youtube.com/watch?v=abcdefghijk",
            "created": "2026-11-12T14:03:00", "duration": 212.4, "bpm": 88, "key_fifths": 1,
            "time": [4, 4], "measures": 147, "notes": 3267, "aligned": True,
            "align": {"onset_f1_50ms": 0.97, "matched": 3190, "score_notes": 3267},
            "audio": "work/audio.m4a", "thumbnail": "work/thumb.jpg",
            "files": {"midi": "synthesia.mid", "player": "player.html"}}
    data.update(song)
    with open(os.path.join(d, "song.json"), "w") as f:
        json.dump(data, f)
    return d


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "Sheet2Synth"
    root.mkdir()
    return str(root), str(tmp_path / "appdata" / "library.json")


def test_imports_legacy_folders_and_ignores_non_songs(env):
    root, idx = env
    legacy = make_legacy(root, "Sunny Pierre-Yves Plat (Piano Transcription)")
    for skip in ("_dev", "sheet2synth", "docs", "tests", ".git"):
        os.makedirs(os.path.join(root, skip))
        _midi(os.path.join(root, skip, "synthesia.mid"))
    os.makedirs(os.path.join(root, "half-finished", "work"))       # no synthesia.mid
    lib = L.Library(idx, root).startup()
    songs = lib.list()
    assert [s["path"] for s in songs] == [legacy]
    s = songs[0]
    assert s["title"] == "Sunny Pierre-Yves Plat (Piano Transcription)"   # folder name fallback
    assert s["bpm"] == 177 and s["key_fifths"] == 1 and s["time"] == [4, 4]
    assert s["aligned"] is False and s["align"] is None and s["legacy"] is True
    assert s["thumbnail"] == "work/chunks/chunk_0001.png"
    assert s["duration"] == pytest.approx(2.0, abs=0.05)                 # from the MIDI
    assert s["files"]["score"] == "score.musicxml" and "player" not in s["files"]
    assert s["missing"] is False and s["can_realign"] is False
    assert os.path.isfile(idx)


def test_imports_song_json_metadata(env):
    root, idx = env
    d = make_new(root, "Sunny folder")
    os.makedirs(os.path.join(d, "work", "omr"))
    open(os.path.join(d, "work", "score_notes.json"), "w").close()
    s = L.Library(idx, root).startup().list()[0]
    assert s["title"] == "Sunny" and s["bpm"] == 88 and s["duration"] == 212.4
    assert s["aligned"] is True and s["align"]["onset_f1_50ms"] == 0.97
    assert s["audio"] == "work/audio.m4a" and s["thumbnail"] == "work/thumb.jpg"
    assert s["source"].startswith("https://www.youtube.com/")
    assert s["can_realign"] is True
    assert "player" not in s["files"]          # listed in song.json but not on disk


def test_refreshes_when_song_json_changes(env):
    root, idx = env
    d = make_new(root, "Song")
    lib = L.Library(idx, root).startup()
    assert lib.refresh() == []
    p = os.path.join(d, "song.json")
    data = json.load(open(p))
    data.update(title="Sunny (realigned)", align={"onset_f1_50ms": 0.99})
    with open(p, "w") as f:
        json.dump(data, f)
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    changed = lib.refresh()
    assert changed == [L.song_id(d)]
    s = lib.list()[0]
    assert s["title"] == "Sunny (realigned)" and s["align"]["onset_f1_50ms"] == 0.99
    # persisted: a fresh instance sees the refreshed metadata without re-reading
    assert L.Library(idx, root).list()[0]["title"] == "Sunny (realigned)"


def test_cache_from_older_app_version_is_reread(env):
    """Regression: entries cached before read_meta() gained a field (audio_offset)
    kept the old metadata forever, because the song's files never changed."""
    root, idx = env
    make_new(root, "Song", audio_offset=9.62)
    L.Library(idx, root).startup()
    data = json.load(open(idx, encoding="utf-8"))          # simulate the older version's cache
    for e in data["songs"]:
        e["meta"].pop("audio_offset")
        e["sig"].pop("v")
    with open(idx, "w", encoding="utf-8") as f:
        json.dump(data, f)
    lib = L.Library(idx, root)
    assert "audio_offset" not in lib.list()[0]
    assert lib.refresh() == [lib.list()[0]["id"]]
    assert lib.list()[0]["audio_offset"] == 9.62


def test_legacy_folder_gains_song_json(env):
    root, idx = env
    d = make_legacy(root, "Old")
    lib = L.Library(idx, root).startup()
    assert lib.list()[0]["aligned"] is False
    time.sleep(0.01)
    with open(os.path.join(d, "song.json"), "w") as f:
        json.dump({"schema": 1, "title": "Old, now aligned", "aligned": True,
                   "align": {"onset_f1_50ms": 0.9}}, f)
    lib.refresh()
    s = lib.list()[0]
    assert s["title"] == "Old, now aligned" and s["aligned"] is True and s["legacy"] is False


def test_atomic_save_keeps_old_file_on_failure(env, monkeypatch):
    root, idx = env
    make_legacy(root, "A")
    lib = L.Library(idx, root).startup()
    before = open(idx, encoding="utf-8").read()
    data = json.loads(before)
    assert data["schema"] == L.SCHEMA and len(data["songs"]) == 1

    make_legacy(root, "B")

    def boom(obj, f, **k):        # half-written file, then the disk fills up
        f.write('{"schema": 1, "songs": [')
        raise OSError("disk full")
    monkeypatch.setattr(L.json, "dump", boom)
    with pytest.raises(OSError):
        lib.scan_root()
    monkeypatch.undo()
    assert open(idx, encoding="utf-8").read() == before            # untouched
    assert [n for n in os.listdir(os.path.dirname(idx)) if n.endswith(".tmp")] == []


def test_corrupt_index_is_backed_up(env):
    root, idx = env
    os.makedirs(os.path.dirname(idx))
    with open(idx, "w") as f:
        f.write("{not json")
    lib = L.Library(idx, root)
    assert lib.list() == []
    assert os.path.isfile(idx + ".corrupt")


def test_newer_schema_is_refused(env):
    root, idx = env
    os.makedirs(os.path.dirname(idx))
    with open(idx, "w") as f:
        json.dump({"schema": L.SCHEMA + 1, "songs": []}, f)
    with pytest.raises(RuntimeError):
        L.Library(idx, root)


def test_missing_folder_and_relink(env, tmp_path):
    root, idx = env
    d = make_legacy(root, "Moved")
    lib = L.Library(idx, root).startup()
    sid = lib.list()[0]["id"]
    new = str(tmp_path / "elsewhere" / "Moved")
    os.makedirs(os.path.dirname(new))
    os.rename(d, new)
    s = lib.list()[0]
    assert s["missing"] is True and s["can_realign"] is False
    with pytest.raises(ValueError):
        lib.relink(sid, str(tmp_path))                    # not a song folder
    s = lib.relink(sid, new)
    assert s["missing"] is False and s["path"] == new
    assert len(lib.list()) == 1


def test_remove_is_index_only_and_sticky(env):
    root, idx = env
    d = make_legacy(root, "Keep files")
    lib = L.Library(idx, root).startup()
    sid = lib.list()[0]["id"]
    assert lib.remove(sid) is True
    assert lib.list() == [] and os.path.isfile(os.path.join(d, "synthesia.mid"))
    assert L.Library(idx, root).startup().list() == []    # auto-import skips removed songs
    lib2 = L.Library(idx, root)
    lib2.add(d)                                           # explicit add brings it back
    assert len(L.Library(idx, root).startup().list()) == 1
    assert lib.remove("nope") is False


def test_trash_uses_send2trash(env, monkeypatch):
    root, idx = env
    d = make_legacy(root, "Bye")
    lib = L.Library(idx, root).startup()
    sent = []
    import send2trash
    monkeypatch.setattr(send2trash, "send2trash", lambda p: sent.append(p))
    assert lib.trash(lib.list()[0]["id"]) is True
    assert sent == [d] and lib.list() == []


def test_trash_refuses_non_song_folder(env, monkeypatch):
    root, idx = env
    d = make_legacy(root, "Weird")
    lib = L.Library(idx, root).startup()
    os.remove(os.path.join(d, "synthesia.mid"))
    import send2trash
    monkeypatch.setattr(send2trash, "send2trash", lambda p: pytest.fail("must not trash"))
    with pytest.raises(ValueError):
        lib.trash(lib.list()[0]["id"])


def test_lookup_by_id_and_path(env):
    root, idx = env
    d = make_legacy(root, "Look")
    lib = L.Library(idx, root).startup()
    sid = L.song_id(d)
    assert lib.path_of(sid) == d
    assert lib.path_of(d) == d
    assert lib.ids_to_paths() == {sid: d}


def test_default_index_path_uses_appdata(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert L.default_index_path() == os.path.join(str(tmp_path), "Sheet2Synth", "library.json")
