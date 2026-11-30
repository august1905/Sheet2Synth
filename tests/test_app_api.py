"""The js_api bridge: argv building, jobs with a fake pipeline, song actions."""
import argparse
import json
import os
import sys
import threading
import time
import types

import pytest

import sheet2synth
from sheet2synth import library as L
from sheet2synth.app import api as A


def test_helpers():
    assert A.youtube_id("https://www.youtube.com/watch?v=abcdefghijk&t=3") == "abcdefghijk"
    assert A.youtube_id("https://youtu.be/abcdefghijk") == "abcdefghijk"
    assert A.youtube_id("https://www.youtube.com/shorts/abcdefghijk") == "abcdefghijk"
    assert A.youtube_id("C:\\v.mp4") is None
    assert A.safe_folder_name('a/b:c*?"<>|d.') == "a b c d"
    assert A.safe_folder_name("CON") == "_CON"
    assert A.safe_folder_name("   ").startswith("Song ")


def test_unique_folder(tmp_path):
    (tmp_path / "Sunny").mkdir()
    (tmp_path / "Sunny (2)").mkdir()
    assert A.unique_folder(str(tmp_path), "Sunny") == str(tmp_path / "Sunny (3)")


def test_build_argv_only_known_flags():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("-o", "--out")
    for f in ("--key", "--time", "--bpm", "--swing", "--start", "--end"):
        ap.add_argument(f)
    ap.add_argument("--no-guitar", action="store_true")   # no --title / --no-align
    api = A.Api(types.SimpleNamespace(root="R"))
    argv = api.build_argv({"source": " https://youtu.be/abcdefghijk ", "key": "Eb", "time": "",
                           "bpm": "120", "swing": "0.62", "start": "30", "end": "",
                           "title": "T", "guitar": False, "align": False}, "OUT", ap)
    assert argv == ["https://youtu.be/abcdefghijk", "-o", "OUT", "--key", "Eb", "--bpm", "120",
                    "--swing", "0.62", "--start", "30", "--no-guitar"]
    ap.add_argument("--title")
    ap.add_argument("--no-align", action="store_true")
    argv = api.build_argv({"source": "x", "title": "T", "align": False}, "O", ap)
    assert argv[-3:] == ["--title", "T", "--no-align"]
    ap.parse_args(argv)


def test_call_supported_filters_kwargs():
    def old(args, log=print):
        return log
    assert A._call_supported(old, 1, log="L", progress="P", cancel="C") == "L"


@pytest.fixture
def fake_pipeline(monkeypatch):
    mod = types.ModuleType("sheet2synth.pipeline")

    class Cancelled(Exception):
        pass

    def build_parser():
        ap = argparse.ArgumentParser()
        ap.add_argument("source")
        ap.add_argument("-o", "--out")
        ap.add_argument("--title")
        ap.add_argument("--no-align", action="store_true")
        ap.add_argument("--no-guitar", action="store_true")
        return ap

    def run(args, log=print, progress=None, cancel=None):
        mod.calls.append(args)
        os.makedirs(os.path.join(args.out, "work"), exist_ok=True)
        for st in ("download", "frames", "omr", "transcribe", "align", "write"):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            progress(st, 0.5, st + " half")
            log(f"{st} ok")
            if mod.block:
                mod.block.wait(5)
        with open(os.path.join(args.out, "synthesia.mid"), "wb") as f:
            f.write(b"MThd")
        return {"title": args.title}

    def realign(out_dir, log=print, progress=None, cancel=None):
        progress("align", 1.0)
        mod.realigned.append(out_dir)

    mod.Cancelled, mod.build_parser, mod.run, mod.realign = Cancelled, build_parser, run, realign
    mod.calls, mod.realigned, mod.block = [], [], None
    monkeypatch.setitem(sys.modules, "sheet2synth.pipeline", mod)
    monkeypatch.setattr(sheet2synth, "pipeline", mod, raising=False)
    return mod


def wait_job(api, timeout=5):
    t = time.time()
    while time.time() - t < timeout:
        j = api.poll_job(0)
        if j and j["state"] != "running":
            return j
        time.sleep(0.02)
    raise AssertionError("job did not finish")


@pytest.fixture
def lib(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    return L.Library(str(tmp_path / "idx" / "library.json"), str(root))


def test_convert_job_adds_song(fake_pipeline, lib, tmp_path):
    video = tmp_path / "My Song.mp4"
    video.write_bytes(b"v")
    api = A.Api(lib)
    r = api.start_convert({"source": str(video), "align": False, "guitar": True})
    assert r["ok"]
    j = wait_job(api)
    assert j["state"] == "done", j
    out = os.path.join(lib.root, "My Song")
    assert fake_pipeline.calls[0].out == out and fake_pipeline.calls[0].no_align is True
    assert fake_pipeline.calls[0].title == "My Song"
    assert j["stages"]["write"] == 1.0 and j["stages"]["done"] == 1.0
    assert "omr ok" in j["logs"]
    assert j["result"]["path"] == out and j["song_id"] == L.song_id(out)
    assert [s["path"] for s in lib.list()] == [out]
    # second conversion of the same title gets its own folder
    api.start_convert({"source": str(video)})
    wait_job(api)
    assert fake_pipeline.calls[1].out == out + " (2)"


def test_convert_cancel(fake_pipeline, lib, tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"v")
    fake_pipeline.block = threading.Event()
    api = A.Api(lib)
    api.start_convert({"source": str(video)})
    q = api.start_convert({"source": str(video)})          # one job at a time: it queues
    assert q["ok"] and q["queued"] == 1
    assert api.unqueue(q["queue"][0]["id"])["queue"] == []
    assert api.cancel_job() is True
    fake_pipeline.block.set()
    j = wait_job(api)
    assert j["state"] == "cancelled"
    assert lib.list() == []
    assert os.listdir(lib.root) == []  # the half-made song folder is cleaned up
    # a retry gets the plain folder name again, not "v (2)"
    fake_pipeline.block = None
    api.start_convert({"source": str(video)})
    assert wait_job(api)["state"] == "done"
    assert fake_pipeline.calls[-1].out == os.path.join(lib.root, "v")


def test_shutdown_stops_a_running_job(fake_pipeline, lib, tmp_path, monkeypatch):
    """Regression: closing the window mid-conversion let Python exit before the
    job thread could kill Audiveris (a separate Java process)."""
    video = tmp_path / "v.mp4"
    video.write_bytes(b"v")
    stopped = threading.Event()

    def run(args, log=print, progress=None, cancel=None):
        os.makedirs(args.out)
        while not cancel.is_set():   # a long OMR batch
            time.sleep(0.01)
        time.sleep(0.2)              # killing the Java process tree takes a moment
        stopped.set()
        raise fake_pipeline.Cancelled()
    monkeypatch.setattr(fake_pipeline, "run", run)
    api = A.Api(lib)
    api.start_convert({"source": str(video)})
    assert api.shutdown(timeout=5) is True
    assert stopped.is_set() and api.poll_job(0)["state"] == "cancelled"
    assert os.listdir(lib.root) == []
    assert A.Api(lib).shutdown() is True        # nothing running: returns at once


def test_convert_error_cleans_up_and_logs(fake_pipeline, lib, tmp_path, monkeypatch, capsys):
    video = tmp_path / "boom.mp4"
    video.write_bytes(b"v")

    def run(args, log=print, progress=None, cancel=None):
        os.makedirs(os.path.join(args.out, "work", "chunks"))
        raise ValueError("resize blew up")
    monkeypatch.setattr(fake_pipeline, "run", run)
    api = A.Api(lib)
    api.start_convert({"source": str(video)})
    j = wait_job(api)
    assert j["state"] == "error" and "resize blew up" in j["error"]
    assert os.listdir(lib.root) == []
    log = open(os.path.join(os.path.dirname(lib.index_path), "app.log"), encoding="utf-8").read()
    assert "Traceback" in log and "ValueError: resize blew up" in log
    assert "convert job failed" in capsys.readouterr().err


def test_convert_validation(lib):
    api = A.Api(lib)
    assert api.start_convert({"source": ""})["ok"] is False
    assert "not found" in api.start_convert({"source": "C:\\nope\\x.mp4"})["error"]


def test_realign_job(fake_pipeline, lib):
    d = os.path.join(lib.root, "S")
    os.makedirs(os.path.join(d, "work"))
    for n in ("synthesia.mid", "work/score_notes.json", "work/audio.m4a"):
        open(os.path.join(d, n), "wb").close()
    lib.add(d)
    api = A.Api(lib)
    sid = L.song_id(d)
    assert api.start_realign(sid)["ok"]
    assert wait_job(api)["state"] == "done"
    assert fake_pipeline.realigned == [d]
    os.remove(os.path.join(d, "work", "audio.m4a"))
    assert api.start_realign(sid)["ok"] is False


def test_song_actions(lib, monkeypatch):
    d = os.path.join(lib.root, "S")
    os.makedirs(d)
    open(os.path.join(d, "synthesia.mid"), "wb").close()
    lib.add(d)
    sid = L.song_id(d)
    opened = []
    monkeypatch.setattr(A, "open_path", opened.append)
    api = A.Api(lib)
    assert api.open_midi(sid)["ok"] and opened[-1] == os.path.join(d, "synthesia.mid")
    assert api.open_folder(sid)["ok"] and opened[-1] == d
    assert api.open_score(sid)["ok"] is False                 # no score.musicxml
    s = api.list_songs()[0]
    assert s["id"] == sid and s["youtube_id"] is None
    assert api.remove_song(sid)["ok"] and api.list_songs() == []
    assert api.add_folder(d)["ok"] and len(api.list_songs()) == 1
    assert api.add_folder(lib.root)["ok"] is False


def test_song_urls_with_server(lib):
    from sheet2synth.app.server import FileServer
    d = os.path.join(lib.root, "S")
    os.makedirs(os.path.join(d, "work"))
    for n in ("synthesia.mid", "work/audio.m4a"):
        open(os.path.join(d, n), "wb").close()
    lib.add(d)
    s = FileServer(lambda i: lib.ids_to_paths().get(i), token="T").start()
    try:
        song = A.Api(lib, s).list_songs()[0]
        assert song["midi_url"] == s.base + f"song/{song['id']}/synthesia.mid"
        assert song["audio_url"].endswith("/work/audio.m4a")
        assert s.resolve(song["midi_url"].split(str(s.httpd.server_address[1]))[1])
    finally:
        s.stop()


def test_file_info_previews_local_videos(tmp_path):
    """The source card shows a frame and the length of a picked local video
    (it used to show a generic film icon)."""
    import cv2
    import numpy as np
    p = tmp_path / "Für Elise.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for k in range(30):
        w.write(np.full((48, 64, 3), 8 * k, np.uint8))
    w.release()
    fi = A.Api(None).file_info(str(p))
    assert fi["exists"] and fi["duration"] == 3.0
    assert fi["thumb"].startswith("data:image/jpeg;base64,")
    bad = tmp_path / "not a video.mp4"
    bad.write_bytes(b"garbage")
    fi = A.Api(None).file_info(str(bad))
    assert fi["exists"] and "thumb" not in fi


@pytest.fixture
def recycle(tmp_path, monkeypatch):
    """send2trash stand-in: 'recycled' folders move into tmp/bin."""
    import send2trash as s2t
    bin_ = tmp_path / "bin"
    bin_.mkdir()

    def fake(path):
        os.replace(path, bin_ / os.path.basename(path))
    monkeypatch.setattr(s2t, "send2trash", fake)
    return bin_


def _song(lib, name, source="https://www.youtube.com/watch?v=FkVSQYgU1J4"):
    d = os.path.join(lib.root, name)
    os.makedirs(os.path.join(d, "work"))
    with open(os.path.join(d, "synthesia.mid"), "wb") as f:
        f.write(b"OLD")
    with open(os.path.join(d, "song.json"), "w") as f:
        json.dump({"title": "Sunny (Piano Transcription)", "source": source}, f)
    return lib.add(d)


def test_reconvert_replaces_the_song_in_place(fake_pipeline, lib, recycle):
    """Re-convert runs the pipeline again from the song's source into a temporary
    folder, then swaps it in: same folder, same library entry, old version in the
    Recycle Bin. Lets pipeline fixes reach songs already in the library."""
    s = _song(lib, "Sunny")
    api = A.Api(lib)
    assert api._song_out(lib.list()[0])["can_reconvert"] is True
    r = api.start_reconvert(s["id"])
    assert r["ok"] and r["job"]["kind"] == "reconvert" and r["job"]["stage"] == "download"
    j = wait_job(api)
    assert j["state"] == "done", j
    call = fake_pipeline.calls[-1]
    assert call.source == "https://www.youtube.com/watch?v=FkVSQYgU1J4"
    assert call.title == "Sunny (Piano Transcription)"
    assert open(os.path.join(s["path"], "synthesia.mid"), "rb").read() == b"MThd"   # new version
    assert os.listdir(recycle) == ["Sunny"]                                          # old one
    assert open(recycle / "Sunny" / "synthesia.mid", "rb").read() == b"OLD"
    assert [x["id"] for x in lib.list()] == [s["id"]] and j["result"]["id"] == s["id"]
    assert sorted(os.listdir(lib.root)) == ["Sunny"]                                 # no debris


def test_reconvert_cancel_keeps_the_old_version(fake_pipeline, lib, recycle):
    s = _song(lib, "Sunny")
    fake_pipeline.block = threading.Event()
    api = A.Api(lib)
    api.start_reconvert(s["id"])
    api.cancel_job()
    fake_pipeline.block.set()
    assert wait_job(api)["state"] == "cancelled"
    assert open(os.path.join(s["path"], "synthesia.mid"), "rb").read() == b"OLD"
    assert sorted(os.listdir(lib.root)) == ["Sunny"] and os.listdir(recycle) == []


def test_reconvert_reuses_the_conversion_options(fake_pipeline, lib, recycle, tmp_path):
    video = tmp_path / "Clip.mp4"
    video.write_bytes(b"v")
    api = A.Api(lib)
    api.start_convert({"source": str(video), "align": False})
    assert wait_job(api)["state"] == "done"
    song = lib.list()[0]
    saved = json.load(open(os.path.join(song["path"], A.OPTIONS_FILE)))
    assert saved == {"source": str(video), "align": False}
    api.start_reconvert(song["id"])
    assert wait_job(api)["state"] == "done"
    assert fake_pipeline.calls[-1].no_align is True              # same options as before


def test_reconvert_needs_a_source(lib):
    api = A.Api(lib)
    old = _song(lib, "Legacy", source=None)
    gone = _song(lib, "Moved video", source=r"C:\nope\deleted video.mp4")
    for s in (old, gone):
        assert api._song_out(next(x for x in lib.list() if x["id"] == s["id"]))["can_reconvert"] is False
        r = api.start_reconvert(s["id"])
        assert r["ok"] is False and "no source" in r["error"]


def test_conversions_queue_and_run_one_after_another(fake_pipeline, lib, tmp_path):
    """Paste several links: the first converts, the rest wait in line and start
    on their own, one heavy job at a time; a failed or cancelled job hands over too."""
    vids = []
    for n in ("One", "Two", "Three"):
        v = tmp_path / f"{n}.mp4"
        v.write_bytes(b"v")
        vids.append(str(v))
    fake_pipeline.block = threading.Event()
    api = A.Api(lib)
    first = api.start_convert({"source": vids[0]})
    assert first["ok"] and "job" in first
    q2 = api.start_convert({"source": vids[1]})
    q3 = api.start_convert({"source": vids[2]})
    assert q2["queued"] == 1 and q3["queued"] == 2
    assert [x["title"] for x in api.queue()] == ["Two", "Three"]
    assert api.cancel_job() is True                       # cancelling #1 still hands over
    fake_pipeline.block.set()
    fake_pipeline.block = None
    t = time.time()
    while (len(fake_pipeline.calls) < 3 or api.poll_job(0)["state"] == "running") and time.time() - t < 5:
        time.sleep(0.02)
    assert [os.path.basename(c.out) for c in fake_pipeline.calls] == ["One", "Two", "Three"]
    # the UI can still read how #1 ended after the queue moved on ("latest" = the newest job)
    old = api.poll_job(0, first["job"]["id"])
    assert old["id"] == first["job"]["id"] and old["state"] == "cancelled"
    assert old["latest"] == api.poll_job(0)["id"] != old["id"]
    assert sorted(s["title"] for s in lib.list()) == ["Three", "Two"]   # #1 was cancelled
    assert api.queue() == []


def test_shutdown_drops_the_queue(fake_pipeline, lib, tmp_path):
    v = tmp_path / "a.mp4"
    v.write_bytes(b"v")
    fake_pipeline.block = threading.Event()
    api = A.Api(lib)
    api.start_convert({"source": str(v)})
    api.start_convert({"source": str(v)})
    fake_pipeline.block.set()
    assert api.shutdown(timeout=5)
    time.sleep(0.2)
    assert api.queue() == [] and len(fake_pipeline.calls) == 1


# ------------------------------------------------------------ sheet-music sources
def test_sheet_sources_pass_pages_and_recording_to_the_real_parser(tmp_path):
    """The app builds argv the real pipeline parser accepts: page files after the
    source, --recording for the performance to follow."""
    from sheet2synth import pipeline
    api = A.Api.__new__(A.Api)
    pages = [str(tmp_path / f"p{i}.png") for i in (1, 2, 3)]
    argv = api.build_argv({"source": pages[0], "more": pages[1:], "recording": "https://youtu.be/FkVSQYgU1J4",
                           "bpm": "88"}, str(tmp_path / "out"), pipeline.build_parser())
    args = pipeline.build_parser().parse_args(argv)
    assert args.source == pages[0] and args.more == pages[1:]
    assert args.recording == "https://youtu.be/FkVSQYgU1J4" and args.bpm == 88


def test_start_convert_checks_sheet_sources(fake_pipeline, lib, tmp_path):
    api = A.Api(lib)
    song = tmp_path / "take.mp3"
    song.write_bytes(b"a")
    r = api.start_convert({"source": str(song)})
    assert not r["ok"] and "needs sheet music" in r["error"]
    page = tmp_path / "page1.png"
    page.write_bytes(b"i")
    r = api.start_convert({"source": str(page), "more": [str(tmp_path / "gone.png")]})
    assert not r["ok"] and "gone.png" in r["error"]
    r = api.start_convert({"source": str(page), "recording": str(tmp_path / "missing.wav")})
    assert not r["ok"] and "Recording not found" in r["error"]


def test_sheet_song_reconverts_with_its_pages_and_recording(lib, tmp_path):
    """A song made from several pages + a recording (CLI or app) re-converts from
    all its pages and the same recording; a moved page file disables re-convert."""
    pages = [tmp_path / f"page{i}.jpg" for i in (1, 2)]
    for p in pages:
        p.write_bytes(b"i")
    d = tmp_path / "Song"
    (d / "work").mkdir(parents=True)
    (d / "song.json").write_text(json.dumps({"source": str(pages[0]), "more": [str(pages[1])],
                                             "recording": "https://youtu.be/FkVSQYgU1J4"}), encoding="utf-8")
    opts = A.reconvert_options(str(d))
    assert opts == {"source": str(pages[0]), "more": [str(pages[1])], "recording": "https://youtu.be/FkVSQYgU1J4"}
    pages[1].unlink()
    assert A.reconvert_options(str(d)) is None


def test_file_info_previews_sheet_files(tmp_path):
    from PIL import Image
    img = tmp_path / "page é.png"
    Image.new("L", (800, 1100), 255).save(img)
    pdf = tmp_path / "score.pdf"
    Image.new("L", (800, 1100), 255).save(pdf, save_all=True, append_images=[Image.new("L", (800, 1100), 255)])
    api = A.Api.__new__(A.Api)
    i = api.file_info(str(img))
    assert i["kind"] == "image" and i["pages"] == 1 and i["thumb"].startswith("data:image/jpeg;base64,")
    p = api.file_info(str(pdf))
    assert p["kind"] == "pdf" and p["pages"] == 2 and p["thumb"].startswith("data:image/jpeg;base64,")
    x = tmp_path / "s.musicxml"
    x.write_text('<score-partwise><work><work-title>Nocturne</work-title></work>'
                 '<measure number="1"/><measure number="2"/></score-partwise>', encoding="utf-8")
    assert A.sheet_preview(str(x), "musicxml") == {"title": "Nocturne", "measures": 2}


def test_kinds_match_the_pipeline():
    from sheet2synth import pipeline
    for kind, exts in A.KIND_EXTS.items():
        for e in exts:
            assert pipeline.source_kind("C:/x/file" + e) == kind
