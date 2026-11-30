"""Path safety + behaviour of the app's loopback file server."""
import http.client
import os
import urllib.parse

import pytest

from sheet2synth.app import server as srv


@pytest.fixture
def tree(tmp_path):
    app = tmp_path / "app"
    app.mkdir()
    (app / "index.html").write_text("<h1>app</h1>")
    (app / "js").mkdir()
    (app / "js" / "app.js").write_text("1")
    player = tmp_path / "player"
    player.mkdir()
    (player / "player.js").write_text("window.S2SPlayer={}")
    song = tmp_path / "songs" / "Sunny"
    (song / "work").mkdir(parents=True)
    (song / "synthesia.mid").write_bytes(b"MThd" + bytes(range(60)))
    (song / "work" / "audio.m4a").write_bytes(bytes(range(256)) * 4)
    other = tmp_path / "songs" / "Secret"
    other.mkdir()
    (other / "synthesia.mid").write_bytes(b"secret")
    (tmp_path / "outside.txt").write_text("nope")
    s = srv.FileServer({"abc123": str(song)}.get, app_dir=str(app), player_dir=str(player),
                       token="TOKEN")
    return s, tmp_path


def test_resolve_allowed(tree):
    s, root = tree
    assert s.resolve("/TOKEN/app/web/") == str(root / "app" / "index.html")
    assert s.resolve("/TOKEN/app/web/js/app.js?v=2") == str(root / "app" / "js" / "app.js")
    assert s.resolve("/TOKEN/web/player/player.js") == str(root / "player" / "player.js")
    assert s.resolve("/TOKEN/song/abc123/synthesia.mid") == str(root / "songs" / "Sunny" / "synthesia.mid")
    assert s.resolve("/TOKEN/song/abc123/work/audio.m4a").endswith("audio.m4a")


@pytest.mark.parametrize("path", [
    "/WRONG/app/web/index.html",
    "/app/web/index.html",
    "/TOKEN/song/abc123/../Secret/synthesia.mid",
    "/TOKEN/song/abc123/%2e%2e/Secret/synthesia.mid",
    "/TOKEN/song/abc123/%2E%2E%2F%2E%2E%2Foutside.txt",
    "/TOKEN/song/abc123/..%5c..%5coutside.txt",
    "/TOKEN/song/abc123/work/..\\..\\..\\outside.txt",
    "/TOKEN/song/abc123/C:/Windows/win.ini",
    "/TOKEN/song/abc123/C:%5cWindows%5cwin.ini",
    "/TOKEN/song/abc123//etc/passwd",
    "/TOKEN/song/abc123/synthesia.mid%00.png",
    "/TOKEN/song/abc123/synthesia.mid::$DATA",
    "/TOKEN/song/abc123/work",                     # directory, not a file
    "/TOKEN/song/zzz/synthesia.mid",               # not in the library
    "/TOKEN/song/abc123",
    "/TOKEN/app/web/../../outside.txt",
    "/TOKEN/web/player/../../outside.txt",
    "/TOKEN/other/x",
])
def test_resolve_rejects(tree, path):
    s, _ = tree
    assert s.resolve(path) is None


def test_safe_join_unit(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    assert srv.safe_join(str(tmp_path), "a.txt") == str(tmp_path / "a.txt")
    assert srv.safe_join(str(tmp_path), "../a.txt") is None
    assert srv.safe_join(str(tmp_path), "sub/../../a.txt") is None
    assert srv.safe_join(str(tmp_path), "D:/x") is None
    assert srv.safe_join(str(tmp_path), "~/x") is None
    assert srv.safe_join(str(tmp_path), "a\x00") is None


def test_symlink_escape_rejected(tree):
    s, root = tree
    link = root / "songs" / "Sunny" / "escape"
    try:
        os.symlink(str(root / "songs" / "Secret"), str(link), target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted here")
    assert s.resolve("/TOKEN/song/abc123/escape/synthesia.mid") is None


def _get(s, path, headers=None):
    host, port = s.httpd.server_address[:2]
    c = http.client.HTTPConnection(host, port, timeout=5)
    c.request("GET", path, headers=headers or {})   # path sent raw, no client normalisation
    r = c.getresponse()
    body = r.read()
    c.close()
    return r, body


def test_http_serving_ranges_and_traversal(tree):
    s, root = tree
    s.start()
    try:
        assert s.httpd.server_address[0] == "127.0.0.1"
        assert s.base.startswith("http://127.0.0.1:") and s.base.endswith("/TOKEN/")
        r, body = _get(s, "/TOKEN/app/web/index.html")
        assert r.status == 200 and body == b"<h1>app</h1>" and "text/html" in r.getheader("Content-Type")
        r, body = _get(s, "/TOKEN/song/abc123/synthesia.mid")
        assert r.status == 200 and body.startswith(b"MThd") and r.getheader("Content-Type") == "audio/midi"
        audio = (root / "songs" / "Sunny" / "work" / "audio.m4a").read_bytes()
        r, body = _get(s, "/TOKEN/song/abc123/work/audio.m4a", {"Range": "bytes=10-19"})
        assert r.status == 206 and body == audio[10:20]
        assert r.getheader("Content-Range") == f"bytes 10-19/{len(audio)}"
        r, body = _get(s, "/TOKEN/song/abc123/work/audio.m4a", {"Range": "bytes=-5"})
        assert r.status == 206 and body == audio[-5:]
        r, _ = _get(s, "/TOKEN/song/abc123/work/audio.m4a", {"Range": f"bytes={len(audio) + 5}-"})
        assert r.status == 416
        for bad in ("/TOKEN/song/abc123/../Secret/synthesia.mid",
                    "/TOKEN/song/abc123/%2e%2e/%2e%2e/outside.txt",
                    "/TOKEN/song/abc123/..%5C..%5Coutside.txt",
                    "/nope/song/abc123/synthesia.mid"):
            r, body = _get(s, bad)
            assert r.status == 404 and b"secret" not in body and b"nope" != body
        assert s.url_for_song("abc123", "work\\audio.m4a").endswith("/song/abc123/work/audio.m4a")
        assert "%20" in s.url_for_song("abc123", "a b.txt")
    finally:
        s.stop()


def test_live_library_mapping_follows_changes(tmp_path):
    d = tmp_path / "S"
    d.mkdir()
    (d / "synthesia.mid").write_bytes(b"x")
    mapping = {}
    s = srv.FileServer(mapping.get, token="T")
    assert s.resolve("/T/song/id1/synthesia.mid") is None
    mapping["id1"] = str(d)
    assert s.resolve("/T/song/id1/synthesia.mid") == str(d / "synthesia.mid")
    assert urllib.parse.quote("x") == "x"
