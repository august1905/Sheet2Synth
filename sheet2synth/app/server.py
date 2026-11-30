"""Tiny loopback HTTP server for the desktop app's web view.

Serves, under a random per-run token prefix ``/<token>/``:

- ``app/web/...``   the app's front end   (sheet2synth/app/web)
- ``web/player/...`` the player component (sheet2synth/web/player, workstream B)
- ``song/<id>/...`` files inside a *library* song folder, nothing else

and accepts ``POST /<token>/upload/<export id>/<part>[?sr=...]`` (the video
exporter's stream) for the handler set as ``on_upload``; nothing else is writable.

Bound to 127.0.0.1 on a random port. Every path is resolved and must stay inside its
root (no ``..``, absolute paths, drive letters, UNC, symlink escapes, NUL bytes).
Supports HTTP Range so the web view can seek in audio.
"""
from __future__ import annotations

import mimetypes
import os
import secrets
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_UPLOAD = 768 * 1024 * 1024
PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # sheet2synth/
APP_WEB = os.path.join(PKG_DIR, "app", "web")
PLAYER_WEB = os.path.join(PKG_DIR, "web", "player")

EXTRA_TYPES = {".mid": "audio/midi", ".midi": "audio/midi", ".musicxml": "application/xml",
               ".m4a": "audio/mp4", ".opus": "audio/ogg", ".webm": "audio/webm",
               ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
               ".json": "application/json", ".svg": "image/svg+xml", ".wasm": "application/wasm",
               ".sf2": "application/octet-stream", ".txt": "text/plain; charset=utf-8"}


def safe_join(root: str, rel: str):
    """Resolve URL-relative ``rel`` inside ``root``; None if it would escape or is invalid."""
    if not root or rel is None or "\x00" in rel:
        return None
    rel = rel.replace("\\", "/")
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    for p in parts:
        if p == ".." or ":" in p or p.startswith("~"):
            return None
    root_real = os.path.realpath(root)
    target = os.path.realpath(os.path.join(root_real, *parts)) if parts else root_real
    try:
        if os.path.commonpath([os.path.normcase(root_real), os.path.normcase(target)]) \
                != os.path.normcase(root_real):
            return None
    except ValueError:   # different drives
        return None
    return target


def guess_type(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    return EXTRA_TYPES.get(ext) or mimetypes.guess_type(path)[0] or "application/octet-stream"


class FileServer:
    """``resolve_song(id) -> folder | None`` decides which song folders may be served."""

    def __init__(self, resolve_song, app_dir: str = APP_WEB, player_dir: str | None = None,
                 token: str | None = None):
        self.resolve_song = resolve_song
        self.app_dir = app_dir
        self.player_dir = player_dir
        self.token = token or secrets.token_urlsafe(16)
        self.on_upload = None     # (export_id, part, query dict, body bytes) -> bool
        self.httpd = None
        self.thread = None

    # mounts: first path segment(s) after the token -> root folder
    def resolve(self, url_path: str):
        """Map a request path to a file on disk, or None (-> 404)."""
        path = urllib.parse.unquote(urllib.parse.urlsplit(url_path).path)
        if "\x00" in path:
            return None
        segs = path.split("/")
        # ['', token, mount, ...]
        if len(segs) < 3 or segs[0] != "" or not secrets.compare_digest(segs[1], self.token):
            return None
        mount, rest = segs[2], segs[3:]
        if mount == "app" and rest[:1] == ["web"]:
            root, rel = self.app_dir, "/".join(rest[1:]) or "index.html"
        elif mount == "web" and rest[:1] == ["player"]:
            root = self.player_dir or _player_dir()
            rel = "/".join(rest[1:])
        elif mount == "song" and len(rest) >= 2:
            root = self.resolve_song(rest[0])
            rel = "/".join(rest[1:])
        else:
            return None
        if not root or not os.path.isdir(root):
            return None
        target = safe_join(root, rel)
        if target and os.path.isfile(target):
            return target
        return None

    @property
    def base(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}/{self.token}/"

    def url_for_song(self, sid: str, rel: str) -> str:
        return self.base + "song/" + urllib.parse.quote(sid) + "/" + urllib.parse.quote(
            rel.replace("\\", "/"))

    def start(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):   # quiet
                pass

            def do_HEAD(self):
                self._serve(head=True)

            def do_GET(self):
                self._serve(head=False)

            def do_POST(self):
                try:
                    u = urllib.parse.urlsplit(self.path)
                    segs = urllib.parse.unquote(u.path).split("/")
                    size = int(self.headers.get("Content-Length") or -1)
                    if (len(segs) != 5 or segs[0] != "" or not secrets.compare_digest(segs[1], server.token)
                            or segs[2] != "upload" or server.on_upload is None):
                        return self._deny(404)
                    if size < 0 or size > MAX_UPLOAD:
                        return self._deny(400)
                    body, left = bytearray(), size
                    while left > 0:
                        buf = self.rfile.read(min(1 << 20, left))
                        if not buf:
                            break
                        body += buf
                        left -= len(buf)
                    if left:
                        return self._deny(400)
                    q = {k: v[-1] for k, v in urllib.parse.parse_qs(u.query).items()}
                    ok = server.on_upload(segs[3], segs[4], q, bytes(body))
                except Exception:   # noqa: BLE001 - a bad upload must not kill the server
                    ok = False
                if not ok:
                    return self._deny(400)
                out = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def _deny(self, code=404):
                body = b"not found" if code == 404 else b"bad request"
                self.close_connection = True   # an unread request body must not be parsed as the next request
                self.send_response(code)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _serve(self, head):
                path = server.resolve(self.path)
                if not path:
                    return self._deny(404)
                try:
                    size = os.path.getsize(path)
                    start, end, status = 0, size - 1, 200
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes=") and size > 0:
                        a, _, b = rng[6:].split(",")[0].strip().partition("-")
                        if a == "":
                            start = max(0, size - int(b))
                        else:
                            start = int(a)
                            end = min(int(b), size - 1) if b else size - 1
                        if start > end or start >= size:
                            self.send_response(416)
                            self.send_header("Content-Range", f"bytes */{size}")
                            self.send_header("Content-Length", "0")
                            self.end_headers()
                            return
                        status = 206
                    length = max(0, end - start + 1)
                    self.send_response(status)
                    self.send_header("Content-Type", guess_type(path))
                    self.send_header("Content-Length", str(length))
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    if status == 206:
                        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.end_headers()
                    if head:
                        return
                    with open(path, "rb") as f:
                        f.seek(start)
                        left = length
                        while left > 0:
                            buf = f.read(min(256 * 1024, left))
                            if not buf:
                                break
                            self.wfile.write(buf)
                            left -= len(buf)
                except (ValueError, OSError):
                    try:
                        self._deny(400)
                    except OSError:
                        pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True,
                                       name="s2s-http")
        self.thread.start()
        return self

    def stop(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None


def _player_dir():
    try:
        from .. import player   # workstream B
        d = player.asset_dir()
        if d and os.path.isdir(d):
            return d
    except Exception:
        pass
    return PLAYER_WEB
