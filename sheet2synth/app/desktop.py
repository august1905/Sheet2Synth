"""Launch the full-screen desktop app (pywebview + WebView2)."""
from __future__ import annotations

import json
import os

from .. import library as libmod
from .api import Api
from .server import FileServer


def _storage_dir():
    return os.path.join(os.path.dirname(libmod.default_index_path()), "webview")


def run(debug: bool = False):
    import webview   # ImportError -> caller falls back to Tk

    # only the bare title bar (not its buttons) drags the window
    webview.settings["DRAG_REGION_DIRECT_TARGET_ONLY"] = True
    lib = libmod.Library().startup()
    server = FileServer(lambda sid: lib.ids_to_paths().get(sid)).start()
    api = Api(lib, server)

    window = webview.create_window(
        "Sheet2Synth", server.base + "app/web/index.html", js_api=api,
        width=1440, height=900, min_size=(980, 640), fullscreen=True, frameless=True,
        easy_drag=False, background_color="#0a0c16", text_select=False)
    api._window = window

    def on_drop(e):
        files = (e.get("dataTransfer") or {}).get("files") or []
        paths = [f.get("pywebviewFullPath") for f in files if f.get("pywebviewFullPath")]
        if paths:
            window.evaluate_js(f"window.S2S && S2S.onNativeDrop({json.dumps(paths)})")

    def on_loaded():
        try:
            from webview.dom import DOMEventHandler
            window.dom.document.events.drop += DOMEventHandler(on_drop, True, True)
        except Exception:
            pass

    window.events.loaded += on_loaded
    try:
        webview.start(gui="edgechromium", debug=debug, private_mode=False,
                      storage_path=_storage_dir())
    finally:
        if not api.shutdown():   # stop a running conversion (and its Audiveris) first
            print("A conversion was still stopping when the app closed.")
        server.stop()
