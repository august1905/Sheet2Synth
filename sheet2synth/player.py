"""Standalone Synthesia-style player for a song folder.

``write_player(out_dir)`` writes ``<out_dir>/player.html``: one self-contained file
(player JS + CSS, the MIDI as base64 and the Salamander piano samples as base64)
that works from ``file://`` without network access. The song's original audio
(``work/audio.*``) is referenced relatively, so the "Original" / "Both" modes work
when the page sits next to its ``work`` folder.

The player itself lives in ``web/player/`` (``player.js``, ``player.css``,
``piano/``) and is also embedded by the app through the ``S2SPlayer`` JS API.
"""
from __future__ import annotations

import base64
import html
import json
import os
import tempfile
from pathlib import Path
from urllib.parse import quote

AUDIO_EXTS = (".m4a", ".mp3", ".webm", ".opus", ".ogg", ".oga", ".aac", ".flac", ".wav")
SAMPLE_EXTS = (".mp3", ".ogg")


def asset_dir() -> str:
    """Absolute path of ``sheet2synth/web/player/``."""
    return str(Path(__file__).resolve().parent / "web" / "player")


def sample_files() -> dict[str, Path]:
    """Piano sample name (``"C4"``, ``"Ds4"`` ...) -> file."""
    out: dict[str, Path] = {}
    for p in sorted((Path(asset_dir()) / "piano").iterdir()):
        if p.suffix.lower() in SAMPLE_EXTS and p.stem not in out:
            out[p.stem] = p
    return out


def find_audio(out_dir) -> str | None:
    """Relative URL of the song's original audio (``work/audio.<ext>``), or None."""
    work = Path(out_dir) / "work"
    if not work.is_dir():
        return None
    by_ext = {p.suffix.lower(): p for p in work.glob("audio.*") if p.is_file() and p.stat().st_size > 0}
    for ext in AUDIO_EXTS:
        if ext in by_ext:
            return "work/" + quote(by_ext[ext].name)
    return None


def _read_json(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def song_title(out_dir) -> str:
    out_dir = Path(out_dir)
    for meta in (out_dir / "song.json", out_dir / "work" / "info.json"):
        title = _read_json(meta).get("title")
        if isinstance(title, str) and title.strip():
            return title.strip()
    return out_dir.resolve().name


def _script_safe(text: str) -> str:
    """Make text safe inside an inline <script> element."""
    return text.replace("</", "<\\/").replace("<!--", "<\\!--")


def build_html(midi_bytes: bytes, title: str, audio_url: str | None = None,
               inline_samples: bool = True, audio_offset: float = 0.0,
               first_bar: int = 1) -> str:
    """The standalone page as a string."""
    adir = Path(asset_dir())
    js = (adir / "player.js").read_text(encoding="utf-8")
    css = (adir / "player.css").read_text(encoding="utf-8")
    samples = {}
    if inline_samples:
        samples = {name: base64.b64encode(p.read_bytes()).decode("ascii")
                   for name, p in sample_files().items()}
    cfg = {
        "midi": base64.b64encode(midi_bytes).decode("ascii"),
        "title": title,
        "audioUrl": audio_url,
        "audioOffset": float(audio_offset or 0.0),  # audio seconds at MIDI time 0
        "firstBar": int(first_bar),                  # 0: MIDI bar 1 is the lead-in
    }
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<meta name="generator" content="Sheet2Synth">
<title>{html.escape(title)}</title>
<style>
html, body {{ margin: 0; height: 100%; background: #0a0c16; overflow: hidden; }}
#s2s-app {{ position: fixed; inset: 0; }}
</style>
<style>
{css}
</style>
</head>
<body>
<div id="s2s-app"></div>
<!-- Piano samples: Salamander Grand Piano V3 by Alexander Holm, CC BY 3.0
     (https://creativecommons.org/licenses/by/3.0/) -->
<script>window.S2S_PIANO_SAMPLES = {_script_safe(json.dumps(samples))};</script>
<script>
{_script_safe(js)}
</script>
<script>
(function () {{
  var cfg = {_script_safe(json.dumps(cfg))};
  if (!cfg.audioUrl) delete cfg.audioUrl;
  window.player = S2SPlayer.create(document.getElementById("s2s-app"), cfg);
  window.player.focus();
}})();
</script>
</body>
</html>
"""


def write_player(out_dir, midi_name: str = "synthesia.mid") -> str:
    """Write ``<out_dir>/player.html`` from ``<out_dir>/<midi_name>``; returns its path."""
    out_dir = Path(out_dir)
    midi_path = out_dir / midi_name
    song = _read_json(out_dir / "song.json")
    first = song.get("first_bar")
    # the original recording only lines up with an audio-aligned MIDI: a grid MIDI
    # (no audio track, --no-align, alignment failed) would play out of sync with it
    audio = find_audio(out_dir) if song.get("aligned") else None
    page = build_html(midi_path.read_bytes(), song_title(out_dir), audio,
                      audio_offset=song.get("audio_offset") or 0.0,
                      first_bar=first if isinstance(first, int) else (0 if song.get("aligned") else 1))
    target = out_dir / "player.html"
    fd, tmp = tempfile.mkstemp(prefix=".player-", suffix=".html", dir=str(out_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(page)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return str(target)


if __name__ == "__main__":
    import sys
    for d in sys.argv[1:] or ["."]:
        print(write_player(d))
