"""The basic Tk window (fallback when pywebview is unavailable)."""
import os

from sheet2synth import gui
from sheet2synth.app import api


def test_songs_get_their_own_folder(tmp_path, monkeypatch):
    """Regression: the fallback window passed the output root itself as -o, so
    synthesia.mid and work/ landed loose in ~/Sheet2Synth (next to the source)."""
    root = tmp_path / "Sheet2Synth"
    video = tmp_path / "Gymnopédie No. 1.mp4"
    video.write_bytes(b"v")
    out, title = gui.song_folder(str(video), str(root))
    assert out == os.path.join(str(root), "Gymnopédie No. 1") and title == "Gymnopédie No. 1"
    os.makedirs(out)
    assert gui.song_folder(str(video), str(root))[0] == out + " (2)"

    monkeypatch.setattr(api, "youtube_info", lambda url: {"title": "Sunny: a/b?"})
    out, title = gui.song_folder("https://www.youtube.com/watch?v=FkVSQYgU1J4", str(root))
    assert os.path.basename(out) == "Sunny a b" and title == "Sunny: a/b?"

    monkeypatch.setattr(api, "youtube_info", lambda url: {"title": None})   # offline
    out, title = gui.song_folder("https://youtu.be/FkVSQYgU1J4", str(root))
    assert os.path.dirname(out) == str(root) and title is None
