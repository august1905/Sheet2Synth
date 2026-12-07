"""Song folders are named after the video title, so paths can contain accents
and emoji ("Gymnopédie", "season the music🧂"). OpenCV's imwrite and
Audiveris' command line both used to fail silently on such paths."""
import os
import sys

import numpy as np
import pytest

from sheet2synth import omr, video

NAMES = ["Gymnopédie No. 1", "Für Elise", "season the music \U0001f9c2", "日本語"]


@pytest.mark.parametrize("name", NAMES)
def test_imwrite_any_path(tmp_path, name):
    d = tmp_path / name
    d.mkdir()
    for ext in ("png", "jpg"):
        p = d / f"chunk.{ext}"
        video.imwrite(str(p), np.full((20, 30), 200, np.uint8))
        assert p.exists() and p.stat().st_size > 0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows code-page arguments")
def test_audiveris_argument_safety():
    assert omr._arg_safe(r"C:\Users\x\Sheet2Synth\Gymnopédie No. 1\work\chunk_0001.png")
    assert not omr._arg_safe("C:\\Users\\x\\season the music \U0001f9c2\\chunk_0001.png")
    stage = omr._stage_dir()
    try:
        assert omr._arg_safe(stage) and os.path.isdir(stage)
    finally:
        os.rmdir(stage)


def test_the_omr_engine_falls_back_to_the_one_that_can_run(monkeypatch):
    from sheet2synth import omr
    monkeypatch.delenv("S2S_OMR_ENGINE", raising=False)
    monkeypatch.setattr(omr, "find_audiveris", lambda: None)
    monkeypatch.setattr(omr, "reader_available", lambda: True)
    logs = []
    assert omr.resolve_engine("audiveris", logs.append) == "reader"
    assert omr.resolve_engine("both", logs.append) == "reader"
    assert omr.resolve_engine("reader", logs.append) == "reader"
    monkeypatch.setattr(omr, "find_audiveris", lambda: "Audiveris.exe")
    monkeypatch.setattr(omr, "reader_available", lambda: False)
    assert omr.resolve_engine("reader", logs.append) == "audiveris"
    assert omr.resolve_engine("both", logs.append) == "audiveris"
    monkeypatch.setattr(omr, "reader_available", lambda: True)
    assert omr.resolve_engine(None, logs.append) == omr.DEFAULT_ENGINE
    monkeypatch.setenv("S2S_OMR_ENGINE", "both")
    assert omr.resolve_engine(None, logs.append) == "both"
    import pytest
    with pytest.raises(ValueError):
        omr.resolve_engine("tesseract")
