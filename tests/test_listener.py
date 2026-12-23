"""The listener switch: cached transcriptions name their listener, checkpoints carry their thresholds."""
import os

import numpy as np
import pytest

from sheet2synth import audio
from sheet2synth import listener as L


def _tr(tag):
    return {"notes": [(1.0, 1.5, 60, 80)], "pedal": [], "listener": tag,
            "rolls": {k: np.zeros((300, 88), np.float32) for k in ("onset", "frame", "velocity")}}


def test_cache_names_its_listener(tmp_path):
    path = str(tmp_path / "transcription.npz")
    audio.save(_tr("ours:0123456789"), path)
    assert audio.cached_listener(path) == "ours:0123456789"
    # a cache written before the listener switch existed was ByteDance's
    np.savez_compressed(path, notes=np.zeros((0, 4)), pedal=np.zeros((0, 2)))
    assert audio.cached_listener(path) == "bytedance"
    assert audio.cached_listener(str(tmp_path / "missing.npz")) is None


def test_listener_choice(monkeypatch):
    monkeypatch.delenv("S2S_LISTENER", raising=False)
    assert audio.resolve_listener() == audio.DEFAULT_LISTENER
    monkeypatch.setenv("S2S_LISTENER", "ours")
    assert audio.resolve_listener() == "ours"
    assert audio.resolve_listener("bytedance") == "bytedance"
    assert L.resolve("ours") == os.path.join(L.MODELS_DIR, "listener.pt") == audio.OURS


def test_ours_falls_back_without_weights(monkeypatch, tmp_path):
    monkeypatch.delenv("S2S_LISTENER", raising=False)
    monkeypatch.setattr(audio, "OURS", str(tmp_path / "listener.pt"))
    assert audio.resolve_listener("ours") == "bytedance"
    assert audio.listener_tag() == "bytedance"


def _outputs(peak):
    """Raw outputs with one note (key 40, frames 100-150) whose onset regression peaks at `peak`."""
    n = 300
    od = {k: np.zeros((n, 88), np.float32) for k in
          ("reg_onset_output", "reg_offset_output", "frame_output", "velocity_output")}
    od["reg_onset_output"][98:103, 40] = [peak * 0.4, peak * 0.7, peak, peak * 0.7, peak * 0.4]
    od["frame_output"][100:150, 40] = 0.9
    od["reg_offset_output"][148:153, 40] = [0.2, 0.5, 0.9, 0.5, 0.2]
    od["velocity_output"][95:155, 40] = 0.6
    return od


def test_onset_threshold_decides():
    assert L.to_transcription(_outputs(0.27))["notes"] == []           # default onset threshold 0.3
    notes = L.to_transcription(_outputs(0.27), {**L.THRESHOLDS, "onset_threshold": 0.25})["notes"]
    assert [(round(a, 2), p) for a, b, p, v in notes] == [(1.0, 61)]  # key 40 = MIDI 61
    assert len(L.to_transcription(_outputs(0.5))["notes"]) == 1


@pytest.mark.skipif(not os.path.exists(L.BYTEDANCE_CKPT), reason="ByteDance checkpoint not downloaded")
def test_checkpoint_carries_thresholds(tmp_path):
    import torch
    from sheet2synth.listener import net
    sd = net.load_bytedance(L.BYTEDANCE_CKPT, "cpu")[0].state_dict()
    plain, tuned = str(tmp_path / "plain.pt"), str(tmp_path / "tuned.pt")
    torch.save({"note_model": sd}, plain)
    torch.save({"note_model": sd, "thresholds": {"onset_threshold": 0.25}}, tuned)
    try:
        assert L.thresholds_of(plain) == L.THRESHOLDS
        assert L.thresholds_of(tuned) == {**L.THRESHOLDS, "onset_threshold": 0.25}
        assert L.thresholds_of("bytedance") == L.THRESHOLDS
        assert L.tag(plain) != L.tag(tuned)        # a cached transcription from the other one is redone
    finally:
        for p in (plain, tuned):
            L._cache.pop((p, "cpu"), None)
            L._thresholds.pop(p, None)


def test_a_transcription_saved_by_another_listener_is_not_reused(tmp_path, monkeypatch):
    """The bar-readings step and the final alignment share work/transcription.npz."""
    from sheet2synth import pipeline
    made = []

    def transcribe(apath, log, progress=None, check=None, listener=None):
        made.append(listener)
        return {"notes": [], "pedal": [], "listener": listener,
                "rolls": {k: np.zeros((1, 88), np.float32) for k in ("onset", "frame", "velocity")}}
    monkeypatch.setattr(audio, "transcribe", transcribe)
    monkeypatch.setattr(audio, "listener_tag", lambda name=None: name)

    def get(name):
        return pipeline._transcription(str(tmp_path), "a.wav", lambda *a: None, lambda *a: None, None, name)
    get("bytedance"), get("ours"), get("ours")
    assert made == ["bytedance", "ours"]


@pytest.mark.parametrize("second, kept", [(79.2, "first"), (90.6, "second")])
def test_a_second_listen_that_hears_less_of_the_sheet_is_refused(tmp_path, monkeypatch, second, kept):
    """Sunny: 80.7 % of the sheet heard, 79.2 % after learning its sound; Skating: more after it."""
    pytest.importorskip("torch")
    from sheet2synth import pipeline
    from sheet2synth.listener import adapt
    monkeypatch.setattr(audio, "load", lambda p: None)
    monkeypatch.setattr(audio, "save", lambda tr, p: None)
    monkeypatch.setattr(adapt, "learn", lambda *a, **k: ({"notes": []}, None))
    first = {"stats": {"matched_pct": 80.7}}, {"notes": []}
    res, tr = pipeline._second_listen(
        str(tmp_path), {"learn": "on", "listener": "bytedance"}, "a.wav", first[1], first[0],
        lambda t, a, b: {"stats": {"matched_pct": second}}, lambda *a: None, lambda *a: None, None)
    assert (res is first[0] and tr is first[1]) == (kept == "first")
    assert res["stats"]["matched_pct"] == (80.7 if kept == "first" else second)
