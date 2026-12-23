"""Sheet2Synth's own listener: keyboard transcription with the same output as
audio.transcribe ({"notes", "pedal", "rolls"}), so align.py works unchanged.

    transcribe(audio_path, ..., model="bytedance" | path to a listener .pt)

"bytedance" runs ByteDance's published weights through our own copy of the
network (net.py) and post-processing (post.py); a listener checkpoint holds
fine-tuned note-model weights and keeps ByteDance's pedal model unless it has
its own. Segmenting (10 s windows, 50% overlap) and thresholds are the ones
piano_transcription_inference uses; a checkpoint's "thresholds" dict overrides
the thresholds (a fine-tuned model can sit at a different operating point)."""
import os

import numpy as np

from . import net
from .post import RegressionPostProcessor

SR, FPS = net.SR, net.FPS
SEGMENT = 10 * SR
THRESHOLDS = dict(onset_threshold=0.3, offset_threshold=0.3, frame_threshold=0.1, pedal_offset_threshold=0.2)
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
BYTEDANCE_CKPT = os.path.join(os.path.expanduser("~"), "piano_transcription_inference_data",
                              "note_F1=0.9677_pedal_F1=0.9186.pth")
_cache = {}
_thresholds = {}   # model -> THRESHOLDS with the checkpoint's own "thresholds" over them


def resolve(name):
    """"ours" -> the shipped listener weights; anything else is a checkpoint path."""
    return os.path.join(MODELS_DIR, "listener.pt") if name == "ours" else name


_tags = {}


def tag(path):
    """'ours:<first 10 hex of the weights' sha1>' (cached per file and mtime)."""
    import hashlib
    key = (path, os.path.getmtime(path))
    if key not in _tags:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _tags[key] = "ours:" + h.hexdigest()[:10]
    return _tags[key]


def load_models(model="bytedance", device="cpu"):
    """(note_model, pedal_model) for "bytedance" or a listener checkpoint path."""
    key = (model, str(device))
    if key in _cache:
        return _cache[key]
    import torch
    note, pedal = net.load_bytedance(BYTEDANCE_CKPT, device)
    _thresholds[model] = dict(THRESHOLDS)
    if model != "bytedance":
        ck = torch.load(model, map_location="cpu", weights_only=False)
        note.load_state_dict(ck["note_model"], strict=True)
        if ck.get("pedal_model"):
            pedal.load_state_dict(ck["pedal_model"], strict=True)
        _thresholds[model].update(ck.get("thresholds") or {})
    note, pedal = note.to(device).eval(), pedal.to(device).eval()
    _cache[key] = (note, pedal)
    return note, pedal


def _deframe(x):
    """(N, segment_frames + 1, K) overlapping windows -> (frames, K): the middle
    half of every window (the first window from its start, the last to its end)."""
    if x.shape[0] == 1:
        return x[0]
    x = x[:, :-1]
    n = x.shape[1]
    parts = [x[0, :int(n * 0.75)]] + [x[i, int(n * 0.25):int(n * 0.75)] for i in range(1, len(x) - 1)]
    return np.concatenate(parts + [x[-1, int(n * 0.25):]], axis=0)


def infer(y, model="bytedance", device="cpu", batch=2, check=None, progress=None, half=False):
    """Raw model outputs for mono 16 kHz audio y: {name: (frames, K)} at 100 fps."""
    import torch
    note, pedal = load_models(model, device)
    n = len(y)
    y = np.concatenate([y, np.zeros(int(np.ceil(max(n, 1) / SEGMENT)) * SEGMENT - n, np.float32)])
    segs = np.stack([y[i:i + SEGMENT] for i in range(0, len(y) - SEGMENT + 1, SEGMENT // 2)])
    outs = {}
    for i in range(0, len(segs), batch):
        if check:
            check()
        x = torch.from_numpy(segs[i:i + batch]).to(device)
        with torch.no_grad(), torch.autocast(str(device).split(":")[0], dtype=torch.float16,
                                             enabled=half and str(device).startswith("cuda")):
            o = {**note(x), **pedal(x)}
        for k, v in o.items():
            outs.setdefault(k, []).append(v.float().cpu().numpy())
        if progress:
            progress(min(1.0, (i + batch) / len(segs)))
    return {k: _deframe(np.concatenate(v))[:n // (SR // FPS) + 1] for k, v in outs.items()}


def thresholds_of(model="bytedance"):
    """The post-processing thresholds a listener was shipped with (THRESHOLDS unless its checkpoint sets some)."""
    if model not in _thresholds:
        load_models(model, "cpu")
    return _thresholds[model]


def to_transcription(od, thresholds=None):
    """Raw outputs -> the audio.transcribe dict."""
    pp = RegressionPostProcessor(FPS, classes_num=net.KEYS, **(thresholds or THRESHOLDS))
    notes, pedal = pp.output_dict_to_midi_events(od)
    notes = sorted((float(e["onset_time"]), float(e["offset_time"]), int(e["midi_note"]),
                    int(min(127, max(1, e["velocity"])))) for e in notes)
    pedal = sorted((float(e["onset_time"]), float(e["offset_time"])) for e in (pedal or []))
    rolls = {k: od[src] for k, src in (("onset", "reg_onset_output"), ("frame", "frame_output"),
                                         ("velocity", "velocity_output")) if src in od}
    return {"notes": notes, "pedal": pedal, "rolls": rolls}


def transcribe_array(y, model="bytedance", device="cpu", **kw):
    od = infer(np.asarray(y, np.float32), model, device, **kw)
    return to_transcription(od, thresholds_of(model))


def transcribe(audio_path, log=print, progress=None, check=None, model="bytedance", device="cpu", batch=2):
    """Same contract as audio.transcribe."""
    from .. import audio
    prog = progress or (lambda f: None)
    y = audio.load(audio_path)
    log(f"audio: {len(y) / SR:.1f} s")
    prog(0.02)
    tr = to_transcription(infer(y, model, device, batch, check, lambda f: prog(0.05 + 0.85 * f)),
                          thresholds_of(model))
    prog(1.0)
    log(f"transcribed: {len(tr['notes'])} notes, {len(tr['pedal'])} pedal presses")
    return tr
