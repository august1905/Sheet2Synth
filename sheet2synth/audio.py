"""The video's audio: decode it without system ffmpeg (PyAV) and transcribe it
with the ByteDance high-resolution piano model (onsets, offsets, velocities,
sustain pedal). Also writes the raw transcription as MIDI."""
import os
import urllib.request

import mido
import numpy as np

SR = 16000
FPS = 100  # model frames per second
CKPT_URL = ("https://zenodo.org/record/4034264/files/"
            "CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1")
CKPT = os.path.join(os.path.expanduser("~"), "piano_transcription_inference_data",
                    "note_F1=0.9677_pedal_F1=0.9186.pth")


def load(path, sr=SR):
    """Decode any audio/video file to a mono float32 array at `sr` (PyAV)."""
    import av
    out = []
    with av.open(path) as f:
        st = f.streams.audio[0]
        rs = av.AudioResampler(format="flt", layout="mono", rate=sr)
        for frame in f.decode(st):
            for r in rs.resample(frame):
                out.append(r.to_ndarray().reshape(-1))
        for r in rs.resample(None):
            out.append(r.to_ndarray().reshape(-1))
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


def extract(src, dst_base):
    """Copy the audio track of a local video to dst_base.<ext> (remux, no
    re-encode; WAV fallback). Returns the path or None if there is no audio."""
    import av
    import wave
    with av.open(src) as inp:
        if not inp.streams.audio:
            return None
        ist = inp.streams.audio[0]
        ext = {"aac": "m4a", "mp3": "mp3", "opus": "webm", "vorbis": "webm",
               "flac": "flac"}.get(ist.codec_context.name)
        if ext:
            path = f"{dst_base}.{ext}"
            try:
                with av.open(path, "w") as out:
                    ost = out.add_stream_from_template(ist)
                    for pkt in inp.demux(ist):
                        if pkt.dts is None:
                            continue
                        pkt.stream = ost
                        out.mux(pkt)
                return path
            except Exception:
                if os.path.exists(path):
                    os.remove(path)
    y = load(src, 44100)
    path = f"{dst_base}.wav"
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(44100)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def _checkpoint(log):
    if os.path.exists(CKPT) and os.path.getsize(CKPT) > 1.6e8:
        return CKPT
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    log("downloading piano transcription model (~165 MB, first use only)")
    urllib.request.urlretrieve(CKPT_URL, CKPT + ".part")
    os.replace(CKPT + ".part", CKPT)
    return CKPT


def transcribe(audio_path, log=print, progress=None, check=None, batch=2):
    """Returns {"notes": [(onset, offset, pitch, vel)], "pedal": [(on, off)],
    "rolls": {"onset", "frame", "velocity"} (frames x 88, 100 fps)}."""
    import torch
    from piano_transcription_inference import PianoTranscription
    from piano_transcription_inference.utilities import RegressionPostProcessor

    prog = progress or (lambda f: None)
    y = load(audio_path)
    log(f"audio: {len(y) / SR:.1f} s")
    prog(0.02)
    pt = PianoTranscription(device="cpu", checkpoint_path=_checkpoint(log))
    prog(0.05)
    model = pt.model.eval()
    seg = pt.segment_samples
    n = len(y)
    y = np.concatenate([y, np.zeros(int(np.ceil(max(n, 1) / seg)) * seg - n, np.float32)])
    segs = np.stack([y[i:i + seg] for i in range(0, len(y) - seg + 1, seg // 2)])
    outs = {}
    for i in range(0, len(segs), batch):
        if check:
            check()
        with torch.no_grad():
            o = model(torch.from_numpy(segs[i:i + batch]))
        for k, v in o.items():
            outs.setdefault(k, []).append(v.cpu().numpy())
        prog(0.05 + 0.85 * min(1.0, (i + batch) / len(segs)))   # small batches: steady updates
    od = {k: pt.deframe(np.concatenate(v))[:n // (SR // FPS) + 1] for k, v in outs.items()}
    pp = RegressionPostProcessor(FPS, classes_num=88, onset_threshold=0.3, offset_threshold=0.3,
                                 frame_threshold=0.1, pedal_offset_threshold=0.2)
    prog(0.93)
    notes, pedal = pp.output_dict_to_midi_events(od)
    notes = sorted((float(e["onset_time"]), float(e["offset_time"]), int(e["midi_note"]),
                    int(min(127, max(1, e["velocity"])))) for e in notes)
    pedal = sorted((float(e["onset_time"]), float(e["offset_time"])) for e in (pedal or []))
    rolls = {k: od[src] for k, src in (("onset", "reg_onset_output"), ("frame", "frame_output"),
                                         ("velocity", "velocity_output")) if src in od}
    prog(1.0)
    log(f"transcribed: {len(notes)} notes, {len(pedal)} pedal presses")
    return {"notes": notes, "pedal": pedal, "rolls": rolls}


# ---------------------------------------------------------------- cache
def save(tr, path):
    """Cache a transcription (rolls quantized to uint8) so realign can skip the model."""
    r = tr.get("rolls") or {}
    np.savez_compressed(
        path, notes=np.array(tr["notes"], np.float64).reshape(-1, 4),
        pedal=np.array(tr["pedal"], np.float64).reshape(-1, 2),
        **{k: np.round(np.clip(v, 0, 1) * 255).astype(np.uint8) for k, v in r.items()})


def load_cached(path):
    d = np.load(path)
    rolls = {k: d[k].astype(np.float32) / 255 for k in ("onset", "frame", "velocity") if k in d}
    return {"notes": [(a, b, int(p), int(v)) for a, b, p, v in d["notes"]],
            "pedal": [tuple(x) for x in d["pedal"]], "rolls": rolls or None}


def write_midi(tr, path, tpb=960, bpm=120):
    """Raw transcription as a 1-track MIDI with CC64 sustain pedal."""
    sec = mido.bpm2tempo(bpm) / 1e6 / tpb
    ev = []
    for on, off, p, v in tr["notes"]:
        ev += [(on, 2, mido.Message("note_on", note=p, velocity=v)),
               (max(off, on + 0.01), 0, mido.Message("note_off", note=p, velocity=0))]
    for on, off in tr["pedal"]:
        ev += [(on, 1, mido.Message("control_change", control=64, value=127)),
               (off, 0, mido.Message("control_change", control=64, value=0))]
    ev.sort(key=lambda e: (e[0], e[1]))
    mf = mido.MidiFile(ticks_per_beat=tpb)
    tr_ = mido.MidiTrack([mido.MetaMessage("track_name", name="Transcription", time=0),
                          mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0)])
    last = 0
    for t, _, m in ev:
        tick = int(round(t / sec))
        tr_.append(m.copy(time=tick - last))
        last = tick
    mf.tracks.append(tr_)
    mf.save(path)
