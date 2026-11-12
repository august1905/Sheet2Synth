"""Optional: transcribe the performance audio to MIDI (ByteDance piano model)."""
import mido


def transcribe(audio_path, out_mid, split=60, log=print):
    try:
        from piano_transcription_inference import PianoTranscription, load_audio, sample_rate
    except ImportError:
        log("audio skipped: pip install piano_transcription_inference torch")
        return None
    audio, _ = load_audio(audio_path, sr=sample_rate, mono=True)
    tmp = out_mid + ".raw.mid"
    PianoTranscription(device="cpu", checkpoint_path=None).transcribe(audio, tmp)
    split_hands(tmp, out_mid, split)
    log(f"audio MIDI: {out_mid}")
    return out_mid


def split_hands(src, dst, split=60):
    """Put notes below `split` on a Left Hand track, the rest on Right Hand."""
    mf = mido.MidiFile(src)
    tpb = mf.ticks_per_beat
    notes, tempo_msgs, on = [], [], {}
    for tr in mf.tracks:
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == "set_tempo":
                tempo_msgs.append((t, msg))
            elif msg.type == "note_on" and msg.velocity > 0:
                on.setdefault(msg.note, []).append((t, msg.velocity))
            elif msg.type in ("note_off", "note_on"):
                if on.get(msg.note):
                    s, v = on[msg.note].pop(0)
                    notes.append((s, t, msg.note, v))
    out = mido.MidiFile(ticks_per_beat=tpb)
    t0 = mido.MidiTrack()
    last = 0
    for t, m in tempo_msgs[:1] or [(0, mido.MetaMessage("set_tempo", tempo=500000))]:
        t0.append(m.copy(time=t - last))
        last = t
    out.tracks.append(t0)
    for ch, (name, sel) in enumerate((("Right Hand", lambda p: p >= split),
                                       ("Left Hand", lambda p: p < split))):
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        ev = []
        for s, e, p, v in notes:
            if sel(p):
                ev += [(s, 1, p, v), (e, 0, p, 0)]
        ev.sort(key=lambda x: (x[0], x[1]))
        last = 0
        for t, kind, p, v in ev:
            tr.append(mido.Message("note_on" if kind else "note_off", note=p,
                                   velocity=v, channel=ch, time=t - last))
            last = t
        out.tracks.append(tr)
    out.save(dst)
