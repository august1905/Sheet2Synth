"""The player must play synthesia.mid exactly.

The JS timing core (sheet2synth/web/player/player.js, loaded in Node) is compared
with mido's absolute-time reading of the same file: every note's start, end, pitch,
velocity and channel, every CC64 pedal event, and the sounding end of each note
(sustain pedal / re-strike damping). Then the real scheduler is driven with a fake
AudioContext through play / rate changes / seeks / A-B loop / pause.
"""
from __future__ import annotations

import json
import random
import shutil
import struct
import subprocess
from collections import defaultdict, deque
from pathlib import Path

import mido
import pytest

ROOT = Path(__file__).resolve().parents[1]
JS_DIR = ROOT / "tests" / "player"
SUNNY = ROOT / "Sunny Pierre-Yves Plat (Piano Transcription)" / "synthesia.mid"
NODE = shutil.which("node")
MAX_DEV = 1e-3          # required: < 1 ms
EXACT = 1e-9            # what we actually expect (float rounding only)

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


# ---------------------------------------------------------------- reference (mido)
def mido_reference(path):
    """Notes, pedals and sounding ends from mido's absolute times (FIFO note pairing)."""
    mid = mido.MidiFile(str(path))
    merged = mido.merge_tracks(mid.tracks)
    notes, pedals = [], []
    held = defaultdict(deque)
    sustained = defaultdict(list)
    pdown = defaultdict(bool)
    sounding = {}
    t = 0.0
    tick = 0
    # MidiFile.__iter__ yields the merged track with seconds; merge_tracks gives ticks, same order
    for sec_msg, tick_msg in zip(mid, merged):
        t += sec_msg.time
        tick += tick_msg.time
        m = sec_msg
        if m.type == "note_on" and m.velocity > 0:
            for o in sounding.get(m.note, []):
                if o["soundEnd"] > t:
                    o["soundEnd"] = t
                    o["damped"] = True
            n = {"start": t, "end": None, "pitch": m.note, "vel": m.velocity, "ch": m.channel,
                 "startTick": tick, "endTick": None, "soundEnd": float("inf"), "damped": False}
            sounding[m.note] = [n]
            held[(m.channel, m.note)].append(n)
            notes.append(n)
        elif m.type in ("note_off", "note_on"):
            q = held[(m.channel, m.note)]
            if q:
                n = q.popleft()
                n["end"], n["endTick"] = t, tick
                if pdown[m.channel]:
                    sustained[m.channel].append(n)
                else:
                    n["soundEnd"] = min(n["soundEnd"], t)
        elif m.type == "control_change" and m.control == 64:
            pedals.append((tick, t, m.channel, m.value))
            down = m.value >= 64
            if not down:
                for n in sustained[m.channel]:
                    n["soundEnd"] = min(n["soundEnd"], t)
                sustained[m.channel] = []
            pdown[m.channel] = down
    length = mid.length
    for n in notes:
        if n["end"] is None:
            n["end"] = max(length, n["start"])
        if n["soundEnd"] == float("inf"):
            n["soundEnd"] = max(n["end"], length)
    return notes, pedals, length


def player_reading(path):
    out = subprocess.run([NODE, str(JS_DIR / "dump_notes.js"), str(path)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def compare(path):
    ref_notes, ref_pedals, ref_len = mido_reference(path)
    js = player_reading(path)
    assert len(js["notes"]) == len(ref_notes)
    key_ref = sorted(ref_notes, key=lambda n: (n["startTick"], n["pitch"], n["ch"], n["endTick"] or 0))
    key_js = sorted(js["notes"], key=lambda n: (n[0], n[4], n[6], n[1]))
    dev = {"start": 0.0, "end": 0.0, "soundEnd": 0.0}
    for r, j in zip(key_ref, key_js):
        startTick, endTick, start, end, pitch, vel, ch, sound_end, _hand = j
        assert (startTick, pitch, vel, ch) == (r["startTick"], r["pitch"], r["vel"], r["ch"])
        assert endTick == r["endTick"]
        dev["start"] = max(dev["start"], abs(start - r["start"]))
        dev["end"] = max(dev["end"], abs(end - r["end"]))
        dev["soundEnd"] = max(dev["soundEnd"], abs(sound_end - r["soundEnd"]))
    assert len(js["pedals"]) == len(ref_pedals)
    dev["pedal"] = 0.0
    for (tk, t, ch, val), (rtk, rt, rch, rval) in zip(js["pedals"], ref_pedals):
        assert (tk, ch, val) == (rtk, rch, rval)
        dev["pedal"] = max(dev["pedal"], abs(t - rt))
    dev["duration"] = abs(js["duration"] - ref_len)
    return dev, len(ref_notes), len(ref_pedals)


# ---------------------------------------------------------------- synthetic files
def synthetic_midi(path, seed=7):
    """Type 1, 960 tpq, one tempo per beat (+ off-beat changes, one in a note track),
    sustain pedal, overlapping same-pitch notes, note_on vel 0 offs (running status)."""
    rng = random.Random(seed)
    tpb = 960
    mf = mido.MidiFile(type=1, ticks_per_beat=tpb)
    tempo = mido.MidiTrack()
    tempo.append(mido.MetaMessage("track_name", name="Tempo", time=0))
    abs_tempo = []
    for beat in range(260):
        abs_tempo.append((beat * tpb, rng.randint(250_000, 1_500_000)))
        if beat % 7 == 3:
            abs_tempo.append((beat * tpb + rng.randint(1, tpb - 1), rng.randint(200_000, 2_000_000)))
    abs_tempo.append((37 * tpb, 400_000))  # two tempo events on the same tick: last one wins
    abs_tempo.sort(key=lambda x: x[0])
    abs_meta = [(t, mido.MetaMessage("set_tempo", tempo=us)) for t, us in abs_tempo]
    abs_meta += [(0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
                 (16 * tpb, mido.MetaMessage("time_signature", numerator=7, denominator=8))]
    abs_meta.sort(key=lambda x: x[0])
    last = 0
    for t, msg in abs_meta:
        tempo.append(msg.copy(time=t - last))
        last = t
    mf.tracks.append(tempo)

    for ch, name, lo, hi in ((0, "Right Hand", 60, 96), (1, "Left Hand", 28, 60)):
        ev = []  # (tick, order, msg)
        t = 0
        for _ in range(420):
            t += rng.choice([0, 0, 1, 7, 120, 240, 480, 960])
            pitch = rng.randint(lo, hi)
            dur = rng.choice([1, 30, 240, 480, 1500, 4000])
            vel = rng.randint(1, 127)
            ev.append((t, 1, mido.Message("note_on", note=pitch, velocity=vel, channel=ch)))
            off = (mido.Message("note_on", note=pitch, velocity=0, channel=ch) if rng.random() < 0.5
                   else mido.Message("note_off", note=pitch, velocity=rng.randint(0, 127), channel=ch))
            ev.append((t + dur, 0, off))
            if rng.random() < 0.08:  # overlapping re-strike of the same key
                ev.append((t + dur // 3, 1, mido.Message("note_on", note=pitch, velocity=rng.randint(20, 120), channel=ch)))
                ev.append((t + dur + 17, 0, mido.Message("note_off", note=pitch, velocity=0, channel=ch)))
        # sustain pedal: frequent changes, some exactly on note ticks, half-pedal values
        pt = 0
        while pt < t:
            pt += rng.choice([240, 480, 960, 1920])
            ev.append((pt, 2, mido.Message("control_change", control=64, value=rng.choice([127, 100, 64]), channel=ch)))
            pt += rng.choice([1, 120, 480, 960])
            ev.append((pt, 2, mido.Message("control_change", control=64, value=rng.choice([0, 0, 63, 20]), channel=ch)))
        if ch == 1:  # a tempo change living in a note track
            ev.append((50 * tpb + 333, 3, mido.MetaMessage("set_tempo", tempo=350_000)))
            ev.append((51 * tpb, 3, mido.Message("program_change", program=0, channel=ch)))
            ev.append((52 * tpb, 3, mido.Message("pitchwheel", pitch=1000, channel=ch)))
        ev.sort(key=lambda x: (x[0], x[1]))
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        last = 0
        for tick, _o, msg in ev:
            tr.append(msg.copy(time=tick - last))
            last = tick
        mf.tracks.append(tr)
    mf.save(str(path))
    return path


def _vlq(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def raw_running_status_midi(path):
    """Hand-made format-0 file: running status across note on/off (vel 0), note_off
    with running status, sysex, an unknown meta, a channel-pressure (1 data byte),
    tempo changes and CC64 on two channels."""
    body = b""
    body += _vlq(0) + b"\xFF\x51\x03" + struct.pack(">I", 600000)[1:]
    body += _vlq(0) + b"\xF0\x05\x7E\x7F\x09\x01\xF7"           # sysex (GM on)
    body += _vlq(0) + b"\xFF\x7F\x03\x00\x00\x41"                 # sequencer-specific meta
    body += _vlq(0) + b"\x90\x3C\x50"                             # C4 on
    body += _vlq(10) + b"\x40\x60"                                # running: E4 on
    body += _vlq(0) + b"\xB0\x40\x7F"                             # pedal down ch0
    body += _vlq(95) + b"\x90\x3C\x00"                            # C4 off via vel 0
    body += _vlq(0) + b"\x43\x40"                                 # running: G4 on
    body += _vlq(200) + b"\x80\x40\x40"                           # E4 note_off
    body += _vlq(0) + b"\x43\x10"                                 # running note_off G4
    body += _vlq(0) + b"\xD0\x30"                                 # channel pressure (1 byte)
    body += _vlq(100) + b"\xFF\x51\x03" + struct.pack(">I", 250000)[1:]
    body += _vlq(1) + b"\x91\x24\x64"                             # ch1 C2 on
    body += _vlq(0) + b"\xB1\x40\x7F"                             # ch1 pedal down
    body += _vlq(480) + b"\x91\x24\x00"                           # ch1 C2 off (sustained)
    body += _vlq(120) + b"\x24\x50"                               # running: re-strike C2
    body += _vlq(240) + b"\x24\x00"                               # off
    body += _vlq(0) + b"\xB0\x40\x00"                             # pedal up ch0
    body += _vlq(240) + b"\xB1\x40\x00"                           # pedal up ch1
    body += _vlq(1000) + b"\xFF\x2F\x00"
    data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(body)) + body
    path.write_bytes(data)
    return path


# ---------------------------------------------------------------- tests
def test_synthetic_tempo_map_pedal_overlaps(tmp_path):
    path = synthetic_midi(tmp_path / "synthetic.mid")
    dev, n_notes, n_pedals = compare(path)
    assert n_notes > 800 and n_pedals > 100
    assert max(dev.values()) < MAX_DEV, dev
    assert max(dev.values()) < EXACT, dev


def test_raw_running_status(tmp_path):
    path = raw_running_status_midi(tmp_path / "raw.mid")
    dev, n_notes, n_pedals = compare(path)
    assert n_notes == 5 and n_pedals == 4
    assert max(dev.values()) < EXACT, dev
    js = player_reading(path)
    by_pitch = defaultdict(list)
    for n in js["notes"]:
        by_pitch[n[4]].append(n)
    c2 = sorted(by_pitch[0x24], key=lambda n: n[2])
    # first C2 is held by the ch1 pedal until its key is struck again (damped there)
    assert c2[0][7] == pytest.approx(c2[1][2], abs=1e-12)
    assert c2[0][7] > c2[0][3]


@pytest.mark.skipif(not SUNNY.exists(), reason="Sunny song folder not present")
def test_sunny_exact():
    dev, n_notes, _ = compare(SUNNY)
    assert n_notes > 1000
    assert max(dev.values()) < MAX_DEV, dev
    assert max(dev.values()) < EXACT, dev


def _scheduler(path):
    out = subprocess.run([NODE, str(JS_DIR / "scheduler_test.js"), str(path)],
                         capture_output=True, text=True)
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert out.returncode == 0, report
    assert report["nFailures"] == 0, report
    assert report["starts"] > 50
    assert report["maxStartDevSec"] < EXACT, report
    assert report["maxReleaseDevSec"] < EXACT, report
    return report


def test_scheduler_synthetic(tmp_path):
    report = _scheduler(synthetic_midi(tmp_path / "synthetic.mid", seed=11))
    assert report["heldStarts"] > 0 and report["releases"] > 50


@pytest.mark.skipif(not SUNNY.exists(), reason="Sunny song folder not present")
def test_scheduler_sunny():
    report = _scheduler(SUNNY)
    assert report["segments"] > 10  # play, seeks, rate changes and A-B loop wraps


def _export(path, groups=1):
    r = subprocess.run([NODE, str(JS_DIR / "export_test.js"), str(path), str(groups)],
                       capture_output=True, text=True, timeout=300)
    report = json.loads(r.stdout.strip().splitlines()[-1])
    assert report["ok"], report
    return report


def test_export_synthetic(tmp_path):
    """Video export: every frame once, in order, key frames every 2 s, the
    documented packing; the piano audio has every note's attack exactly at
    preroll + its MIDI time (it sounds like Play)."""
    report = _export(synthetic_midi(tmp_path / "synthetic.mid", seed=5))
    assert report["voices"] >= report["notes"] > 50 and report["worstAttackErr"] < 1e-9


def test_export_parallel_piano_renders_every_note_once(tmp_path):
    """The export's piano is rendered by several offline contexts in parallel."""
    report = _export(synthetic_midi(tmp_path / "synthetic.mid", seed=9), groups=4)
    assert report["groups"] == 4 and report["voices"] == report["notes"]


@pytest.mark.skipif(not SUNNY.exists(), reason="Sunny song folder not present")
def test_export_sunny():
    assert _export(SUNNY)["worstAttackErr"] < 1e-9


def test_write_player(tmp_path):
    from sheet2synth import player
    synthetic_midi(tmp_path / "synthesia.mid")
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "audio.m4a").write_bytes(b"\0" * 16)
    (tmp_path / "song.json").write_text(json.dumps({"schema": 1, "title": "Test </script> Song", "aligned": True}), encoding="utf-8")
    out = Path(player.write_player(tmp_path))
    assert out == tmp_path / "player.html"
    page = out.read_text(encoding="utf-8")
    assert "<title>Test &lt;/script&gt; Song</title>" in page
    assert '"audioUrl": "work/audio.m4a"' in page
    assert page.count("</script>") == 3            # nothing in the inlined content closes a script early
    for s in ("C4", "Ds4", "Fs4", "A0", "C8"):
        assert f'"{s}": "' in page
    assert Path(player.asset_dir(), "player.js").exists()

    # no audio, no song.json -> folder name and no audioUrl
    other = tmp_path / "Some Song"
    other.mkdir()
    (other / "synthesia.mid").write_bytes((tmp_path / "synthesia.mid").read_bytes())
    page2 = Path(player.write_player(other)).read_text(encoding="utf-8")
    assert "<title>Some Song</title>" in page2
    assert '"audioUrl": null' in page2

    # audio present but the MIDI isn't aligned to it -> no Original/Both (it would drift)
    (other / "work").mkdir()
    (other / "work" / "audio.m4a").write_bytes(b"\0" * 16)
    (other / "song.json").write_text(json.dumps({"title": "Grid", "aligned": False}), encoding="utf-8")
    assert '"audioUrl": null' in Path(player.write_player(other)).read_text(encoding="utf-8")


def test_no_network_references():
    js = (ROOT / "sheet2synth" / "web" / "player" / "player.js").read_text(encoding="utf-8")
    css = (ROOT / "sheet2synth" / "web" / "player" / "player.css").read_text(encoding="utf-8")
    for text in (js, css):
        assert "https://" not in text and "http://" not in text.replace("http://www.w3.org/2000/svg", "")
        assert "@import" not in text and "url(" not in text
