"""Keyboard instruments for the listener's training data, a check that each
one plays the pitch it is asked for, and the clip renderer.

    python listener_render.py vet [--only surge,dexed,...] [--new] [--workers 8]   # -> DATA/registry.json
    python listener_render.py render --split train --tag k --new-only --family-hours organ=16,keys=16
    python listener_render.py render --split train --hours 240 [--workers 10]
    python listener_render.py render --split test --hours 6
    python listener_render.py band --drums-only [--count 1500]            # unlabelled drum stems

Engines (all offline, no windows):
- fluid:  MuseScore_General.sf2 through FluidSynth (GM pianos, EPs, clavinet,
          harpsichord, celesta, organs, synth leads/pads; basses and drum kits
          for the band that is never labelled)
- sfizz:  sfz instruments through sfizz_render (Salamander grand; jRhodes3d, test only)
- surge:  Surge XT factory patches (Keys, Plucks, Pads, Polysynths, Leads, Brass; Basses for the band)
- dexed:  Dexed's built-in voices and generated DX7 electric-piano voices
- home:   our own numpy synth (additive subtractive-style patches, FM tines/reeds), endless random patches
- homekeys: our own organs (tonewheel drawbars with click, percussion, Leslie, drive; pipe ranks),
          clavinets, harpsichords and mallets (vibes, marimba, xylophone, glockenspiel, celesta),
          endless random patches; their pitch is known by construction, so vet skips the pitch
          and interval checks for them (a 16' or 5 1/3' drawbar is still the key's note)

Every instrument is rendered on test notes first (`vet`): the sounding
fundamental must match the key within 50 cents on most notes (a patch that is
consistently whole semitones off gets a transpose instead), a chord must sound
all its notes (no mono or legato patches), a single key must not sound extra
intervals (chord patches) or re-trigger (arpeggiators), and it must be audible.
The labels are the MIDI notes, so an instrument that fails can't be used.

A clip: 30 s of MAESTRO (train/validation/test split as published) or POP909
(song id % 10: 0 test, 5 validation, else train) through one instrument,
rendered with a 3 s pre-roll at 44.1 kHz, then mono 16 kHz FLAC in
DATA/clips/<split>/, labels (notes and pedal, seconds from the clip start) in
DATA/clips/<split>/index.jsonl.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

DATA = r"C:\Users\augus\s2s_data\listener"
SR = 44100          # rendering rate
SR_OUT = 16000      # model rate
CLIP = 30.0
PREROLL = 3.0
FLUID_DIR = os.path.join(DATA, r"tools\fluidsynth\fluidsynth-v2.6.3-win10-x64-cpp11\bin")
SF2 = os.path.join(DATA, r"instruments\musescore_general\MuseScore_General.sf2")
SFIZZ = os.path.join(DATA, r"tools\sfizz\bin\Release\sfizz_render.exe")
SALAMANDER = os.path.join(DATA, r"instruments\salamander\SalamanderGrandPianoV3_44.1khz16bit\SalamanderGrandPianoV3.sfz")
JRHODES = os.path.join(DATA, r"instruments\jrhodes3d\jlearman.jRhodes3d-master")
SURGE = os.path.join(DATA, r"plugins\surge_xt\Surge Synth Team\Surge XT.vst3\Contents\x86_64-win\Surge XT.vst3")
SURGE_PATCHES = os.path.join(DATA, r"plugins\surge_xt\Surge Synth Team\SurgeXTData\patches_factory")
DEXED = os.path.join(DATA, r"plugins\dexed\Dexed.vst3\Contents\x86_64-win\Dexed.vst3")
MAESTRO = os.path.join(DATA, r"maestro\maestro-v3.0.0")
POP909 = os.path.join(DATA, r"midi\pop909\POP909-Dataset-master\POP909")
REGISTRY = os.path.join(DATA, "registry.json")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# GM programs (bank 0) used as keyboard targets, by family
GM_KEYS = {0: "acoustic", 1: "acoustic", 2: "acoustic", 3: "acoustic", 4: "epiano", 5: "epiano",
           6: "keys", 7: "keys", 8: "keys", 9: "keys", 10: "keys", 11: "keys", 12: "keys", 13: "keys",
           16: "organ", 17: "organ", 18: "organ", 19: "organ", 20: "organ", 21: "organ",
           **{p: "synth" for p in range(80, 96)}}
GM_VARIANTS = {(8, 4): "epiano", (8, 5): "epiano", (8, 6): "keys", (8, 16): "organ", (8, 17): "organ",
               (8, 19): "organ", (8, 21): "organ", (8, 80): "synth", (20, 81): "synth"}   # (bank, program)
GM_BASS = list(range(32, 40))
GM_DRUM_KITS = [0, 8, 16, 24, 25, 32, 40]          # bank 128
SURGE_TARGET = {"Keys": "synth", "Plucks": "synth", "Pads": "synth", "Polysynths": "synth",
                "Leads": "synth", "Brass": "synth"}
SURGE_BAND = ("Basses",)


def surge_family(cat, name):
    """Surge's Keys folder holds organs, electric pianos and a harpsichord too."""
    n = name.lower()
    if cat == "Keys":
        if "organ" in n or "church" in n:
            return "organ"
        if "harpsi" in n:
            return "keys"
        if n.startswith("ep ") or "dx ep" in n or "suitcase" in n:
            return "epiano"
    return SURGE_TARGET[cat]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def h01(s):
    """Deterministic number in [0, 1) from a string (train/test splits by name)."""
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 2 ** 32


# ---------------------------------------------------------------- MIDI
def read_midi(path):
    """notes [(on, off, pitch, vel)], sustain pedal [(on, off)] in seconds.
    Overlapping notes of one pitch end the earlier one at the new onset."""
    import mido
    mf = mido.MidiFile(path)
    t = 0.0
    act, notes, ped, ped_on = {}, [], [], None
    for msg in mf:
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            if msg.note in act:
                a, v = act.pop(msg.note)
                notes.append((a, t, msg.note, v))
            act[msg.note] = (t, msg.velocity)
        elif msg.type in ("note_off", "note_on"):
            if msg.note in act:
                a, v = act.pop(msg.note)
                notes.append((a, max(t, a + 0.01), msg.note, v))
        elif msg.type == "control_change" and msg.control == 64:
            if msg.value >= 64 and ped_on is None:
                ped_on = t
            elif msg.value < 64 and ped_on is not None:
                ped.append((ped_on, t))
                ped_on = None
    for p, (a, v) in act.items():
        notes.append((a, max(t, a + 0.1), p, v))
    if ped_on is not None:
        ped.append((ped_on, t))
    notes = [n for n in notes if 21 <= n[2] <= 108]
    return sorted(notes), ped


def maestro_files(split):
    with open(os.path.join(MAESTRO, "maestro-v3.0.0.csv"), encoding="utf-8") as f:
        return [os.path.join(MAESTRO, r["midi_filename"]) for r in csv.DictReader(f) if r["split"] == split]


def pop909_split(i):
    return "test" if i % 10 == 0 else "validation" if i % 10 == 5 else "train"


def pop909_files(split):
    return [os.path.join(POP909, f"{i:03d}", f"{i:03d}.mid") for i in range(1, 910)
            if pop909_split(i) == split and os.path.exists(os.path.join(POP909, f"{i:03d}", f"{i:03d}.mid"))]


def window(notes, ped, t0, dur):
    """Notes and pedal sounding in [t0, t0 + dur), shifted to start at 0
    (notes that began before t0 keep a negative onset)."""
    ns = [(a - t0, b - t0, p, v) for a, b, p, v in notes if b > t0 and a < t0 + dur]
    ps = [(max(a, t0) - t0, min(b, t0 + dur) - t0) for a, b in ped if b > t0 and a < t0 + dur]
    return ns, ps


# ---------------------------------------------------------------- engines
_STATE = {}


def _fluid():
    if "fluid" not in _STATE:
        os.environ["PATH"] = FLUID_DIR + os.pathsep + os.environ.get("PATH", "")
        os.add_dll_directory(FLUID_DIR)
        import fluidsynth
        fs = fluidsynth.Synth(samplerate=float(SR), gain=0.5)
        for k, v in (("synth.reverb.active", 0), ("synth.chorus.active", 0), ("synth.polyphony", 256)):
            fs.setting(k, v)
        _STATE["fluid"] = (fs, fs.sfload(SF2))
    return _STATE["fluid"]


def _events(notes, ped, start):
    """Sorted (time, order, kind, a, b) from start (notes before start are
    dropped; pedal already down at start is pressed at start)."""
    ev = []
    for a, b, p, v in notes:
        if a >= start:
            ev += [(a, 2, "on", p, v), (b, 0, "off", p, 0)]
    for a, b in ped:
        if b > start:
            ev += [(max(a, start), 1, "cc", 64, 127), (b, 1, "cc", 64, 0)]
    return sorted(ev)


def render_fluid(inst, notes, ped, dur):
    fs, sfid = _fluid()
    fs.system_reset()
    chan = 9 if inst.get("bank") == 128 else 0
    fs.program_select(chan, sfid, inst.get("bank", 0), inst["program"])
    out, now = [], 0.0
    for t, _, k, a, b in _events(notes, ped, 0.0) + [(dur, 9, "end", 0, 0)]:
        t = min(max(t, 0.0), dur)
        n = int(round(t * SR)) - int(round(now * SR))
        if n > 0:
            out.append(fs.get_samples(n))
            now = t
        if k == "on":
            fs.noteon(chan, a, b)
        elif k == "off":
            fs.noteoff(chan, a)
        elif k == "cc":
            fs.cc(chan, a, b)
    y = np.concatenate(out).astype(np.float32).reshape(-1, 2).mean(1) / 32768.0 if out else np.zeros(0, np.float32)
    return _fit(y, dur)


def _fit(y, dur):
    n = int(round(dur * SR))
    return np.pad(y, (0, max(0, n - len(y))))[:n].astype(np.float32)


def _write_midi(path, notes, ped, dur):
    import mido
    mf = mido.MidiFile(ticks_per_beat=960)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000))     # 1920 ticks per second
    last = 0
    for t, _, k, a, b in _events(notes, ped, 0.0):
        tick = int(round(max(t, 0.0) * 1920))
        m = (mido.Message("note_on", note=a, velocity=b) if k == "on" else
             mido.Message("note_off", note=a) if k == "off" else mido.Message("control_change", control=a, value=b))
        tr.append(m.copy(time=tick - last))
        last = tick
    tr.append(mido.MetaMessage("end_of_track", time=max(0, int(round(dur * 1920)) - last)))
    mf.save(path)


def render_sfizz(inst, notes, ped, dur):
    import soundfile as sf
    tmp = _STATE.setdefault("tmp", tempfile.mkdtemp(prefix="s2s-sfizz-"))
    mid, wav = os.path.join(tmp, "in.mid"), os.path.join(tmp, "out.wav")
    _write_midi(mid, notes, ped, dur)
    r = subprocess.run([SFIZZ, "--sfz", inst["sfz"], "--midi", mid, "--wav", wav, "-s", str(SR), "--use-eot",
                        "-p", "256"], capture_output=True, text=True, creationflags=NO_WINDOW)
    if r.returncode:
        raise RuntimeError(f"sfizz_render failed: {r.stdout[-200:]} {r.stderr[-200:]}")
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    assert sr == SR
    return _fit(y.mean(1), dur)


def _plugin(kind):
    key = "plugin_" + kind
    if key not in _STATE:
        import pedalboard
        _STATE[key] = pedalboard.load_plugin(SURGE if kind == "surge" else DEXED)
        _STATE[key + "_patch"] = None
    return _STATE[key]


def _set_surge_patch(pl, path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from juce_state import set_component
    set_component(pl, open(path, "rb").read()[60:])      # fxp header (60 bytes) + Surge's patch chunk
    # Surge applies a new patch a block or two later: the first render after a switch is silent.
    # (The very first switch in a process also waits ~25 s for Surge's startup work.)
    probe = [(bytes([0x90, 60, 100]), 0.0), (bytes([0x80, 60, 0]), 0.6)]
    for _ in range(8):
        y = pl(probe, duration=1.0, sample_rate=SR, num_channels=2, buffer_size=512, reset=False)
        if np.sqrt(np.mean(np.asarray(y) ** 2)) > 1e-5:
            break


def _set_dexed(pl, inst):
    if "program" in inst:
        pl.parameters["program"].raw_value = inst["program"] / 31.0
    for k, raw in (inst.get("params") or {}).items():
        pl.parameters[k].raw_value = float(raw)


def render_vst(inst, notes, ped, dur):
    kind = inst["engine"]
    pl = _plugin(kind)
    if _STATE.get("plugin_" + kind + "_patch") != inst["id"]:
        if kind == "surge":
            _set_surge_patch(pl, inst["patch"])
        else:
            _set_dexed(pl, inst)
        _STATE["plugin_" + kind + "_patch"] = inst["id"]
    pl.reset()
    msgs = []
    for t, _, k, a, b in _events(notes, ped, 0.0):
        t = max(t, 0.0)
        if t >= dur:
            continue
        msgs.append(((bytes([0x90, a, b]) if k == "on" else bytes([0x80, a, 0]) if k == "off" else
                      bytes([0xB0, a, b])), t))
    y = pl(msgs, duration=dur, sample_rate=SR, num_channels=2, buffer_size=512, reset=True)
    return _fit(np.asarray(y, np.float32).mean(0), dur)


# ---- our own synth (numpy), rendered straight at the model rate
def _adsr(n, sr, a, d, s, r, held):
    """Amplitude envelope of n samples, key held for `held` s, then release r."""
    t = np.arange(n) / sr
    env = np.where(t < a, t / max(a, 1e-4), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-3)))
    rel = t >= held
    if rel.any():
        lvl = float(env[min(int(held * sr), n - 1)])
        env[rel] = lvl * np.exp(-(t[rel] - held) / max(r, 1e-3))
    return env


def home_patch(seed):
    r = random.Random(seed)
    kind = r.choice(["additive", "additive", "fm_ep", "fm_ep", "reed"])
    p = {"kind": kind, "seed": seed}
    if kind == "additive":
        p.update(wave=r.choice(["saw", "square", "triangle", "pulse", "sine_stack"]),
                 unison=r.choice([1, 1, 2, 3]), detune=r.uniform(2, 25),
                 attack=r.choice([r.uniform(0.002, 0.02), r.uniform(0.02, 0.15), r.uniform(0.15, 0.8)]),
                 decay=r.uniform(0.1, 2.0), sustain=r.choice([0.0, r.uniform(0.2, 1.0)]),
                 release=r.uniform(0.05, 1.5), cutoff=r.uniform(1.5, 12.0), env_amt=r.uniform(0, 20),
                 fdecay=r.uniform(0.05, 1.5), pulse_w=r.uniform(0.1, 0.5), vel_bright=r.uniform(0, 1))
    elif kind == "fm_ep":
        p.update(index=r.uniform(0.5, 4.0), idecay=r.uniform(0.05, 0.6), tine_ratio=r.choice([7, 11, 13, 14, 17]),
                 tine_amt=r.uniform(0.0, 0.6), tine_decay=r.uniform(0.01, 0.08), decay=r.uniform(0.8, 4.0),
                 release=r.uniform(0.05, 0.4), detune=r.uniform(0, 6), vel_bright=r.uniform(0.3, 1.0),
                 trem_rate=r.uniform(3, 7), trem=r.choice([0.0, 0.0, r.uniform(0.05, 0.4)]))
    else:   # reed (wurli-like): odd-heavy spectrum, soft clipping
        p.update(drive=r.uniform(1.0, 6.0), decay=r.uniform(0.6, 3.0), release=r.uniform(0.05, 0.3),
                 attack=r.uniform(0.001, 0.01), vel_bright=r.uniform(0.3, 1.0))
    return p


def _home_note(p, f0, vel, held, sr, rng):
    v = vel / 127.0
    kind = p["kind"]
    if kind == "additive":
        dur = held + min(4 * p["release"], 2.0)
        if p["sustain"] < 0.01:                              # decays to silence while held
            dur = min(dur, p["attack"] + 7 * p["decay"])
        n = int((dur + 0.02) * sr)
        t = np.arange(n) / sr
        amp = _adsr(n, sr, p["attack"], p["decay"], p["sustain"], p["release"], held)
        kmax = max(1, int((sr / 2 - 200) / f0))
        k = np.arange(1, min(kmax, 200) + 1)
        w = p["wave"]
        if w == "saw":
            ak = 1.0 / k
        elif w == "square":
            ak = np.where(k % 2 == 1, 1.0 / k, 0.0)
        elif w == "triangle":
            ak = np.where(k % 2 == 1, 1.0 / k ** 2, 0.0)
        elif w == "pulse":
            ak = np.abs(np.sin(np.pi * k * p["pulse_w"])) / k
        else:
            ak = np.exp(-0.5 * (k - 1)) + (k == 3) * 0.3
        # band-limited single-cycle tables through a 2-pole low-pass at the resting cutoff and at
        # the envelope's peak cutoff; the filter envelope crossfades between them
        cut0 = max(20.0, f0 * p["cutoff"] * (1 + p["vel_bright"] * (v - 0.5)))
        cut1 = cut0 + p["env_amt"] * f0
        N = 2048
        ph0 = rng.uniform(0, 2 * np.pi, len(k))
        tabs = []
        for cut in (cut0, cut1):
            spec = np.zeros(N // 2 + 1, complex)
            g = 1.0 / np.sqrt(1 + (k * f0 / cut) ** 4)
            spec[k] = ak * g * np.exp(1j * (ph0 - np.pi / 2)) * N / 2
            tabs.append(np.append(np.fft.irfft(spec, N), 0.0).astype(np.float32))   # sin series, wrap sample
        fenv = np.exp(-t / p["fdecay"]).astype(np.float32)
        y = np.zeros(n, np.float32)
        for u in range(p["unison"]):
            det = 2 ** ((p["detune"] * (u - (p["unison"] - 1) / 2) / max(1, p["unison"] - 1)) / 1200) if p["unison"] > 1 else 1.0
            pos = ((f0 * det * t + rng.uniform()) % 1.0) * N
            i0 = pos.astype(np.int64)
            fr_ = (pos - i0).astype(np.float32)
            lo = tabs[0][i0] * (1 - fr_) + tabs[0][i0 + 1] * fr_
            hi = tabs[1][i0] * (1 - fr_) + tabs[1][i0 + 1] * fr_
            y += lo + fenv * (hi - lo)
        return y * amp / max(1, p["unison"]) ** 0.5 * (0.2 + 0.8 * v)
    if kind == "fm_ep":
        n = int((min(held, 7 * p["decay"]) + min(4 * p["release"], 2.0) + 0.02) * sr)
        t = np.arange(n) / sr
        amp = np.exp(-t / (p["decay"] * (1.5 if f0 < 200 else 1.0))) * np.minimum(1, t / 0.002)
        rel = t >= held
        if rel.any():
            amp[rel] = amp[min(int(held * sr), n - 1)] * np.exp(-(t[rel] - held) / p["release"])
        idx = p["index"] * (0.3 + p["vel_bright"] * v) * np.exp(-t / p["idecay"])
        det = 2 ** (p["detune"] / 1200)
        y = np.sin(2 * np.pi * f0 * t + idx * np.sin(2 * np.pi * f0 * det * t))
        y += p["tine_amt"] * v * np.exp(-t / p["tine_decay"]) * np.sin(2 * np.pi * f0 * p["tine_ratio"] * t)
        if p["trem"]:
            y *= 1 - p["trem"] * 0.5 * (1 + np.sin(2 * np.pi * p["trem_rate"] * t))
        return (y * amp * (0.15 + 0.85 * v)).astype(np.float32)
    n = int((min(held, 7 * p["decay"]) + min(4 * p["release"], 2.0) + 0.02) * sr)
    t = np.arange(n) / sr
    amp = np.exp(-t / p["decay"]) * np.minimum(1, t / p["attack"])
    rel = t >= held
    if rel.any():
        amp[rel] = amp[min(int(held * sr), n - 1)] * np.exp(-(t[rel] - held) / p["release"])
    base = np.sin(2 * np.pi * f0 * t) + 0.3 * np.sin(2 * np.pi * 2 * f0 * t)
    d = p["drive"] * (0.4 + p["vel_bright"] * v)
    y = np.tanh(d * base * np.exp(-t / (p["decay"] * 0.5))) / np.tanh(d)
    return (y * amp * (0.15 + 0.85 * v)).astype(np.float32)


# ---- keyboards the soundfont barely covers: organs, clavinet, harpsichord, mallets (home2 patches)
DRAWBAR_RATIOS = (0.5, 1.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)      # 16' 5 1/3' 8' 4' 2 2/3' 2' 1 3/5' 1 1/3' 1'
DRAWBAR_PRESETS = ("008000000", "888000000", "868000000", "888800000", "808000008", "888888888", "668000000",
                   "006876540", "888000888", "838000000", "688600000", "007740003", "800000888", "886000000")


def keys_patch(seed, kind=None):
    """Organ / clavinet / harpsichord / mallet patch for our synth (family by kind)."""
    r = random.Random(seed)
    kind = kind or r.choice(["tonewheel", "tonewheel", "pipe", "clav", "harpsi", "mallet"])
    p = {"kind": kind, "seed": seed}
    if kind == "tonewheel":
        bars = [int(c) for c in r.choice(DRAWBAR_PRESETS)] if r.random() < 0.6 else \
            [r.choice([0, 0, r.randint(1, 8)]) for _ in range(9)]
        bars[2] = max(bars[2], r.randint(4, 8))               # the 8' sets the pitch: keep it there
        bars[0] = min(bars[0], bars[2])                        # 16' never louder than the 8'
        p.update(bars=bars, click=r.uniform(0.0, 0.5), perc=r.choice([0, 0, 2.0, 3.0]), perc_decay=r.uniform(0.15, 0.6),
                 perc_amt=r.uniform(0.3, 1.0), leslie=r.choice([0.0, 0.8, 6.5]) * r.uniform(0.85, 1.15),
                 leslie_amt=r.uniform(0.2, 0.7), vib=r.choice([0.0, 0.0, r.uniform(0.002, 0.006)]),
                 drive=r.choice([0.0, 0.0, r.uniform(0.5, 4.0)]), release=r.uniform(0.01, 0.06))
    elif kind == "pipe":
        p.update(ranks=r.choice([[1.0], [1.0, 2.0], [1.0, 2.0, 4.0], [0.5, 1.0, 2.0], [1.0, 3.0, 4.0, 6.0, 8.0],
                                 [1.0, 2.0, 3.0, 4.0]]),
                 tone=r.choice(["flute", "principal", "reed", "string"]), attack=r.uniform(0.02, 0.09),
                 chiff=r.uniform(0.0, 0.4), release=r.uniform(0.05, 0.25), trem=r.choice([0.0, 0.0, r.uniform(0.1, 0.3)]))
    elif kind == "clav":
        p.update(pluck=r.uniform(0.04, 0.2), pickup=r.uniform(0.05, 0.25), pickup2=r.choice([None, r.uniform(0.3, 0.5)]),
                 decay=r.uniform(0.6, 2.5), damp=r.uniform(0.6, 3.0), mute=r.choice([0.0, 0.0, r.uniform(0.4, 0.85)]),
                 inharm=r.uniform(0.0, 3e-4), thunk=r.uniform(0.05, 0.35), wah=r.choice([0.0, 0.0, r.uniform(1.0, 6.0)]),
                 drive=r.choice([0.0, r.uniform(0.5, 3.0)]), vel_bright=r.uniform(0.3, 1.0))
    elif kind == "harpsi":
        p.update(pluck=r.uniform(0.06, 0.14), choirs=r.choice([[1.0], [1.0, 1.0], [1.0, 2.0], [1.0, 1.0, 2.0]]),
                 detune=r.uniform(1.0, 6.0), decay=r.uniform(2.0, 6.0), hf_decay=r.uniform(1.5, 4.0),
                 thunk=r.uniform(0.05, 0.3), buff=r.choice([0.0, 0.0, r.uniform(0.4, 0.9)]))
    else:   # mallet: vibraphone, marimba, xylophone, glockenspiel, celesta-like bars
        bar = r.choice(["vibes", "marimba", "xylo", "glock", "celesta"])
        ratios = {"vibes": [1.0, 4.0, 10.0], "marimba": [1.0, 3.9, 9.2], "xylo": [1.0, 3.0, 6.0],
                  "glock": [1.0, 2.76, 5.4], "celesta": [1.0, 4.0, 8.7]}[bar]
        p.update(bar=bar, ratios=ratios, decay={"vibes": r.uniform(2.0, 5.0), "marimba": r.uniform(0.4, 1.4),
                                                "xylo": r.uniform(0.2, 0.7), "glock": r.uniform(2.0, 5.0),
                                                "celesta": r.uniform(1.0, 2.5)}[bar],
                 hardness=r.uniform(0.2, 1.0), motor=r.uniform(3.0, 7.0) if bar == "vibes" and r.random() < 0.5 else 0.0,
                 damped=bar in ("vibes", "celesta"), release=r.uniform(0.05, 0.3))
    return p


KEYS_FAMILY = {"tonewheel": "organ", "pipe": "organ", "clav": "keys", "harpsi": "keys", "mallet": "keys"}


def _partials(f0, sr, ratios, amps, taus, n, t, rng):
    """Sum of decaying sines (ratios x f0), skipping any above 0.45 sr."""
    y = np.zeros(n, np.float32)
    for k, a, tau in zip(ratios, amps, taus):
        f = f0 * k
        if f >= 0.45 * sr or a <= 0:
            continue
        m = n if tau > 1e6 else min(n, int(7 * tau * sr) + 1)        # stop once it has decayed ~60 dB
        tt = t[:m]
        y[:m] += (a * np.exp(-tt / tau) * np.sin(2 * np.pi * f * tt + rng.uniform(0, 2 * np.pi))).astype(np.float32)
    return y


def _keys_note(p, f0, vel, held, sr, rng):
    v = vel / 127.0
    kind = p["kind"]
    if kind in ("tonewheel", "pipe"):
        n = int((held + 6 * p["release"] + 0.02) * sr)
        t = np.arange(n) / sr
        rel = np.where(t < held, 1.0, np.exp(-(t - held) / p["release"])).astype(np.float32)
        if kind == "tonewheel":
            ratios = [r for r, b in zip(DRAWBAR_RATIOS, p["bars"]) if b]
            amps = [10 ** ((b - 8) * 3 / 20) for b in p["bars"] if b]
            vib = 1 + p["vib"] * np.sin(2 * np.pi * 6.8 * t)
            ph = 2 * np.pi * f0 * np.cumsum(vib) / sr
            y = np.zeros(n, np.float32)
            for r_, a in zip(ratios, amps):
                if f0 * r_ < 0.45 * sr:
                    y += (a * np.sin(r_ * ph + rng.uniform(0, 2 * np.pi))).astype(np.float32)
            att = np.minimum(1.0, t / 0.004).astype(np.float32)
            y *= att
            if p["perc"]:
                y += (p["perc_amt"] * (0.5 + 0.5 * v) * np.exp(-t / p["perc_decay"]) *
                      np.sin(p["perc"] * ph)).astype(np.float32)
            if p["click"]:
                nc = int(0.006 * sr)
                y[:nc] += (p["click"] * rng.standard_normal(nc) * np.hanning(nc)).astype(np.float32)
            if p["drive"]:
                y = np.tanh(p["drive"] * y / (np.abs(y).max() + 1e-6)) / np.tanh(p["drive"])
            if p["leslie"]:
                y *= (1 - p["leslie_amt"] * 0.5 * (1 + np.sin(2 * np.pi * p["leslie"] * t + rng.uniform(0, 6.3)))).astype(np.float32)
        else:
            harm = {"flute": lambda k: np.exp(-1.2 * (k - 1)), "principal": lambda k: 1.0 / k ** 1.3,
                    "reed": lambda k: 1.0 / k ** 0.7, "string": lambda k: 1.0 / k ** 0.9}[p["tone"]]
            y = np.zeros(n, np.float32)
            for rank in p["ranks"]:
                kk = np.arange(1, 16)
                y += _partials(f0 * rank, sr, kk, harm(kk) / rank, [1e9] * len(kk), n, t, rng)
            att = (1 - np.exp(-t / p["attack"])).astype(np.float32)
            y *= att
            if p["chiff"]:
                nc = int(0.05 * sr)
                y[:nc] += (p["chiff"] * rng.standard_normal(nc) * np.exp(-np.arange(nc) / (0.012 * sr))).astype(np.float32)
            if p["trem"]:
                y *= (1 - p["trem"] * 0.5 * (1 + np.sin(2 * np.pi * 5.5 * t))).astype(np.float32)
        return (y * rel * (0.6 + 0.4 * v) / (np.abs(y).max() + 1e-6)).astype(np.float32)
    if kind in ("clav", "harpsi"):
        n = int((min(held, 8.0) + 0.4) * sr)
        t = np.arange(n) / sr
        kk = np.arange(1, 60)
        x0 = p["pluck"]
        if kind == "clav":
            B = p["inharm"]
            ratios = kk * np.sqrt(1 + B * kk ** 2)
            amps = np.abs(np.sin(np.pi * kk * x0)) / kk ** (1.6 - 0.8 * p["vel_bright"] * v)
            amps = amps * np.abs(np.sin(np.pi * kk * p["pickup"]))
            if p["pickup2"]:
                amps = amps + 0.7 * np.abs(np.sin(np.pi * kk * p["pickup2"])) * amps
            taus = p["decay"] / (1 + 0.04 * kk ** 1.5) * (1 - p["mute"] * 0.9)
            y = _partials(f0, sr, ratios, amps, taus, n, t, rng)
            if p["wah"]:                                   # auto-wah: two band-passes, crossfaded by an LFO
                from scipy.signal import lfilter
                bands = []
                for fc in (500.0, 1700.0):
                    w0 = 2 * np.pi * fc / sr
                    al = np.sin(w0) / 4
                    bands.append(lfilter([al, 0, -al], [1 + al, -2 * np.cos(w0), 1 - al], y).astype(np.float32))
                g = (0.5 + 0.5 * np.sin(2 * np.pi * p["wah"] * t + rng.uniform(0, 6.3))).astype(np.float32)
                y = 0.4 * y + 2.0 * ((1 - g) * bands[0] + g * bands[1])
            if p["drive"]:
                y = np.tanh(p["drive"] * y / (np.abs(y).max() + 1e-6)) / np.tanh(p["drive"])
            off_tau = 0.03 / p["damp"]
        else:
            y = np.zeros(n, np.float32)
            for ci, c in enumerate(p["choirs"]):
                det = 2 ** ((ci - (len(p["choirs"]) - 1) / 2) * p["detune"] / 1200)
                amps = np.abs(np.sin(np.pi * kk * x0)) / kk ** 0.9
                if p["buff"]:
                    amps = amps * np.exp(-kk * p["buff"] * 0.15)
                taus = p["decay"] * (1.6 if f0 < 150 else 1.0) / (1 + kk / p["hf_decay"] / 4)
                y += _partials(f0 * c * det, sr, kk, amps / c, taus, n, t, rng)
            off_tau = 0.05
        rel = np.where(t < held, 1.0, np.exp(-(t - held) / off_tau)).astype(np.float32)
        y = y * rel
        nt = int(0.012 * sr)
        i_off = min(int(held * sr), n - nt)
        if p["thunk"] and i_off > 0:                         # key-off thunk (damper / jack falling back)
            y[i_off:i_off + nt] += (p["thunk"] * 0.3 * rng.standard_normal(nt) * np.hanning(nt)).astype(np.float32)
        att = np.minimum(1.0, t / 0.0015).astype(np.float32)
        gain = (0.2 + 0.8 * v) if kind == "clav" else 0.8
        return (y * att * gain / (np.abs(y).max() + 1e-6)).astype(np.float32)
    # mallets
    dec = p["decay"] * (1.5 if f0 < 300 else 1.0) * (0.6 if f0 > 1500 else 1.0)
    damped = p["damped"]
    n = int(((min(held, 6 * dec) + 0.4) if damped else 6 * dec + 0.05) * sr)
    n = max(n, int(0.1 * sr))
    t = np.arange(n) / sr
    h = p["hardness"] * (0.4 + 0.6 * v)
    amps = [1.0, 0.25 + 0.6 * h, 0.05 + 0.4 * h ** 2]
    taus = [dec, dec / 3.5, dec / 8]
    y = _partials(f0, sr, p["ratios"], amps, taus, n, t, rng)
    nc = int(0.004 * sr)
    y[:nc] += (0.2 * h * rng.standard_normal(nc) * np.hanning(nc)).astype(np.float32)
    if p["motor"]:
        y *= (1 - 0.35 * 0.5 * (1 + np.sin(2 * np.pi * p["motor"] * t))).astype(np.float32)
    if damped:
        y *= np.where(t < held, 1.0, np.exp(-(t - held) / p["release"])).astype(np.float32)
    return (y * (0.15 + 0.85 * v) / (np.abs(y).max() + 1e-6)).astype(np.float32)


def render_home(inst, notes, ped, dur, sr=SR_OUT):
    """Our synth, rendered at the model rate (16 kHz): sustain pedal holds notes."""
    p = inst["patch"]
    rng = np.random.default_rng(p["seed"])
    n = int(round(dur * sr))
    y = np.zeros(n + sr * 8, np.float32)
    note_fn = _keys_note if p["kind"] in KEYS_FAMILY else _home_note
    for a, b, pitch, vel in notes:
        if a < 0:
            continue
        off = b
        for pa, pb in ped:
            if pa <= b < pb:
                off = pb
        f0 = 440.0 * 2 ** ((pitch - 69) / 12)
        s = note_fn(p, f0, vel, max(0.02, off - a), sr, rng)
        nf = min(len(s), int(0.01 * sr))
        s[-nf:] *= np.linspace(1, 0, nf, dtype=np.float32)
        i = int(round(a * sr))
        if i >= n:
            continue
        m = min(len(s), len(y) - i)
        y[i:i + m] += s[:m]
    return y[:n]


def render(inst, notes, ped, dur):
    """Mono float32 audio at SR (SR_OUT for the home synth) for notes in [0, dur)."""
    tr = inst.get("transpose", 0)
    if tr:
        notes = [(a, b, p - tr, v) for a, b, p, v in notes if 0 <= p - tr <= 127]
    e = inst["engine"]
    if e == "fluid":
        return render_fluid(inst, notes, ped, dur)
    if e == "sfizz":
        return render_sfizz(inst, notes, ped, dur)
    if e in ("surge", "dexed"):
        return render_vst(inst, notes, ped, dur)
    if e in ("home", "homekeys"):
        return render_home(inst, notes, ped, dur)
    raise ValueError(e)


def engine_sr(inst):
    return SR_OUT if inst["engine"] in ("home", "homekeys") else SR


# ---------------------------------------------------------------- candidates
def dexed_ep_voice(seed):
    """A DX7 electric-piano voice in the classic layout (algorithm 5: three
    carrier/modulator pairs; one pair a high-ratio 'tine'), randomized.
    Values are Dexed raw parameters (0..1)."""
    r = random.Random(seed)
    lv = lambda x: x / 99.0
    p = {"algorithm": (5 - 1) / 31, "feedback": r.randint(0, 7) / 7, "transpose": 0.5,
         "lfo_pm_depth": 0.0, "lfo_amp_depth": lv(r.choice([0, 0, r.randint(5, 30)])),
         "lfo_rate": lv(r.randint(25, 45)), "mono_mode": 0.0, "output": 1.0, "cutoff": 1.0, "resonance": 0.0}
    for k in range(1, 5):
        p.update({f"pitch_eg_level{k}": 50 / 99, f"pitch_eg_rate{k}": 1.0})
    ratios = {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: r.choice([7, 11, 13, 14, 15, 17])}
    for op in range(1, 7):
        carrier = op in (1, 3, 5)
        p[f"op{op}_switch"] = 1.0
        p[f"op{op}_mode"] = 0.0
        p[f"op{op}_frequency_coarse"] = ratios[op] / 31
        p[f"op{op}_frequency_fine"] = 0.0
        p[f"op{op}_detune"] = (7 + r.randint(-3, 3)) / 14
        p[f"op{op}_output_level"] = lv(r.randint(90, 99) if carrier else r.randint(40, 85))
        p[f"op{op}_key_velocity"] = (r.randint(0, 3) if carrier else r.randint(3, 7)) / 7
        p[f"op{op}_rate_scaling"] = r.randint(1, 4) / 7
        decay2 = r.randint(15, 40) if carrier else r.randint(25, 70)
        p.update({f"op{op}_eg_rate1": lv(r.randint(92, 99)), f"op{op}_eg_level1": 1.0,
                  f"op{op}_eg_rate2": lv(decay2), f"op{op}_eg_level2": lv(r.randint(60, 95)),
                  f"op{op}_eg_rate3": lv(r.randint(15, 35)), f"op{op}_eg_level3": 0.0,
                  f"op{op}_eg_rate4": lv(r.randint(45, 80)), f"op{op}_eg_level4": 0.0,
                  f"op{op}_amp_mode_sens": 0.0})
    return p


DX7_CARRIERS = {1: (1, 3), 2: (1, 3), 3: (1, 4), 4: (1, 4), 5: (1, 3, 5), 6: (1, 3, 5), 7: (1, 3), 8: (1, 3),
                9: (1, 3), 10: (1, 4), 11: (1, 4), 12: (1, 3), 13: (1, 3), 14: (1, 3), 15: (1, 3), 16: (1,),
                17: (1,), 18: (1,), 19: (1, 4, 5), 20: (1, 2, 4), 21: (1, 2, 4, 5), 22: (1, 3, 4, 5),
                23: (1, 2, 4, 5), 24: (1, 2, 3, 4, 5), 25: (1, 2, 3, 4, 5), 26: (1, 2, 4), 27: (1, 2, 4),
                28: (1, 3, 6), 29: (1, 2, 3, 5), 30: (1, 2, 3, 6), 31: (1, 2, 3, 4, 5), 32: (1, 2, 3, 4, 5, 6)}


def _dx_base(r, alg, feedback, lfo_pm=0, lfo_amp=0, lfo_rate=35):
    p = {"algorithm": (alg - 1) / 31, "feedback": feedback / 7, "transpose": 0.5, "lfo_pm_depth": lfo_pm / 99,
         "lfo_amp_depth": lfo_amp / 99, "lfo_rate": lfo_rate / 99, "mono_mode": 0.0, "output": 1.0, "cutoff": 1.0,
         "resonance": 0.0}
    for k in range(1, 5):
        p.update({f"pitch_eg_level{k}": 50 / 99, f"pitch_eg_rate{k}": 1.0})
    return p


def _dx_op(p, op, coarse, level, vel, eg, detune=7, scaling=0):
    """eg: (r1, l1, r2, l2, r3, l3, r4, l4) in DX7 units 0..99."""
    lv = lambda x: x / 99.0
    p.update({f"op{op}_switch": 1.0, f"op{op}_mode": 0.0, f"op{op}_frequency_coarse": coarse / 31,
              f"op{op}_frequency_fine": 0.0, f"op{op}_detune": detune / 14, f"op{op}_output_level": lv(level),
              f"op{op}_key_velocity": vel / 7, f"op{op}_rate_scaling": scaling / 7, f"op{op}_amp_mode_sens": 0.0})
    for i in range(4):
        p[f"op{op}_eg_rate{i + 1}"] = lv(eg[2 * i])
        p[f"op{op}_eg_level{i + 1}"] = lv(eg[2 * i + 1])


def dexed_organ_voice(seed):
    """Algorithm 32 (six sine carriers, like drawbars): coarse 0 = 16', 1 = 8', 2 = 4', 3 = 2 2/3' ..."""
    r = random.Random(seed)
    p = _dx_base(r, 32, r.randint(0, 3), lfo_pm=r.choice([0, 0, r.randint(3, 10)]),
                 lfo_amp=r.choice([0, 0, r.randint(5, 25)]), lfo_rate=r.randint(30, 60))
    coarse = [1, r.choice([1, 2])] + [r.choice([0, 2, 3, 4, 6, 8]) for _ in range(4)]
    rel = r.randint(55, 90)
    perc = r.random() < 0.3
    for op in range(1, 7):
        c = coarse[op - 1]
        level = r.randint(92, 99) if op == 1 else min(r.choice([0, r.randint(60, 95)]), 85 if c == 0 else 99)
        eg = (99, 99, 99, 99, 99, 99, rel, 0)
        if perc and op == 6 and c in (2, 3, 4):              # percussion: a harmonic that decays while held
            eg, level = (99, 99, r.randint(40, 65), 0, 50, 0, rel, 0), r.randint(80, 95)
        _dx_op(p, op, c, level, 0, eg, detune=7 + r.randint(-2, 2))
    return p


def dexed_clav_voice(seed):
    """Plucked/struck keys (clavinet, harpsichord-like): bright modulators with fast decays, no sustain."""
    r = random.Random(seed)
    alg = r.choice([1, 3, 5, 5])
    p = _dx_base(r, alg, r.randint(3, 7))
    car = DX7_CARRIERS[alg]
    cdec, rel = r.randint(30, 60), r.randint(70, 95)
    for op in range(1, 7):
        if op in car:
            _dx_op(p, op, r.choice([1, 1, 1, 2]), r.randint(88, 99), r.randint(2, 5),
                   (99, 99, cdec + r.randint(-5, 5), r.randint(40, 75), r.randint(20, 45), 0, rel, 0),
                   detune=7 + r.randint(-3, 3), scaling=r.randint(1, 4))
        else:
            _dx_op(p, op, r.choice([1, 1, 2, 3, 5, 7]), r.randint(65, 92), r.randint(4, 7),
                   (99, 99, r.randint(55, 85), r.randint(20, 60), r.randint(30, 50), 0, 80, 0),
                   detune=7 + r.randint(-3, 3), scaling=r.randint(2, 5))
    return p


def dexed_random_voice(seed):
    """Any algorithm, mostly harmonic ratios, random envelopes (vet keeps the ones that play their key)."""
    r = random.Random(seed)
    alg = r.randint(1, 32)
    p = _dx_base(r, alg, r.randint(0, 7), lfo_pm=r.choice([0, 0, 0, r.randint(2, 8)]),
                 lfo_amp=r.choice([0, 0, r.randint(5, 30)]), lfo_rate=r.randint(20, 60))
    car = DX7_CARRIERS[alg]
    for op in range(1, 7):
        sustain = r.choice([0, r.randint(40, 99)])
        eg = (r.choice([99, 99, r.randint(45, 99)]), 99, r.randint(20, 80), r.randint(50, 99), r.randint(10, 60),
              sustain, r.randint(30, 90), 0)
        if op in car:
            _dx_op(p, op, r.choice([1, 1, 1, 2]), r.randint(85, 99), r.randint(0, 5), eg, detune=7 + r.randint(-4, 4))
        else:
            _dx_op(p, op, r.choice([1, 1, 2, 2, 3, 4, 5, 6, 7, 8]), r.randint(0, 90), r.randint(0, 7), eg,
                   detune=7 + r.randint(-4, 4))
    return p


def candidates():
    out = []
    for prog, fam in GM_KEYS.items():
        out.append({"id": f"fluid:gm{prog}", "engine": "fluid", "program": prog, "family": fam, "split": "train"})
    for (bank, prog), fam in GM_VARIANTS.items():
        out.append({"id": f"fluid:gm{bank}-{prog}", "engine": "fluid", "program": prog, "bank": bank, "family": fam,
                    "split": "train"})
    for prog in GM_BASS:
        out.append({"id": f"fluid:bass{prog}", "engine": "fluid", "program": prog, "family": "band", "split": "train"})
    for kit in GM_DRUM_KITS:
        out.append({"id": f"fluid:drums{kit}", "engine": "fluid", "program": kit, "bank": 128, "family": "drums",
                    "split": "train"})
    out.append({"id": "sfizz:salamander", "engine": "sfizz", "sfz": SALAMANDER, "family": "acoustic", "split": "train"})
    for v in ("mono", "st", "sv"):
        out.append({"id": f"sfizz:jrhodes3d-{v}", "engine": "sfizz", "sfz": os.path.join(JRHODES, f"jRhodes3d-{v}.sfz"),
                    "family": "epiano", "split": "test"})
    for path in sorted(glob.glob(os.path.join(SURGE_PATCHES, "*", "*.fxp"))):
        cat = os.path.basename(os.path.dirname(path))
        name = f"{cat}/{os.path.splitext(os.path.basename(path))[0]}"
        if cat in SURGE_TARGET or cat in SURGE_BAND:
            out.append({"id": f"surge:{name}", "engine": "surge", "patch": path,
                        "family": "band" if cat in SURGE_BAND else surge_family(cat, name.split("/", 1)[1]),
                        "split": "train" if cat in SURGE_BAND or h01(name) >= 0.2 else "test"})
    for prog in range(32):
        out.append({"id": f"dexed:rom{prog}", "engine": "dexed", "program": prog, "family": "synth",
                    "split": "train" if h01(f"dexed{prog}") >= 0.2 else "test"})
    for s in range(64):
        out.append({"id": f"dexed:ep{s}", "engine": "dexed", "program": 0, "params": dexed_ep_voice(1000 + s),
                    "family": "epiano", "split": "train" if s % 5 else "test"})
    for s in range(600):
        p = home_patch(5000 + s)
        fam = "epiano" if p["kind"] in ("fm_ep", "reed") else "synth"
        out.append({"id": f"home:{s}", "engine": "home", "patch": p, "family": fam,
                    "split": "train" if s % 6 else "test"})
    for s in range(240):
        p = keys_patch(9000 + s)
        out.append({"id": f"homekeys:{s}", "engine": "homekeys", "patch": p, "family": KEYS_FAMILY[p["kind"]],
                    "split": "train" if s % 6 else "test", "trusted": True})
    for s in range(40):
        out.append({"id": f"dexed:organ{s}", "engine": "dexed", "program": 0, "params": dexed_organ_voice(2000 + s),
                    "family": "organ", "split": "train" if s % 5 else "test"})
        out.append({"id": f"dexed:clav{s}", "engine": "dexed", "program": 0, "params": dexed_clav_voice(3000 + s),
                    "family": "keys", "split": "train" if s % 5 else "test"})
    for s in range(240):
        out.append({"id": f"dexed:rand{s}", "engine": "dexed", "program": 0, "params": dexed_random_voice(4000 + s),
                    "family": "synth", "split": "train" if s % 5 else "test"})
    return out


# ---------------------------------------------------------------- vetting
def _f0_est(y, sr, expect, share=False):
    """Sounding fundamental near `expect` (within +-25 semitones), or None if silent.

    The strongest spectral peaks are matched against the harmonics of every
    candidate (5-cent grid). Any subharmonic of the true pitch explains the
    peaks too, so the answer is the HIGHEST candidate that explains nearly as
    much peak energy as the best one, refined by least squares over the
    harmonics it explains. With share=True also returns how much of that peak
    energy the key's own pitch explains (near 0 for a patch that really sounds
    elsewhere, high for a patch that adds a sub-octave under the key)."""
    none = (None, None) if share else None
    seg = y[int(0.05 * sr):int(0.65 * sr)]
    if len(seg) < sr // 4 or np.sqrt(np.mean(seg ** 2)) < 1e-5:
        return none
    nfft = 1 << int(np.ceil(np.log2(len(seg) * 4)))
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft)) + 1e-12
    fr = np.fft.rfftfreq(nfft, 1 / sr)
    lo = max(1, int(20 / (fr[1] - fr[0])))
    i = np.arange(lo, len(sp) - 1)
    pk = i[(sp[i] > sp[i - 1]) & (sp[i] >= sp[i + 1]) & (sp[i] > sp.max() * 10 ** (-45 / 20))]
    if not len(pk):
        return none
    pk = pk[np.argsort(-sp[pk])[:24]]
    a, b, c = np.log(sp[pk - 1]), np.log(sp[pk]), np.log(sp[pk + 1])
    off = 0.5 * (a - c) / np.where(np.abs(a - 2 * b + c) > 1e-12, a - 2 * b + c, 1e-12)
    pf = (pk + np.clip(off, -0.5, 0.5)) * (fr[1] - fr[0])       # peak frequencies (parabolic)
    pe = sp[pk] ** 2                                             # peak energies
    cands = expect * 2 ** (np.arange(-2500, 2501, 5) / 1200)
    ratio = pf[None, :] / cands[:, None]
    k = np.round(ratio)
    ok = (k >= 1) & (k <= 12) & (np.abs(1200 * np.log2(np.maximum(ratio, 1e-9) / np.maximum(k, 1))) <= 40)
    E = ok.astype(float) @ pe
    top = np.where(E >= 0.9 * E.max())[0][-1]
    m = ok[top]
    kk = k[top][m]
    f = float(np.sum(pe[m] * kk * pf[m]) / np.sum(pe[m] * kk * kk))
    return (f, float(E[len(cands) // 2] / E.max())) if share else f


def _band_db(sp, fr, f, cents=40):
    lo, hi = f * 2 ** (-cents / 1200), f * 2 ** (cents / 1200)
    m = (fr >= lo) & (fr <= hi)
    return 20 * np.log10(sp[m].max() + 1e-9) if m.any() else -200.0


def vet(inst):
    """Render test notes; returns the instrument with a 'vet' dict (and
    'transpose') and 'ok'."""
    res = {"notes": []}
    try:
        sr = engine_sr(inst)
        cents = []
        for p in (36, 48, 60, 72, 84):
            y = render({**inst, "transpose": 0}, [(0.0, 1.0, p, 100)], [], 2.2)
            f, ks = _f0_est(y, sr, 440.0 * 2 ** ((p - 69) / 12), share=True)
            c = None if f is None else 1200 * math.log2(f / (440.0 * 2 ** ((p - 69) / 12)))
            cents.append(c)
            res["notes"].append({"pitch": p, "cents": None if c is None else round(c, 1),
                                 "key_share": None if ks is None else round(ks, 3),
                                 "rms_db": round(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12), 1)})
        good = [c for c in cents if c is not None]
        if inst["family"] == "drums":
            res["ok"] = max(n["rms_db"] for n in res["notes"]) > -60
            return {**inst, "vet": res, "ok": res["ok"], "transpose": 0}
        # a consistent whole-semitone offset is a transpose (octave patches etc.)
        shifts = [round(c / 100) for c in good]
        tr = max(set(shifts), key=shifts.count) if shifts else 0
        within = [c for c in good if abs(c - 100 * tr) <= 50]
        res["pitch_ok"] = len(within) >= 4 and abs(tr) <= 24
        if inst.get("trusted"):                    # our own keys: the key's pitch by construction
            tr, res["pitch_ok"] = 0, len(good) >= 4
        elif tr:
            # a transposed patch must really sound elsewhere: if the key's own pitch still
            # carries much of the sound (sub-octave layered under it), the label is ambiguous
            ks = [n["key_share"] for n in res["notes"] if n["key_share"] is not None]
            res["key_share"] = round(float(np.median(ks)), 3) if ks else None
            res["pitch_ok"] = res["pitch_ok"] and ks and np.median(ks) < 0.4
        # chord: all four notes present
        y = render({**inst, "transpose": tr}, [(0.0, 1.2, p, 100) for p in (60, 64, 67, 72)], [], 2.0)
        seg = y[int(0.1 * sr):int(0.9 * sr)]
        nfft = 1 << int(np.ceil(np.log2(len(seg) * 2)))
        sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft))
        fr = np.fft.rfftfreq(nfft, 1 / sr)
        floor = 20 * np.log10(np.median(sp) + 1e-9)
        lv = [_band_db(sp, fr, 440.0 * 2 ** ((p - 69) / 12)) - floor for p in (60, 64, 67)]
        res["chord_db"] = [round(x, 1) for x in lv]
        res["poly_ok"] = min(lv) > 12
        # one key: no strong non-harmonic intervals (chord patches), no re-triggers
        y = render({**inst, "transpose": tr}, [(0.0, 1.6, 60, 100)], [], 2.4)
        seg = y[int(0.1 * sr):int(0.9 * sr)]
        sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft))
        f0 = 440.0 * 2 ** (-9 / 12)
        ref = max(_band_db(sp, fr, f0), _band_db(sp, fr, 2 * f0))
        extra = max(_band_db(sp, fr, f0 * r) for r in (1.5, 1.2, 1.25, 0.75, 1.335))
        res["interval_db"] = round(extra - ref, 1)
        hop = sr // 100
        env = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2)) for i in range(0, int(1.6 * sr), hop)]) + 1e-9
        envdb = 20 * np.log10(env)
        rise = np.diff(envdb)
        res["retriggers"] = int(np.sum(rise[15:] > 6.0))
        res["attack_ms"] = int(10 * np.argmax(envdb >= envdb.max() - 6))
        res["single_ok"] = (inst.get("trusted") or res["interval_db"] < -10) and res["retriggers"] <= 2
        # velocity response and loudness
        lo = render({**inst, "transpose": tr}, [(0.0, 0.8, 60, 30)], [], 1.2)
        hi = render({**inst, "transpose": tr}, [(0.0, 0.8, 60, 110)], [], 1.2)
        res["vel_db"] = round(20 * np.log10((np.sqrt(np.mean(hi ** 2)) + 1e-12) / (np.sqrt(np.mean(lo ** 2)) + 1e-12)), 1)
        res["audible"] = max(n["rms_db"] for n in res["notes"]) > -60
        ok = bool(res["pitch_ok"] and res["audible"] and (inst["family"] == "band" or (res["poly_ok"] and res["single_ok"])))
        return {**inst, "vet": res, "ok": ok, "transpose": int(tr), "vel_sensitive": res["vel_db"] > 3.0}
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["trace"] = traceback.format_exc()[-600:]
        return {**inst, "vet": res, "ok": False}


def _pool(workers):
    from winpool import hidden_pool
    return hidden_pool(workers, maxtasksperchild=200)


def cmd_vet(a):
    cands = candidates()
    if a.only:
        keep = set(a.only.split(","))
        cands = [c for c in cands if c["engine"] in keep]
    old = {}
    if os.path.exists(REGISTRY):
        with open(REGISTRY, encoding="utf-8") as f:
            old = {r["id"]: r for r in json.load(f)}
    if a.redo_transposed:
        cands = [c for c in cands if old.get(c["id"], {}).get("transpose")]
    if a.new:          # vet only instruments the registry lacks; a changed family is updated without a re-vet
        for c in cands:
            if c["id"] in old and old[c["id"]]["family"] != c["family"]:
                log(f"  family {old[c['id']]['family']} -> {c['family']}: {c['id']}")
                old[c["id"]]["family"] = c["family"]
        cands = [c for c in cands if c["id"] not in old]
    log(f"vetting {len(cands)} instruments with {a.workers} workers")
    # one engine type per task chunk keeps plugin reloads down
    cands.sort(key=lambda c: (c["engine"], c["id"]))
    done = []
    with _pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(vet, cands, chunksize=4)):
            done.append(r)
            if (i + 1) % 50 == 0:
                log(f"  {i + 1}/{len(cands)}")
    for r in done:
        old[r["id"]] = r
    reg = sorted(old.values(), key=lambda r: r["id"])
    tmp = REGISTRY + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, REGISTRY)
    by = {}
    for r in done:
        k = (r["engine"], r["family"])
        by.setdefault(k, [0, 0])
        by[k][0 if r["ok"] else 1] += 1
    for k, (ok, bad) in sorted(by.items()):
        log(f"  {k[0]:6s} {k[1]:9s} ok {ok:4d}  rejected {bad:4d}")


# ---------------------------------------------------------------- clips
FAMILY_SHARE = {"acoustic": 0.30, "epiano": 0.27, "synth": 0.30, "organ": 0.05, "keys": 0.08}
MAESTRO_SHARE = {"acoustic": 0.75, "epiano": 0.6, "keys": 0.5, "organ": 0.3, "synth": 0.3}


def load_registry(split):
    with open(REGISTRY, encoding="utf-8") as f:
        return [r for r in json.load(f) if r.get("ok") and r["split"] == split]


def _midi_pool(split):
    msplit = {"train": "train", "validation": "validation", "test": "test"}[split]
    return {"maestro": maestro_files(msplit), "pop909": pop909_files(msplit)}


_MIDI_CACHE = {}


def _midi(path):
    if path not in _MIDI_CACHE:
        if len(_MIDI_CACHE) > 64:
            _MIDI_CACHE.clear()
        _MIDI_CACHE[path] = read_midi(path)
    return _MIDI_CACHE[path]


def clip_job(job):
    """Render one clip; returns its index record (or an error record)."""
    import soundfile as sf
    from scipy.signal import resample_poly
    r = random.Random(job["seed"])
    inst = job["inst"]
    try:
        notes, ped = _midi(job["midi"])
        end = max(b for _, b, _, _ in notes)
        for _ in range(20):
            t0 = r.uniform(0, max(0.0, end - CLIP))
            ns, ps = window(notes, ped, t0, CLIP)
            if sum(1 for n in ns if n[0] >= 0) >= 12:
                break
        if inst["family"] in ("synth", "organ") and r.random() < 0.6:
            ps = []                                     # synths are often played without the pedal
        # render from PREROLL before the window so held notes and rings are natural
        pre_ns, pre_ps = window(notes, ped if ps else [], t0 - PREROLL, CLIP + PREROLL)
        y = render(inst, pre_ns, pre_ps, CLIP + PREROLL)
        sr = engine_sr(inst)
        y = y[int(PREROLL * sr):]
        if sr != SR_OUT:
            y = resample_poly(y, SR_OUT // 100, sr // 100).astype(np.float32)   # 44100 -> 16000 = 160/441
        peak = float(np.abs(y).max())
        if peak < 1e-4:
            return {"error": "silent", "inst": inst["id"], "midi": job["midi"]}
        y = y / peak * 10 ** (r.uniform(-12, -1) / 20)
        rel = f"{job['split']}/{job.get('tag', '')}{job['n']:06d}.flac"
        sf.write(os.path.join(DATA, "clips", rel), y, SR_OUT, subtype="PCM_16")
        return {"file": rel, "inst": inst["id"], "family": inst["family"], "engine": inst["engine"],
                "vel_sensitive": inst.get("vel_sensitive", True), "midi": os.path.relpath(job["midi"], DATA),
                "t0": round(t0, 3), "notes": [[round(a, 4), round(b, 4), p, v] for a, b, p, v in ns],
                "pedal": [[round(a, 4), round(b, 4)] for a, b in ps], "attack_ms": inst.get("vet", {}).get("attack_ms")}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}", "inst": inst["id"], "midi": job["midi"],
                "trace": traceback.format_exc()[-500:]}


ENGINE_WEIGHT = {"home": 0.5}      # our own synth is the crudest: half weight (homekeys: full)


def plan_jobs(split, hours, seed=0, family_hours=None, only=None):
    """Clips for a split. Families by FAMILY_SHARE; inside a family each engine
    gets a share ~ sqrt(its instrument count) (so 260 Surge patches don't drown
    the Dexed or sampled ones), then instruments are cycled. Validation uses
    the training instruments on validation MIDI; test uses the test-only
    instruments on test MIDI."""
    r = random.Random(seed + {"train": 0, "validation": 1, "test": 2}[split])
    reg = [i for i in load_registry("test" if split == "test" else "train") if i["family"] in FAMILY_SHARE]
    if only is not None:
        reg = [i for i in reg if only(i)]
    pools = _midi_pool(split)
    if family_hours:                          # explicit hours per family instead of FAMILY_SHARE
        hours = sum(family_hours.values())
    n_total = int(hours * 3600 / CLIP)
    by_fam = {}
    for i in reg:
        by_fam.setdefault(i["family"], {}).setdefault(i["engine"], []).append(i)
    share = {f: s for f, s in (family_hours or FAMILY_SHARE).items() if by_fam.get(f)}
    tot = sum(share.values())
    jobs = []
    for fam, s in share.items():
        engines = by_fam[fam]
        w = {e: math.sqrt(len(v)) * ENGINE_WEIGHT.get(e, 1.0) for e, v in engines.items()}
        wt = sum(w.values())
        for eng, insts in engines.items():
            insts = sorted(insts, key=lambda i: i["id"])
            r.shuffle(insts)
            k = int(round(n_total * s / tot * w[eng] / wt))
            for j in range(k):
                inst = insts[j % len(insts)] if j < len(insts) else r.choice(insts)
                src = "maestro" if r.random() < MAESTRO_SHARE[fam] or not pools["pop909"] else "pop909"
                jobs.append({"inst": inst, "midi": r.choice(pools[src]), "seed": r.randrange(1 << 30), "split": split})
    r.shuffle(jobs)
    jobs.sort(key=lambda j: (j["inst"]["engine"], j["inst"]["id"]))
    for n, j in enumerate(jobs):
        j["n"] = n
    return jobs


def batches(jobs, size=12):
    """Consecutive jobs of one instrument, so a worker switches patches once per batch."""
    out, cur = [], []
    for j in jobs:
        if cur and (len(cur) >= size or cur[0]["inst"]["id"] != j["inst"]["id"]):
            out.append(cur)
            cur = []
        cur.append(j)
    return out + ([cur] if cur else [])


def clip_batch(jobs):
    return [clip_job(j) for j in jobs]


def cmd_render(a):
    out_dir = os.path.join(DATA, "clips", a.split)
    os.makedirs(out_dir, exist_ok=True)
    index = os.path.join(out_dir, "index.jsonl")
    done, used = set(), {}
    if os.path.exists(index):
        with open(index, encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                if "file" in r:
                    done.add(r["file"])
                    if not os.path.basename(r["file"])[0].isalpha():      # untagged clips: the first render
                        used[r["inst"]] = r["family"]
    only = None
    if a.new_only:     # instruments the first render didn't have (or had under another family)
        only = lambda i: used.get(i["id"]) != i["family"]
    fh = {k: float(v) for k, v in (x.split("=") for x in a.family_hours.split(",") if x)} if a.family_hours else None
    jobs = plan_jobs(a.split, a.hours, a.seed + sum(map(ord, a.tag)), fh, only)
    for j in jobs:
        j["tag"] = a.tag
    jobs = [j for j in jobs if f"{a.split}/{a.tag}{j['n']:06d}.flac" not in done]
    tasks = batches(jobs)
    random.Random(a.seed).shuffle(tasks)        # mix engines across workers (Surge workers are slow to start)
    log(f"{a.split}: {len(jobs)} clips to render ({len(done)} already) in {len(tasks)} batches, {a.workers} workers")
    t0, nerr, n = time.time(), 0, 0
    with _pool(a.workers) as pool, open(index, "a", encoding="utf-8") as f:
        for recs in pool.imap_unordered(clip_batch, tasks):
            for rec in recs:
                n += 1
                if "error" in rec:
                    nerr += 1
                    with open(os.path.join(out_dir, "errors.jsonl"), "a", encoding="utf-8") as g:
                        g.write(json.dumps(rec) + "\n")
                else:
                    f.write(json.dumps(rec) + "\n")
            f.flush()
            if n % 240 < len(recs):
                el = time.time() - t0
                log(f"  {n}/{len(jobs)}  {el / n:.2f} s/clip  errors {nerr}  eta {el / n * (len(jobs) - n) / 60:.0f} min")
    log(f"done: {n - nerr} clips, {nerr} errors")


# ---------------------------------------------------------------- band stems (never labelled)
BASS_PROGS = [32, 33, 34, 35, 36, 37]       # acoustic and electric basses; synth basses are too keyboard-like
SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}
PROGRESSIONS = [[0, 4, 5, 3], [0, 5, 3, 4], [5, 3, 0, 4], [0, 3, 4, 4], [1, 4, 0, 0], [0, 6, 5, 4], [0, 0, 3, 4]]


def band_parts(seed, dur=30.0):
    """A drum groove and a bass line (GM note lists) for one stem."""
    r = random.Random(seed)
    beat = 60.0 / r.uniform(70, 160)
    swing = r.choice([0.0, 0.0, 0.33])
    hat16 = r.random() < 0.35
    root = r.randint(28, 40)
    scale = SCALES[r.choice(list(SCALES))]
    prog = r.choice(PROGRESSIONS)
    style = r.choice(["quarters", "eighths", "root5", "sync"])
    drums, bass = [], []
    bar, t = 0, 0.0
    while t < dur:
        cr = root + scale[prog[bar % len(prog)] % 7]
        fill = bar % 8 == 7 and r.random() < 0.7
        for s in range(16):
            ts = t + s * beat / 4 + (swing * beat / 4 if s % 2 else 0.0)
            if ts >= dur:
                break
            vel = lambda lo, hi: r.randint(lo, hi)
            if fill and s >= 12:
                drums.append((ts, ts + 0.1, [50, 48, 47, 45][s - 12], vel(80, 115)))
            else:
                if s in (0, 8) or (s in (6, 10, 14) and r.random() < 0.25):
                    drums.append((ts, ts + 0.1, 36, vel(90, 120)))
                if s in (4, 12) or (s in (7, 15) and r.random() < 0.08):
                    drums.append((ts, ts + 0.1, 38 if r.random() < 0.85 else 40, vel(85, 120)))
                if hat16 or s % 2 == 0:
                    drums.append((ts, ts + 0.05, 42 if r.random() > 0.08 else 46, vel(45, 90)))
            if s == 0 and bar % 4 == 0 and r.random() < 0.5:
                drums.append((ts, ts + 0.6, 49, vel(80, 110)))
            # bass
            hit = {"quarters": s % 4 == 0, "eighths": s % 2 == 0, "root5": s in (0, 6, 8, 14),
                   "sync": s in (0, 3, 6, 10, 12)}[style]
            if hit:
                p = cr + (7 if (style in ("root5", "sync") and s in (8, 10)) else 0) + (12 if r.random() < 0.1 else 0)
                ln = beat * (0.9 if style == "quarters" else 0.45) * r.uniform(0.6, 1.0)
                bass.append((ts, ts + ln, int(p), vel(70, 110)))
        t += 4 * beat
        bar += 1
    return sorted(drums), sorted(bass), r.choice(GM_DRUM_KITS), r.choice(BASS_PROGS), r.uniform(-6, 6)


def band_job(n, drums_only=False):
    """One 30 s stem: drums + bass, or drums alone (DATA/band_drums). Unpitched drums are safe to leave
    unlabelled; an unlabelled bass line teaches the listener to drop low piano notes (pilot run)."""
    import soundfile as sf
    from scipy.signal import resample_poly
    out = os.path.join(DATA, "band_drums" if drums_only else "band", f"{n:05d}.flac")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        return out
    drums, bass, kit, prog, bal = band_parts(77_000 + n)
    d = render_fluid({"engine": "fluid", "bank": 128, "program": kit}, drums, [], 30.0)
    b = None if drums_only else render_fluid({"engine": "fluid", "program": prog}, bass, [], 30.0)
    rms = lambda x: np.sqrt(np.mean(x ** 2)) + 1e-9
    y = d / rms(d) + (0.0 if drums_only else b / rms(b) * 10 ** (bal / 20))
    y = resample_poly(y, SR_OUT // 100, SR // 100)
    sf.write(out, (y / (np.abs(y).max() + 1e-9) * 0.5).astype(np.float32), SR_OUT, subtype="PCM_16")
    return out


def cmd_band(a):
    import functools
    os.makedirs(os.path.join(DATA, "band_drums" if a.drums_only else "band"), exist_ok=True)
    t0 = time.time()
    with _pool(a.workers) as pool:
        job = functools.partial(band_job, drums_only=a.drums_only)
        for i, _ in enumerate(pool.imap_unordered(job, range(a.count), chunksize=8)):
            if (i + 1) % 250 == 0:
                log(f"  {i + 1}/{a.count}  {time.time() - t0:.0f} s")
    log(f"band: {a.count} stems")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vet")
    v.add_argument("--only", default="")
    v.add_argument("--redo-transposed", action="store_true")
    v.add_argument("--new", action="store_true", help="only instruments not in the registry yet")
    v.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("render")
    r.add_argument("--split", default="train", choices=["train", "validation", "test"])
    r.add_argument("--hours", type=float, default=240)
    r.add_argument("--workers", type=int, default=10)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--tag", default="", help="file-name prefix of an added render (e.g. k -> train/k000123.flac)")
    r.add_argument("--new-only", action="store_true", help="only instruments the first render lacked")
    r.add_argument("--family-hours", default="", help="e.g. organ=16,keys=16 instead of the usual family shares")
    b = sub.add_parser("band")
    b.add_argument("--count", type=int, default=1500)
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--drums-only", action="store_true", help="drum stems without the bass line -> DATA/band_drums")
    a = ap.parse_args()
    {"vet": cmd_vet, "render": cmd_render, "band": cmd_band}[a.cmd](a)


if __name__ == "__main__":
    main()
