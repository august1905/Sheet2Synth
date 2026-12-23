"""Training data for the listener: 10 s segments, Kong-style targets and audio
augmentation.

    python listener_data.py pack --split train        # clips/<split>/index.jsonl -> memory-mapped labels
    python listener_data.py maestro-labels             # MAESTRO MIDI -> labels/maestro/*.npz
    python listener_data.py maestro-audio --workers 3  # MAESTRO zip -> maestro_audio/*.flac (16 kHz mono)
    python listener_data.py check --n 64               # label timing check: ByteDance vs labels on clean segments

Targets (100 frames/s, 88 keys, 1001 frames for 10 s; Kong et al. 2020):
  frame        1 while a key sounds (offsets moved to the sustain-pedal release)
  reg_onset    triangle 1 - |t - onset| / 50 ms around each onset (same for reg_offset)
  onset        1 at the onset frame (masks the velocity loss)
  velocity     MIDI velocity / 128 at the onset frame
Times are exact (seconds), so notes that start just before a segment still get
the right regression values on its first frames.

Sources: rendered clips (listener_render.py) and real MAESTRO recordings.
Augmentation: detune (+-50 cents, labels re-timed), band (bass + drums) mixed
under, EQ, chorus, compression, room reverb, noise and hum, lossy codec
(Opus/AAC round trip at 48 kHz), level.
"""
import argparse
import csv
import io
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = r"C:\Users\augus\s2s_data\listener"
SR = 16000
FPS = 100
SEG = 10.0
SEG_N = int(SEG * SR)
FRAMES = int(SEG * FPS) + 1
K = 88
BEGIN = 21
J = 0.05                      # regression half-width (5 frames)
MAESTRO = os.path.join(DATA, r"maestro\maestro-v3.0.0")
MAESTRO_AUDIO = os.path.join(DATA, "maestro_audio")
MAESTRO_LABELS = os.path.join(DATA, r"labels\maestro")
BAND = os.path.join(DATA, "band")                # drums + bass (unlabelled)
BAND_DRUMS = os.path.join(DATA, "band_drums")    # drums only


# ---------------------------------------------------------------- labels
def extend_pedal(notes, ped):
    """Offsets that fall while the sustain pedal is down move to the pedal's
    release, but never past the next onset of the same key."""
    notes = np.array(notes, np.float64).reshape(-1, 4)
    if not len(notes):
        return notes
    if len(ped):
        ped = np.array(ped, np.float64).reshape(-1, 2)
        ped = ped[np.argsort(ped[:, 0])]
        i = np.searchsorted(ped[:, 0], notes[:, 1], side="right") - 1
        inside = (i >= 0) & (notes[:, 1] < ped[np.maximum(i, 0), 1])
        notes[inside, 1] = ped[i[inside], 1]
    order = np.lexsort((notes[:, 0], notes[:, 2]))
    nn = notes[order]
    nxt = np.where(nn[1:, 2] == nn[:-1, 2], nn[1:, 0], np.inf)
    nn[:-1, 1] = np.maximum(nn[:-1, 0], np.minimum(nn[:-1, 1], nxt))
    notes[order] = nn
    return notes


def _tri(roll, t, k, F):
    f0 = max(0, int(np.ceil((t - J) * FPS - 1e-9)))
    f1 = min(F - 1, int(np.floor((t + J) * FPS + 1e-9)))
    if f1 >= f0:
        val = 1.0 - np.abs(np.arange(f0, f1 + 1) / FPS - t) / J
        roll[f0:f1 + 1, k] = np.maximum(roll[f0:f1 + 1, k], val)


def targets(notes, n_frames=FRAMES):
    """notes: (N, 4) [onset, offset, pitch, velocity], seconds from the segment
    start, pedal already applied -> dict of (n_frames, 88) float32 arrays."""
    F = n_frames
    tmax = (F - 1) / FPS
    out = {k: np.zeros((F, K), np.float32) for k in ("frame", "reg_onset", "reg_offset", "onset", "velocity")}
    for on, off, p, v in notes:
        k = int(p) - BEGIN
        if not 0 <= k < K or off < -J or on > tmax + J:
            continue
        _tri(out["reg_onset"], on, k, F)
        _tri(out["reg_offset"], off, k, F)
        b, e = int(round(on * FPS)), int(round(off * FPS))
        if 0 <= b < F:
            out["onset"][b, k] = 1.0
            out["velocity"][b, k] = v / 128.0
        fb, fe = max(b, 0), min(max(e, b), F - 1)
        if fe >= fb:
            out["frame"][fb:fe + 1, k] = 1.0
    return out


def window_notes(notes, ped, t0, dur, rate=1.0):
    """Notes (pedal-extended) touching [t0, t0 + dur*rate), re-timed to the
    output segment: t' = (t - t0) / rate."""
    ext = extend_pedal(notes, ped)
    if not len(ext):
        return ext
    sel = (ext[:, 1] > t0 - J) & (ext[:, 0] < t0 + dur * rate + J)
    w = ext[sel].copy()
    w[:, :2] = (w[:, :2] - t0) / rate
    return w


# ---------------------------------------------------------------- sources
def _read(path, start, n):
    import soundfile as sf
    with sf.SoundFile(path) as f:
        start = max(0, min(start, f.frames - 1))
        f.seek(start)
        y = f.read(n, dtype="float32", always_2d=True).mean(1)
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y


def _stretch(y, n_out):
    """Resample y to n_out samples (linear; detune is at most +-3 %)."""
    if len(y) == n_out:
        return y
    x = np.linspace(0, len(y) - 1, n_out)
    return np.interp(x, np.arange(len(y)), y).astype(np.float32)


class ClipSource:
    """Rendered 30 s clips of one split, labels packed by `pack`."""

    def __init__(self, split, families=None, family_weights=None):
        """family_weights: {family: weight}; families are equally likely by default (weight 1)."""
        d = os.path.join(DATA, "clips", split)
        self.dir = os.path.dirname(d)
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        self.notes = np.load(os.path.join(d, "notes.npy"), mmap_mode="r")
        self.ptr = np.load(os.path.join(d, "ptr.npy"))
        self.ped = np.load(os.path.join(d, "ped.npy"), mmap_mode="r")
        self.pptr = np.load(os.path.join(d, "pptr.npy"))
        idx = np.arange(len(self.meta["file"]))
        if families:
            idx = np.array([i for i in idx if self.meta["family"][i] in families])
        self.idx = idx
        fam = [self.meta["family"][i] for i in idx]
        counts = {f: fam.count(f) for f in set(fam)}
        fw = family_weights or {}
        self.w = np.array([fw.get(f, 1.0) / counts[f] for f in fam])       # families equally likely (x weight)
        self.w /= self.w.sum()

    def labels(self, i):
        return (np.asarray(self.notes[self.ptr[i]:self.ptr[i + 1]], np.float64),
                np.asarray(self.ped[self.pptr[i]:self.pptr[i + 1]], np.float64))

    def sample(self, rng, rate=1.0, i=None, t0=None):
        i = int(self.idx[rng.choice(len(self.idx), p=self.w)]) if i is None else i
        span = SEG * rate
        if t0 is None:
            t0 = rng.uniform(0, max(0.0, 30.0 - span - 0.05))
        n_in = int(round(span * SR))
        y = _stretch(_read(os.path.join(self.dir, self.meta["file"][i]), int(round(t0 * SR)), n_in), SEG_N)
        notes, ped = self.labels(i)
        info = {"src": "clip", "i": i, "family": self.meta["family"][i], "inst": self.meta["inst"][i],
                "vel_ok": bool(self.meta["vel_sensitive"][i]), "t0": t0}
        return y, window_notes(notes, ped, t0, SEG, rate), info


def maestro_rows(split):
    with open(os.path.join(MAESTRO, "maestro-v3.0.0.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def maestro_paths(row):
    base = os.path.splitext(row["midi_filename"])[0]
    return os.path.join(MAESTRO_AUDIO, base + ".flac"), os.path.join(MAESTRO_LABELS, base + ".npz")


class MaestroSource:
    """Real Disklavier recordings (MAESTRO v3, CC BY-NC-SA 4.0) with their MIDI."""

    def __init__(self, split):
        rows = [r for r in maestro_rows(split) if os.path.exists(maestro_paths(r)[0])]
        self.rows = rows
        self.dur = np.array([float(r["duration"]) for r in rows])
        self.w = self.dur / self.dur.sum() if len(rows) else None
        self._cache = {}

    def __len__(self):
        return len(self.rows)

    def labels(self, i):
        if i not in self._cache:
            if len(self._cache) > 32:
                self._cache.clear()
            z = np.load(maestro_paths(self.rows[i])[1])
            self._cache[i] = (z["notes"].astype(np.float64), z["pedal"].astype(np.float64))
        return self._cache[i]

    def sample(self, rng, rate=1.0, i=None, t0=None):
        i = int(rng.choice(len(self.rows), p=self.w)) if i is None else i
        span = SEG * rate
        if t0 is None:
            t0 = rng.uniform(0, max(0.0, self.dur[i] - span))
        y = _stretch(_read(maestro_paths(self.rows[i])[0], int(round(t0 * SR)), int(round(span * SR))), SEG_N)
        notes, ped = self.labels(i)
        info = {"src": "maestro", "i": i, "family": "acoustic", "inst": "maestro", "vel_ok": True, "t0": t0}
        return y, window_notes(notes, ped, t0, SEG, rate), info


class BandSource:
    """Unlabelled band stems to mix under the keys (BAND: drums + bass; BAND_DRUMS: drums only)."""

    def __init__(self, path=BAND):
        import glob
        self.files = sorted(glob.glob(os.path.join(path, "*.flac")))

    def sample(self, rng):
        f = self.files[rng.integers(len(self.files))]
        return _read(f, int(rng.uniform(0, 19) * SR), SEG_N)


# ---------------------------------------------------------------- augmentation
def _rms(y):
    return float(np.sqrt(np.mean(y ** 2)) + 1e-9)


def _biquad(kind, f, q, gain_db, sr=SR):
    """RBJ cookbook biquad (b, a)."""
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * f / sr
    alpha = np.sin(w) / (2 * q)
    c = np.cos(w)
    if kind == "peak":
        b = [1 + alpha * A, -2 * c, 1 - alpha * A]
        a = [1 + alpha / A, -2 * c, 1 - alpha / A]
    elif kind == "low":          # low-pass
        b = [(1 - c) / 2, 1 - c, (1 - c) / 2]
        a = [1 + alpha, -2 * c, 1 - alpha]
    elif kind == "high":
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
        a = [1 + alpha, -2 * c, 1 - alpha]
    elif kind == "lowshelf":
        sA = 2 * np.sqrt(A) * alpha
        b = [A * ((A + 1) - (A - 1) * c + sA), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - sA)]
        a = [(A + 1) + (A - 1) * c + sA, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - sA]
    else:                        # highshelf
        sA = 2 * np.sqrt(A) * alpha
        b = [A * ((A + 1) + (A - 1) * c + sA), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sA)]
        a = [(A + 1) - (A - 1) * c + sA, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sA]
    return np.array(b) / a[0], np.array(a) / a[0]


def eq(y, rng):
    from scipy.signal import lfilter
    for _ in range(rng.integers(1, 4)):
        b, a = _biquad("peak", float(np.exp(rng.uniform(np.log(80), np.log(7000)))), rng.uniform(0.5, 2.0),
                       rng.uniform(-9, 9))
        y = lfilter(b, a, y)
    if rng.random() < 0.4:
        b, a = _biquad(rng.choice(["lowshelf", "highshelf"]), rng.uniform(150, 4000), 0.7, rng.uniform(-8, 6))
        y = lfilter(b, a, y)
    if rng.random() < 0.3:
        b, a = _biquad("low", rng.uniform(2500, 7500), 0.707, 0)
        y = lfilter(b, a, y)
    if rng.random() < 0.3:
        b, a = _biquad("high", rng.uniform(40, 200), 0.707, 0)
        y = lfilter(b, a, y)
    return y.astype(np.float32)


def chorus(y, rng):
    t = np.arange(len(y)) / SR
    d = rng.uniform(0.008, 0.02) + rng.uniform(0.001, 0.004) * np.sin(2 * np.pi * rng.uniform(0.2, 1.5) * t
                                                                       + rng.uniform(0, 6.28))
    x = np.interp(np.arange(len(y)) - d * SR, np.arange(len(y)), y, left=0.0)
    m = rng.uniform(0.3, 0.8)
    return ((y + m * x) / (1 + m)).astype(np.float32)


def compress(y, rng):
    from scipy.signal import lfilter
    thr = rng.uniform(-32, -12)
    ratio = rng.uniform(2, 8)
    a = np.exp(-1.0 / (rng.uniform(0.02, 0.25) * SR))
    env = lfilter([1 - a], [1, -a], y.astype(np.float64) ** 2)
    lvl = 10 * np.log10(env + 1e-10) - 20 * np.log10(np.abs(y).max() + 1e-9)
    gain = np.minimum(0.0, (thr - lvl) * (1 - 1 / ratio))
    out = y * 10 ** (gain / 20)
    return (out * _rms(y) / _rms(out)).astype(np.float32)


def reverb(y, rng):
    from scipy.signal import fftconvolve, lfilter
    rt60 = rng.uniform(0.15, 2.0)
    n = int(min(rt60 * 1.2, 2.5) * SR)
    t = np.arange(n) / SR
    lo = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    hi = rng.standard_normal(n) * np.exp(-6.9 * t / (rt60 * rng.uniform(0.3, 0.7)))
    b, a = _biquad("low", rng.uniform(1500, 4000), 0.707, 0)
    lo = lfilter(b, a, lo)
    h = lo + (hi - lfilter(b, a, hi)) * 0.5
    pre = int(rng.uniform(0.005, 0.03) * SR)
    h = np.concatenate([np.zeros(pre), h])
    for _ in range(rng.integers(2, 7)):                       # early reflections
        h[int(rng.uniform(0.004, 0.06) * SR)] += rng.uniform(-0.6, 0.6)
    h /= np.sqrt(np.sum(h ** 2)) + 1e-9
    wet = fftconvolve(y, h)[:len(y)]
    mix = rng.uniform(0.1, 0.6)
    out = (1 - mix) * y + mix * wet * _rms(y) / _rms(wet)
    return out.astype(np.float32)


def noise(y, rng):
    n = rng.standard_normal(len(y))
    if rng.random() < 0.5:                                    # pink
        spec = np.fft.rfft(n)
        spec /= np.sqrt(np.maximum(np.fft.rfftfreq(len(n), 1 / SR), 20.0))
        n = np.fft.irfft(spec, len(n))
    snr = rng.uniform(20, 50)
    out = y + n * _rms(y) / _rms(n) * 10 ** (-snr / 20)
    if rng.random() < 0.1:                                    # mains hum
        f = rng.choice([50.0, 60.0])
        t = np.arange(len(y)) / SR
        hum = sum(np.sin(2 * np.pi * f * h * t) / h for h in (1, 2, 3, 4))
        out = out + hum * _rms(y) * 10 ** (-rng.uniform(30, 50) / 20)
    return out.astype(np.float32)


def codec(y, rng):
    """Round trip through Opus or AAC at 48 kHz (what YouTube audio went through)."""
    import av
    from scipy.signal import resample_poly
    x = resample_poly(y, 3, 1).astype(np.float32)
    peak = np.abs(x).max() + 1e-9
    x = x / peak * 0.9
    fmt, codec_name = (("ogg", "libopus") if rng.random() < 0.5 else ("adts", "aac"))
    rate = int(rng.choice([48, 64, 96, 128, 160])) * 1000
    buf = io.BytesIO()
    with av.open(buf, "w", format=fmt) as out:
        st = out.add_stream(codec_name, rate=48000)
        st.bit_rate = rate
        st.layout = "mono"
        fr = av.AudioFrame.from_ndarray(x[None, :], format="flt", layout="mono")
        fr.sample_rate = 48000
        for p in st.encode(fr):
            out.mux(p)
        for p in st.encode(None):
            out.mux(p)
    buf.seek(0)
    chunks = []
    with av.open(buf, "r") as inp:
        for fr in inp.decode(audio=0):
            chunks.append(fr.to_ndarray().reshape(-1, fr.samples).mean(0))
    z = np.concatenate(chunks).astype(np.float32) if chunks else x
    # codecs add a start delay (AAC priming): find it by cross-correlation and remove it
    m = min(len(z), len(x), 48000 * 2)
    cc = np.fft.irfft(np.fft.rfft(z[:m], 2 * m) * np.conj(np.fft.rfft(x[:m], 2 * m)))
    lag = int(np.argmax(cc[:4800]))                           # delay <= 100 ms
    z = z[lag:lag + len(x)]
    z = np.pad(z, (0, len(x) - len(z)))
    return (resample_poly(z, 1, 3)[:len(y)] * peak / 0.9).astype(np.float32)


AUG_P = {"band": 0.15, "eq": 0.6, "chorus": 0.25, "compress": 0.3, "reverb": 0.4, "noise": 0.5, "codec": 0.3}


def augment(y, rng, band=None, p=AUG_P, family="acoustic"):
    """Returns (augmented audio, list of applied steps)."""
    done = []
    y = y.astype(np.float32)
    if band is not None and band.files and rng.random() < p["band"]:
        b = band.sample(rng)
        y = y + b * _rms(y) / _rms(b) * 10 ** (rng.uniform(-18, -6) / 20)
        done.append("band")
    if rng.random() < p["eq"]:
        y = eq(y, rng); done.append("eq")
    if family != "acoustic" and rng.random() < p["chorus"]:
        y = chorus(y, rng); done.append("chorus")
    if rng.random() < p["compress"]:
        y = compress(y, rng); done.append("compress")
    if rng.random() < p["reverb"]:
        y = reverb(y, rng); done.append("reverb")
    if rng.random() < p["noise"]:
        y = noise(y, rng); done.append("noise")
    if rng.random() < p["codec"]:
        try:
            y = codec(y, rng); done.append("codec")
        except Exception:  # noqa: BLE001 - a missing encoder must not stop training
            pass
    peak = np.abs(y).max() + 1e-9
    y = y / peak * 10 ** (rng.uniform(-12, -1) / 20)
    if rng.random() < 0.5:
        y = -y
    return np.clip(y, -1, 1).astype(np.float32), done


# ---------------------------------------------------------------- dataset
class Mix:
    """Infinite stream of (audio, targets, info) from weighted sources."""

    def __init__(self, sources, weights, band=BAND, augment_p=AUG_P, detune_p=0.5, detune_cents=50.0, seed=0):
        """band: a stem folder (BAND, BAND_DRUMS) or None for no band stems."""
        self.sources, self.weights = sources, np.array(weights, float) / sum(weights)
        self.band = BandSource(BAND if band is True else band) if band else None
        self.augment_p, self.detune_p, self.detune_cents, self.seed = augment_p, detune_p, detune_cents, seed

    def item(self, rng):
        src = self.sources[rng.choice(len(self.sources), p=self.weights)]
        c = self.detune_cents
        rate = 2 ** (rng.uniform(-c, c) / 1200) if rng.random() < self.detune_p else 1.0
        y, notes, info = src.sample(rng, rate)
        if self.augment_p:
            y, info["aug"] = augment(y, rng, self.band, self.augment_p, info["family"])
        info["rate"] = rate
        return y, targets(notes), info


def stream_item(mix, rng):
    """One training example as a dict of arrays (for a torch IterableDataset)."""
    y, tg, info = mix.item(rng)
    vel_mask = tg["onset"] if info["vel_ok"] else np.zeros_like(tg["onset"])
    return {"audio": y, "frame": tg["frame"], "reg_onset": tg["reg_onset"], "reg_offset": tg["reg_offset"],
            "velocity": tg["velocity"], "vel_mask": vel_mask, "family": info["family"],
            "real": info["src"] == "maestro"}


# ---------------------------------------------------------------- commands
def cmd_pack(a):
    d = os.path.join(DATA, "clips", a.split)
    meta = {"file": [], "inst": [], "family": [], "engine": [], "vel_sensitive": [], "midi": [], "t0": []}
    notes, ped, ptr, pptr = [], [], [0], [0]
    with open(os.path.join(d, "index.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "file" not in r or not os.path.exists(os.path.join(DATA, "clips", r["file"])):
                continue
            for k in ("file", "inst", "family", "engine", "midi", "t0"):
                meta[k].append(r[k])
            meta["vel_sensitive"].append(bool(r.get("vel_sensitive", True)))
            n = np.array(r["notes"], np.float32).reshape(-1, 4)
            p = np.array(r["pedal"], np.float32).reshape(-1, 2)
            notes.append(n)
            ped.append(p)
            ptr.append(ptr[-1] + len(n))
            pptr.append(pptr[-1] + len(p))
    np.save(os.path.join(d, "notes.npy"), np.concatenate(notes) if notes else np.zeros((0, 4), np.float32))
    np.save(os.path.join(d, "ped.npy"), np.concatenate(ped) if ped else np.zeros((0, 2), np.float32))
    np.save(os.path.join(d, "ptr.npy"), np.array(ptr, np.int64))
    np.save(os.path.join(d, "pptr.npy"), np.array(pptr, np.int64))
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    fams = {x: meta["family"].count(x) for x in set(meta["family"])}
    print(f"{a.split}: {len(meta['file'])} clips, {ptr[-1]} notes; by family {fams}")


def cmd_maestro_labels(a):
    import listener_render as R
    n = 0
    for split in ("train", "validation", "test"):
        for r in maestro_rows(split):
            out = maestro_paths(r)[1]
            if os.path.exists(out):
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            notes, ped = R.read_midi(os.path.join(MAESTRO, r["midi_filename"]))
            np.savez(out, notes=np.array(notes, np.float32).reshape(-1, 4), pedal=np.array(ped, np.float32).reshape(-1, 2))
            n += 1
    print(f"wrote {n} label files")


def _transcode(job):
    """One MAESTRO recording from the zip -> 16 kHz mono FLAC (streamed, low memory)."""
    import zipfile
    import av
    import soundfile as sf
    zpath, member, out = job
    if os.path.exists(out):
        return out, "exists"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".part"
    with zipfile.ZipFile(zpath) as z, z.open(member) as fobj, av.open(fobj, "r") as inp, \
            sf.SoundFile(tmp, "w", SR, 1, "PCM_16", format="FLAC") as w:
        rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
        for fr in inp.decode(audio=0):
            for o in rs.resample(fr):
                w.write(o.to_ndarray().reshape(-1))
        for o in rs.resample(None):
            w.write(o.to_ndarray().reshape(-1))
    os.replace(tmp, out)
    return out, "ok"


def cmd_maestro_audio(a):
    import zipfile
    zpath = os.path.join(DATA, r"downloads\maestro_audio\maestro-v3.0.0.zip")
    with zipfile.ZipFile(zpath) as z:
        names = {n.split("/", 1)[-1]: n for n in z.namelist() if n.endswith(".wav")}
    jobs = []
    for split in ("train", "validation", "test"):
        for r in maestro_rows(split):
            member = names.get(r["audio_filename"])
            if member:
                jobs.append((zpath, member, maestro_paths(r)[0]))
    print(f"{len(jobs)} recordings to transcode with {a.workers} workers", flush=True)
    t0 = time.time()
    from winpool import hidden_pool
    with hidden_pool(a.workers) as pool:
        for i, (out, status) in enumerate(pool.imap_unordered(_transcode, jobs)):
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(jobs)}  {(time.time() - t0) / 60:.0f} min", flush=True)
    print("done", flush=True)


def cmd_check(a):
    """Label timing check: ByteDance's model (via our listener copy) on clean
    segments should hit the labels' onsets within a few ms on pianos."""
    import mir_eval
    sys.path.insert(0, os.path.dirname(HERE))
    from sheet2synth import listener
    rng = np.random.default_rng(a.seed)
    srcs = []
    if os.path.exists(os.path.join(DATA, "clips", a.split, "meta.json")):
        srcs.append(ClipSource(a.split))
    ms = MaestroSource("validation")
    if len(ms):
        srcs.append(ms)
    res = {}
    for s in srcs:
        for _ in range(a.n):
            rate = 2 ** (rng.uniform(-50, 50) / 1200) if a.detune else 1.0
            y, notes, info = s.sample(rng, rate)
            tr = listener.transcribe_array(y, "bytedance", a.device)
            ref = [(n[0], n[2]) for n in notes if 0.05 <= n[0] <= SEG - 0.05]
            est = [(n[0], n[2]) for n in tr["notes"] if 0.05 <= n[0] <= SEG - 0.05]
            if not ref:
                continue
            ri = np.array([[t, t + 0.1] for t, _ in ref]); rp = np.array([440 * 2 ** ((p - 69) / 12) for _, p in ref])
            ei = np.array([[t, t + 0.1] for t, _ in est]).reshape(-1, 2); ep = np.array([440 * 2 ** ((p - 69) / 12) for _, p in est])
            p_, r_, f_, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, offset_ratio=None)
            m = mir_eval.transcription.match_notes(ri, rp, ei, ep, offset_ratio=None)
            dts = [est[j][0] - ref[i][0] for i, j in m]
            key = f"{info['src']}:{info['family']}:{info['inst'].split(':')[0]}"
            res.setdefault(key, []).append((f_, np.median(dts) * 1000 if dts else np.nan))
    for k, v in sorted(res.items()):
        v = np.array(v)
        print(f"{k:28s} n={len(v):3d}  onset F1 {np.mean(v[:, 0]):.3f}  median onset error {np.nanmedian(v[:, 1]):+.1f} ms")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--split", default="train")
    sub.add_parser("maestro-labels")
    m = sub.add_parser("maestro-audio")
    m.add_argument("--workers", type=int, default=3)
    c = sub.add_parser("check")
    c.add_argument("--split", default="validation")
    c.add_argument("--n", type=int, default=32)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--detune", action="store_true")
    c.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"pack": cmd_pack, "maestro-labels": cmd_maestro_labels, "maestro-audio": cmd_maestro_audio,
     "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
