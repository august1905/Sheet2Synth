"""The homemade sheet reader: chunk images -> MusicXML, like omr.run does with
Audiveris (see docs/homemade-reader-listener.md).

    from sheet2synth import reader
    state = {}
    paths = reader.read_images(images, out_dir, log=print, state=state)
    # -> {image: [out_dir/<stem>.musicxml]}   ([] for a chunk that failed)

Per chunk: staff.find_staves (exact staff geometry) -> net.infer (ReaderNet
glyphs + line masks) -> assemble (barlines, clefs, keys, chords, beams,
ties, tuplets, voices ...) -> rhythm.solve per measure (onsets, durations,
confidence, alternatives) -> musicxml.write. Next to each MusicXML,
<stem>.reader.json holds the per-measure confidence, per-note confidence
and up to 3 alternative readings of uncertain measures with their costs.
Per note: conf = min(head detection score, the event's rhythm confidence);
pconf = how likely the PITCH is right (calibrated on degraded scans and
video frames: see assemble.pitch_conf).

`state` (a dict, updated in place) carries what a system does not reprint
from one chunk to the next when chunks are given in order: time signature,
key, clefs, ties and ottava lines running into the next system, an open
volta. Pass the same dict for every call of one piece (or None: each call
then starts fresh but still carries state across its own images).
"""
from __future__ import annotations

import glob
import json
import os
import threading
import time
from fractions import Fraction as F

import numpy as np

from . import assemble as _assemble
from . import detections as _dets
from . import musicxml as _mx
from . import staff as _staff

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "models", "reader.pt")
DEV_RUNS = os.path.join(os.path.expanduser("~"), "s2s_data", "reader", "runs")

_model = None
_model_path = None
_lock = threading.Lock()


class ReaderUnavailable(RuntimeError):
    """No ReaderNet checkpoint: the caller should use Audiveris."""


def model_path():
    """The checkpoint to use: $S2S_READER_MODEL, models/reader.pt, else the
    newest interim checkpoint of a development run (or None)."""
    p = os.environ.get("S2S_READER_MODEL")
    if p and os.path.exists(p):
        return p
    if os.path.exists(DEFAULT_MODEL):
        return DEFAULT_MODEL
    # a development run: its best checkpoint (by validation), else its newest
    best = glob.glob(os.path.join(DEV_RUNS, "*", "best.pt"))
    if best:
        return max(best, key=os.path.getmtime)
    runs = glob.glob(os.path.join(DEV_RUNS, "*.pt")) + glob.glob(os.path.join(DEV_RUNS, "*", "*.pt"))
    return max(runs, key=os.path.getmtime) if runs else None


def available():
    return model_path() is not None


def load_model(path=None, log=print):
    """Load (once) and return the ReaderNet."""
    global _model, _model_path
    path = path or model_path()
    if path is None:
        raise ReaderUnavailable("no reader model (sheet2synth/reader/models/reader.pt)")
    with _lock:
        if _model is None or _model_path != path:
            from . import net
            t = time.perf_counter()
            _model = net.load(path)
            _model_path = path
            log(f"reader: model {os.path.basename(path)} loaded in {time.perf_counter() - t:.1f}s")
    return _model


# ----------------------------------------------------------------------------- one chunk
def read_detections(dets, state=None, system=None):
    """Assemble + solve one system from Detections. Returns (SystemResult,
    new state, assembler)."""
    return _assemble.assemble(dets, state=state, system=system)


def read_array(gray, model, state=None, log=None):
    """One chunk image (uint8 gray) -> (SystemResult, new state, timing)."""
    from . import net
    tm = {}
    t = time.perf_counter()
    system = _staff.find_staves(gray)
    tm["staff"] = time.perf_counter() - t
    if not system.staves:
        raise ValueError("no staff found")
    t = time.perf_counter()
    out = net.infer(model, gray, interline=system.interline)
    tm["net"] = time.perf_counter() - t
    t = time.perf_counter()
    dets = _dets.from_net(out, gray)
    dets.interline = system.interline
    res, st, a = _assemble.assemble(dets, state=state, system=system)
    tm["assemble"] = time.perf_counter() - t
    return res, st, tm


def _notes(m):
    """The notes of a solved measure, as the .reader.json lists them ("tie":
    "stop" on a note that continues a tie: it is not struck again)."""
    notes = []
    for e in m.events:
        for n in (e.notes if e.kind == "chord" else []):
            x = {"midi": n.midi, "staff": n.staff, "voice": e.voice, "onset": str(F(e.onset or 0)),
                 "dur": str(F(e.dur or 0)), "conf": round(float(min(n.conf, e.conf)), 3),
                 "pconf": round(float(n.pconf), 3)}
            if n.tie_stop:
                x["tie"] = "stop"
            notes.append(x)
        for g in e.graces:
            for n in g.notes:
                notes.append({"midi": n.midi, "staff": n.staff, "voice": e.voice, "onset": str(F(e.onset or 0)),
                              "dur": "0", "grace": True, "conf": round(float(n.conf), 3),
                              "pconf": round(float(n.pconf), 3)})
    return notes


def report(res, timing=None, source=None, readings=None):
    """The .reader.json content of a solved system. readings: {bar index:
    [(k, file name, measure read the k-th other way)]} (see write_outputs):
    listed per bar as "readings" with their notes, for the recording to
    choose from (sheet2synth.readings)."""
    ms = []
    for i, m in enumerate(res.measures):
        ms.append({"index": i, "x0": round(m.x0, 1), "x1": round(m.x1, 1),
                   "length": str(m.length) if m.length is not None else None,
                   "nominal": str(m.nominal) if m.nominal is not None else None,
                   "pickup": m.pickup, "conf": round(float(m.conf), 3), "cost": round(float(m.cost), 3),
                   "status": m.status, "notes": _notes(m),
                   "alternatives": m.alternatives if m.conf < 0.95 else [],
                   "readings": [{"k": k, "file": f, "length": str(r.length), "cost": round(float(r.cost), 3),
                                 "status": r.status, "notes": _notes(r)}
                                for k, f, r in (readings or {}).get(i, [])]})
    return {"schema": 1, "source": source, "n_staves": res.n_staves, "interline": round(res.interline, 3),
            "clefs": [list(c) for c in res.clefs], "key": res.key,
            "time": list(res.time) if res.time else None, "measures": ms, "log": res.log,
            "timing": {k: round(v, 4) for k, v in (timing or {}).items()}}


def write_outputs(res, out_dir, stem, timing=None, source=None):
    """<stem>.musicxml (the reading), <stem>.reader.json and, for the bars
    with readings that sound different (Measure.readings),
    <stem>.alt<k>.musicxml: the system with each such bar read its k-th
    other way (k = 1..3), for omrfix.splice."""
    xml = os.path.join(out_dir, stem + ".musicxml")
    _mx.write(res, xml)
    readings = {}
    for k in range(1, _assemble.N_READINGS + 1):
        got = _assemble.reading_result(res, k)
        if got is None:
            break
        alt, bars = got
        name = f"{stem}.alt{k}.musicxml"
        _mx.write(alt, os.path.join(out_dir, name))
        for i in bars:
            readings.setdefault(i, []).append((k, name, alt.measures[i]))
    with open(os.path.join(out_dir, stem + ".reader.json"), "w", encoding="utf-8") as f:
        json.dump(report(res, timing, source, readings), f, indent=1, default=str)
    return xml


def _state_copy(st):
    return json.loads(json.dumps(st or {}, default=list))


# ----------------------------------------------------------------------------- the app's entry point
def read_images(images, out_dir, log=print, check=None, progress=None, state=None, model=None):
    """Read chunk images into MusicXML. Returns {image: [xml path]} ([] for a
    chunk that could not be read). check() is called between chunks (it may
    raise to cancel); progress(fraction, detail) after each chunk."""
    os.makedirs(out_dir, exist_ok=True)
    m = model if model is not None else load_model(log=log)
    st = state if state is not None else {}
    out = {}
    n = len(images)
    t_all = time.perf_counter()
    for k, path in enumerate(images):
        if check:
            check()
        stem = os.path.splitext(os.path.basename(path))[0]
        t0 = time.perf_counter()
        try:
            gray = _dets.read_gray(path)
            if gray is None:
                raise ValueError("cannot read the image")
            res, new_st, tm = read_array(gray, m, state=_state_copy(st))
            t = time.perf_counter()
            xml = write_outputs(res, out_dir, stem, tm, source=os.path.basename(path))
            tm["write"] = time.perf_counter() - t
            st.clear()
            st.update(new_st)
            out[path] = [xml]
            unsure = sum(1 for mm in res.measures if mm.conf < 0.5)
            log(f"reader: {stem}: {len(res.measures)} bars"
                + (f", {unsure} unsure" if unsure else "")
                + f" ({(time.perf_counter() - t0) * 1000:.0f} ms: staff {tm['staff'] * 1000:.0f}, net "
                  f"{tm['net'] * 1000:.0f}, assembly {tm['assemble'] * 1000:.0f})")
        except Exception as e:     # one bad chunk never stops the others
            if type(e).__name__ in ("Cancelled", "KeyboardInterrupt"):
                raise
            log(f"reader: {stem} failed: {type(e).__name__}: {e}")
            out[path] = []
        if progress:
            try:
                progress((k + 1) / max(1, n), stem)
            except Exception:
                pass
    if n > 1:
        log(f"reader: {n} chunks in {time.perf_counter() - t_all:.1f}s")
    return out
