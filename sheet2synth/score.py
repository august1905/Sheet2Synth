"""Read Audiveris MusicXML per chunk, stitch into one performance, write
Synthesia-ready MIDI and an editable MusicXML."""
import copy
import warnings

import mido
from music21 import (bar, clef, converter, harmony, key, meter, note, chord,
                     spanner, stream)

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- reading
def _staff_streams(score, n_staves):
    parts = list(score.parts)
    return parts[:n_staves] + [None] * max(0, n_staves - len(parts))


def _first(stream_, cls):
    for e in stream_.recurse().getElementsByClass(cls):
        return e
    return None


def _last(stream_, cls):
    out = None
    for e in stream_.recurse().getElementsByClass(cls):
        out = e
    return out


def read_chunk(paths, n_staves):
    """Return dict with measures + attributes, or None."""
    measures, attrs = [], {"fifths": None, "time": None, "clefs_first": [],
                           "clefs_last": []}
    for path in paths:
        try:
            sc = converter.parse(path)
        except Exception:
            continue
        staves = _staff_streams(sc, n_staves)
        if attrs["fifths"] is None:
            ks = _first(sc, key.KeySignature)
            attrs["fifths"] = ks.sharps if ks is not None else None
        if attrs["time"] is None:
            ts = _first(sc, meter.TimeSignature)
            attrs["time"] = (ts.numerator, ts.denominator) if ts is not None else None
        per_staff = []
        for st in staves:
            if st is None:
                per_staff.append([])
                attrs["clefs_first"].append(None)
                attrs["clefs_last"].append(None)
                continue
            c0, c1 = _first(st, clef.Clef), _last(st, clef.Clef)
            attrs["clefs_first"].append(_clef_name(c0))
            attrs["clefs_last"].append(_clef_name(c1))
            endings = {}
            for rb in st.recurse().getElementsByClass(spanner.RepeatBracket):
                try:
                    num = int(str(rb.number).split(",")[0].strip())
                except ValueError:
                    num = 1
                for m in rb.getSpannedElements():
                    endings[id(m)] = num
            try:
                st = st.stripTies(matchByPitch=True)
            except Exception:
                pass
            ms = []
            for m in st.getElementsByClass(stream.Measure):
                ev, chords_ = [], []
                for n in m.recurse().notes:
                    off = float(n.getOffsetInHierarchy(m))
                    if isinstance(n, harmony.ChordSymbol):
                        chords_.append((off, n.figure))
                        continue
                    ps = [p.midi for p in n.pitches]
                    if not ps:
                        continue
                    grace = n.duration.isGrace
                    ev.append((off, float(n.quarterLength), ps, grace))
                lb, rb_ = m.leftBarline, m.rightBarline
                ms.append({
                    "events": ev, "chords": chords_,
                    "len": float(m.highestTime),
                    "has_content": bool(ev) or bool(list(m.recurse().notesAndRests)),
                    "rep_start": isinstance(lb, bar.Repeat) and lb.direction == "start",
                    "rep_end": isinstance(rb_, bar.Repeat) and rb_.direction == "end",
                    "ending": endings.get(id(m), 0),
                    "m21": m,
                })
            per_staff.append(ms)
        n_meas = max(len(x) for x in per_staff) if per_staff else 0
        for i in range(n_meas):
            row = [x[i] if i < len(x) else None for x in per_staff]
            if not any(r and r["has_content"] for r in row):
                continue
            measures.append({
                "staves": row,
                "len": max(r["len"] for r in row if r),
                "rep_start": any(r and r["rep_start"] for r in row),
                "rep_end": any(r and r["rep_end"] for r in row),
                "ending": max((r["ending"] for r in row if r), default=0),
                "chords": [c for r in row if r for c in r["chords"]],
            })
    if not measures:
        return None
    return {"measures": measures, **attrs}


def _clef_name(c):
    if c is None:
        return None
    if isinstance(c, clef.FClef):
        return "bass"
    if isinstance(c, clef.GClef):
        return "treble"
    return None


# ---------------------------------------------------------------- stitching
def expand_repeats(measures):
    out, i, start, second, end_idx = [], 0, 0, False, -1
    guard = 0
    while i < len(measures) and guard < 10 * len(measures) + 10:
        guard += 1
        m = measures[i]
        if m["rep_start"] and not second:
            start = i
        if second and m["ending"] == 1:
            i += 1
            continue
        if second and m["ending"] == 0 and i > end_idx:
            second = False
        if not second and m["ending"] >= 2 and end_idx < i:
            # second ending reached without a repeat (OMR miss): play it
            pass
        out.append(m)
        if m["rep_end"] and not second:
            second, end_idx = True, i
            i = start
            continue
        i += 1
    return out


def stitch(chunks, time_sig=None, do_repeats=False):
    """chunks: list of dicts with 'data' (read_chunk result) and 't'.
    Returns (notes, measures_meta, chunk_beats)."""
    ts_len = (4.0 * time_sig[0] / time_sig[1]) if time_sig else None
    all_meas = []
    for ci, ch in enumerate(chunks):
        for m in ch["data"]["measures"]:
            all_meas.append(dict(m, chunk=ci))
    if do_repeats:
        all_meas = expand_repeats(all_meas)
    notes, pos, meta = [], 0.0, []
    chunk_beats = [0.0] * len(chunks)
    for mi, m in enumerate(all_meas):
        L = m["len"]
        lens = [st["len"] for st in m["staves"] if st and st["events"]]
        pickup = (mi == 0 and ts_len and lens and max(lens) <= ts_len * 0.75
                  and max(lens) - min(lens) < 0.26)
        if ts_len and L <= ts_len * 1.5:
            L = ts_len
        for si, st in enumerate(m["staves"]):
            if not st:
                continue
            hand = "R" if si == 0 else "L"
            shift = 0.0
            evs = st["events"]
            if pickup:  # right-align a short first bar (anacrusis)
                shift = L - max(lens)
            elif evs:
                content = max(o + d for o, d, _, g in evs)
                first = min(o for o, _, _, _ in evs)
                deficit = L - max(content, st["len"])
                # a missed rest at the start of the bar is the most common OMR slip
                if 0.24 < deficit <= 1.01 and first < 1e-6:
                    shift = deficit
            for off, dur, ps, grace in evs:
                off += shift
                if off >= L + 1e-6:
                    continue
                s = pos + off
                d = dur
                if grace or d <= 0:
                    s, d = max(0.0, s - 0.125), 0.125
                for p in ps:
                    notes.append({"start": s, "dur": max(0.05, d), "pitch": p,
                                  "hand": hand, "measure": mi})
        meta.append({"start": pos, "len": L, "chords": m["chords"],
                     "chunk": m["chunk"]})
        chunk_beats[m["chunk"]] += L
        pos += L
    return notes, meta, chunk_beats


def estimate_bpm(chunks, chunk_beats, default=90):
    ts = [c["t"] for c in chunks]
    if len(ts) < 2:
        return default
    t_last = max(ts)
    t_first = min(ts)
    if t_last - t_first < 3:
        return default
    beats = sum(b for b, t in zip(chunk_beats, ts) if t < t_last - 1e-3)
    bpm = beats / (t_last - t_first) * 60.0
    while bpm > 220:
        bpm /= 2
    while bpm < 35:
        bpm *= 2
    return int(round(bpm))


def estimate_bpm_scroll(segments, total_beats):
    """Scrolling sheets: tempo = scroll speed / pixels per beat."""
    import numpy as np
    pts = []
    for seg in segments:
        ct = seg.col_time
        t0 = ct[0]
        idx = np.where(np.diff(ct) > 0)[0] + 1  # first column of each appended piece
        for i in idx:
            if ct[i] > t0:
                pts.append((float(ct[i]), float(i), id(seg)))
    if len(pts) < 6 or total_beats <= 0:
        return None
    speeds = []
    for sid in {p[2] for p in pts}:
        sp = [(t, x) for t, x, s in pts if s == sid]
        if len(sp) >= 4:
            t, x = np.array(sp).T
            speeds.append((np.polyfit(t, x, 1)[0], len(sp)))
    if not speeds:
        return None
    v = sum(a * n for a, n in speeds) / sum(n for _, n in speeds)
    width = sum(seg.img.shape[1] for seg in segments)
    bpm = v / (width / total_beats) * 60.0
    while bpm > 220:
        bpm /= 2
    while bpm < 35:
        bpm *= 2
    return int(round(bpm))


def apply_swing(notes, ratio):
    """Swing straight eighths: off-beat eighths start at `ratio` of the beat."""
    if not ratio or abs(ratio - 0.5) < 1e-3:
        return notes
    for n in notes:
        fr = n["start"] % 1.0
        base = n["start"] - fr
        if abs(fr - 0.5) < 0.02:
            n["start"] = base + ratio
            if abs(n["dur"] - 0.5) < 0.02:
                n["dur"] = 1.0 - ratio
        elif fr < 0.02 and abs(n["dur"] - 0.5) < 0.02:
            n["dur"] = ratio
    return notes


# ---------------------------------------------------------------- writing
def write_midi(notes, path, bpm, time_sig=None, tracks=(("R", "Right Hand"), ("L", "Left Hand")),
               program=0):
    tpb = 480
    mf = mido.MidiFile(ticks_per_beat=tpb)
    t0 = mido.MidiTrack()
    mf.tracks.append(t0)
    t0.append(mido.MetaMessage("track_name", name="Tempo", time=0))
    t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    if time_sig:
        t0.append(mido.MetaMessage("time_signature", numerator=time_sig[0],
                                   denominator=time_sig[1], time=0))
    t0.append(mido.MetaMessage("end_of_track", time=0))
    for ch, (hand, name) in enumerate(tracks):
        tr = mido.MidiTrack()
        mf.tracks.append(tr)
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        tr.append(mido.Message("program_change", program=program, channel=ch, time=0))
        evs = []
        for n in notes:
            if n["hand"] != hand:
                continue
            a = int(round(n["start"] * tpb))
            b = max(a + 10, int(round((n["start"] + n["dur"]) * tpb)) - 5)
            p = int(min(127, max(0, n["pitch"])))
            evs.append((a, 1, p, n.get("vel", 80)))
            evs.append((b, 0, p, 0))
        evs.sort(key=lambda e: (e[0], e[1]))
        # avoid same-pitch overlaps: drop note_off that lands after a re-strike
        last, active = 0, {}
        for tick, on, p, v in evs:
            if on:
                if active.get(p, 0) > 0:
                    tr.append(mido.Message("note_off", note=p, velocity=0, channel=ch,
                                           time=tick - last))
                    last = tick
                    active[p] -= 1
                tr.append(mido.Message("note_on", note=p, velocity=v, channel=ch,
                                       time=tick - last))
                active[p] = active.get(p, 0) + 1
            else:
                if active.get(p, 0) <= 0:
                    continue
                tr.append(mido.Message("note_off", note=p, velocity=0, channel=ch,
                                       time=tick - last))
                active[p] -= 1
            last = tick
        tr.append(mido.MetaMessage("end_of_track", time=0))
    mf.save(path)


def write_musicxml(chunks, path, n_staves, fifths, time_sig, clefs, do_repeats=False):
    """Editable score built from the OMR measures (open in MuseScore to fix)."""
    sc = stream.Score()
    names = ["Right Hand", "Left Hand"] + [f"Staff {i}" for i in range(3, 10)]
    parts = [stream.PartStaff(id=f"P{i}") for i in range(n_staves)]
    for i, p in enumerate(parts):
        p.partName = names[i]
    all_meas = [m for ch in chunks for m in ch["data"]["measures"]]
    if do_repeats:
        all_meas = expand_repeats(all_meas)
    for mi, m in enumerate(all_meas):
        for si in range(n_staves):
            src = m["staves"][si] if si < len(m["staves"]) else None
            mm = copy.deepcopy(src["m21"]) if src else stream.Measure()
            mm.number = mi + 1
            if mi == 0:
                for cls in (clef.Clef, key.KeySignature, meter.TimeSignature):
                    for e in list(mm.recurse().getElementsByClass(cls)):
                        e.activeSite.remove(e)
                mm.insert(0, clef.TrebleClef() if clefs[si] != "bass" else clef.BassClef())
                if fifths is not None:
                    mm.insert(0, key.KeySignature(fifths))
                if time_sig:
                    mm.insert(0, meter.TimeSignature(f"{time_sig[0]}/{time_sig[1]}"))
            parts[si].append(mm)
    for p in parts:
        sc.insert(0, p)
    sc.insert(0, layout_group(parts))
    sc.write("musicxml", fp=path)


def layout_group(parts):
    from music21 import layout
    return layout.StaffGroup(parts, name="Piano", symbol="brace", barTogether=True)
