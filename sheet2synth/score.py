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


def _parse(path):
    """music21's score of an OMR file. In a file with no time signature (every
    system but the first), a whole-bar rest keeps the length Audiveris wrote:
    music21 would make it a bar of its default 4/4. Regression (Skating, 3/4:
    each bar with a whole-bar rest read as 4 beats)."""
    from . import omrfix
    import xml.etree.ElementTree as ET
    root = omrfix.load(path)
    if root is not None and root.find(".//time") is None:
        rests = [r for r in root.iter("rest") if r.get("measure") == "yes"]
        for r in rests:
            del r.attrib["measure"]
        if rests:
            return converter.parseData(ET.tostring(root, encoding="unicode"), format="musicxml")
    return converter.parse(path)


def _member_ties(n):
    """(midi, tie type or None) of each note of a music21 note or chord."""
    mem = list(n.notes) if isinstance(n, chord.Chord) else [n]
    out = []
    for x in mem:
        p = getattr(x, "pitch", None)
        if p is None:
            continue
        t = x.tie if x.tie is not None else (n.tie if len(mem) == 1 else None)
        out.append((p.midi, t.type if t is not None else None))
    return out


TIE_GAP = 2.0   # quarters a tie may bridge when the voices around it don't add up


def staff_events(measures):
    """Events of one staff's bars with ties joined note to note: a note carrying
    a tie stop continues the open tie of its own pitch on the staff, in any
    voice. music21's stripTies flattens the voices and joins by adjacency, so a
    tied note followed by the same pitch in another voice swallowed it, and the
    note it was tied to was played again. Regression (The Name of Life, Joe
    Hisaishi: 25 tied notes of 11 systems re-struck, chunk 1 bar 1 the E-flat
    and B-flat tied over beat 3).
    Returns per bar (events, chords, tie_in, tie_out): tie_in holds the
    (offset, midi) of tie stops with no tie open (tied in from the previous
    system), tie_out the notes whose tie is still open at the end (tied into
    the next system); stitch joins the two."""
    open_ = {}          # midi -> record of the note whose tie is open
    out, pos = [], 0.0
    for m in measures:
        items, chords_ = [], []
        for k, n in enumerate(m.recurse().notes):
            off = float(n.getOffsetInHierarchy(m))
            if isinstance(n, harmony.ChordSymbol):
                chords_.append((off, n.figure))
                continue
            items.append((off, k, n))
        items.sort(key=lambda x: (x[0], x[1]))   # time order across the voices
        recs = []
        for off, k, n in items:
            ql, grace, at = float(n.quarterLength), n.duration.isGrace, pos + off
            for midi, tt in _member_ties(n):
                o = open_.get(midi)
                if not grace and tt in ("stop", "continue") and o is not None \
                        and o["at"] < at - 1e-6 and at - (o["at"] + o["ql"]) <= TIE_GAP + 1e-6:
                    o["ql"] = max(o["at"] + o["ql"], at + ql) - o["at"]
                    if tt == "stop":
                        del open_[midi]
                    continue
                if o is not None and not grace and at >= o["at"] + 1e-6:
                    del open_[midi]     # struck again: that tie went nowhere
                rec = {"off": off, "ql": ql, "midi": midi, "grace": grace, "k": k, "at": at,
                       "tie_in": not grace and tt in ("stop", "continue"), "tie_out": False}
                recs.append(rec)
                if not grace and tt in ("start", "continue"):
                    open_[midi] = rec
        out.append((recs, chords_))
        pos += float(m.highestTime)
    for rec in open_.values():
        rec["tie_out"] = True
    bars = []
    for recs, chords_ in out:
        ev, groups = [], {}
        for r in recs:      # a chord stays one event unless a tie lengthened some of its notes
            key_ = (r["k"], r["ql"])
            if key_ not in groups:
                groups[key_] = (r["off"], r["ql"], [], r["grace"])
                ev.append(groups[key_])
            groups[key_][2].append(r["midi"])
        tin = {(round(r["off"], 3), r["midi"]) for r in recs if r["tie_in"]}
        tout = {(round(r["off"], 3), r["midi"]) for r in recs if r["tie_out"]}
        bars.append((ev, chords_, tin, tout))
    return bars


def read_chunk(paths, n_staves):
    """Return dict with measures + attributes, or None."""
    measures, attrs = [], {"fifths": None, "time": None, "clefs_first": [],
                           "clefs_last": [], "bpm": None}
    for path in paths:
        try:
            sc = _parse(path)
        except Exception:
            continue
        staves = _staff_streams(sc, n_staves)
        if attrs["fifths"] is None:
            ks = _first(sc, key.KeySignature)
            attrs["fifths"] = ks.sharps if ks is not None else None
        if attrs["time"] is None:
            ts = _first(sc, meter.TimeSignature)
            attrs["time"] = (ts.numerator, ts.denominator) if ts is not None else None
        if attrs["bpm"] is None:
            attrs["bpm"] = metronome_bpm(sc)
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
            # a bar's length is its own notes', not the joined ones': a note tied
            # into the next bar doesn't make its bar longer (Skating: a chord
            # tied over the barline made a 3/4 bar 5 beats)
            bars_ = list(st.getElementsByClass(stream.Measure))
            ms = []
            for m, (ev, chords_, tin, tout) in zip(bars_, staff_events(bars_)):
                lb, rb_ = m.leftBarline, m.rightBarline
                ms.append({
                    "events": ev, "chords": chords_, "tie_in": tin, "tie_out": tout,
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
                "index": i,          # the bar's place in the MusicXML (empty bars are left out)
                "len": max(r["len"] for r in row if r),
                "rep_start": any(r and r["rep_start"] for r in row),
                "rep_end": any(r and r["rep_end"] for r in row),
                "ending": max((r["ending"] for r in row if r), default=0),
                "chords": [c for r in row if r for c in r["chords"]],
            })
    if not measures:
        return None
    return {"measures": measures, **attrs}


def metronome_bpm(sc):
    """Quarter-note tempo of the first metronome mark with a number (a printed
    "♩ = 72" or a <sound tempo>), or None. Tempo words alone don't count."""
    from music21 import tempo
    for t in sc.recurse().getElementsByClass(tempo.MetronomeMark):
        if getattr(t, "numberImplicit", False):
            continue
        try:
            q = t.getQuarterBPM()
        except Exception:
            q = None
        if q and q > 0:
            return float(q)
    return None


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


def _bar_ts(m):
    """(num, den) of a time signature printed in this bar, or None."""
    for st in m["staves"]:
        if st and st.get("m21") is not None:
            for t in st["m21"].recurse().getElementsByClass(meter.TimeSignature):
                return t.numerator, t.denominator
    return None


METERS = (1.5, 2.0, 3.0, 4.0, 4.5, 6.0)   # bar lengths (quarters) a section may be in


def _bar_lens(m):
    """The lengths the staves of a bar fill (a voice slip inflates one staff only)."""
    return {round(st["len"], 3) for st in m["staves"] if st and st["events"]} or {round(m["len"], 3)}


def _support(bars, length):
    return sum(any(abs(x - length) < 1e-3 for x in b) for b in bars) / max(1, len(bars))


def infer_time_sig(chunks):
    """A time signature from the bar lengths when the OMR read none (Hugo's
    "C", Anomalie's 4/4 on a cut-off first system): the length most bars fill."""
    bars = [_bar_lens(m) for ch in chunks for m in ch["data"]["measures"]]
    if len(bars) < 4:
        return None
    best = max(METERS, key=lambda c: _support(bars, c))
    return bar_sig(best) if _support(bars, best) >= 0.4 else None


def section_meters(measures, ts_len, w=8):
    """Bar length in effect for every bar: the piece's meter, unless the bars
    around (+-w) clearly fill another one (Ballade No. 1: a 4/4 Largo, then 6/4,
    then a 2/2 coda; Audiveris reads only the first). A lone flip is smoothed out."""
    bars = [_bar_lens(m) for m in measures]
    pick = []
    for i in range(len(bars)):
        win = bars[max(0, i - w):i + w + 1]
        best = max(METERS, key=lambda c: _support(win, c))
        sb, s0 = _support(win, best), _support(win, ts_len)
        pick.append(best if abs(best - ts_len) > 1e-3 and sb >= 0.4 and sb >= s0 + 0.25 else ts_len)
    out = []
    for i in range(len(pick)):
        win = pick[max(0, i - 4):i + 5]
        out.append(max(win, key=win.count))
    return out


def bars_with_meters(chunks):
    """Every bar of the chunks, with its chunk index and the meter in effect
    (a 2/4 bar keeps 2/4 until the next time signature)."""
    out = []
    for ci, ch in enumerate(chunks):
        cur = ch["data"].get("time")
        for m in ch["data"]["measures"]:
            cur = _bar_ts(m) or cur
            out.append(dict(m, chunk=ci, meter=cur))
    return out


def bar_nominals(measures, ts_len):
    """The length each bar should fill: its own meter when a staff fills it
    exactly, else the meter of its section (section_meters). Regression
    (Hiromi's Delusion: 7/8 with 3/8, 4/8 and 6/8 bars, a 4/4 and a 3/4
    section, all printed and read; every bar was padded to 7/8, 35 of 89
    bars "didn't add up" and the start was out of time)."""
    out = []
    for m, sec in zip(measures, section_meters(measures, ts_len)):
        t = m.get("meter")
        own = 4.0 * t[0] / t[1] if t else None
        out.append(own if own and any(abs(x - own) < 1e-3 for x in _bar_lens(m)) else sec)
    return out


def merge_split_bars(measures, ts_len):
    """Two short bars of one system that add up to exactly one bar are one bar
    the OMR split at a false barline (George Collier videos: a grey playback
    cursor read as a barline, bars 25 and 31 became 2+2 and 3+1 beats). Never
    at a repeat barline, a bar with its own time signature, or in a system whose
    meter differs (real 2/4 bars in a 4/4 piece)."""
    def own_meter(x):
        tt = x.get("meter")  # the time signature in effect in its system
        return (tt and abs(4.0 * tt[0] / tt[1] - ts_len) > 1e-3) or _bar_ts(x) is not None
    out = []
    for m in measures:
        p = out[-1] if out else None
        ts_len = m.get("nominal") or ts_len  # the section's meter
        if (p is not None and p["chunk"] == m["chunk"] and p["len"] < ts_len - 1e-3
                and abs((p.get("nominal") or ts_len) - ts_len) < 1e-3   # (a 3/8 bar, then a 4/8 one: two bars)
                and m["len"] < ts_len - 1e-3 and abs(p["len"] + m["len"] - ts_len) < 1e-3
                and not p.get("merged") and not p["rep_end"] and not m["rep_start"]
                and not own_meter(p) and not own_meter(m)):
            off = p["len"]
            staves = []
            for a, b in zip(p["staves"], m["staves"]):
                if not (a or b):
                    staves.append(a)
                    continue
                a = a or {"events": [], "len": 0.0}
                b = b or {"events": [], "len": 0.0}
                staves.append(dict(a, events=a["events"] + [(o + off, d, ps, g) for o, d, ps, g in b["events"]],
                                   len=off + b["len"],
                                   **{k: set(a.get(k, ())) | {(round(o + off, 3), p) for o, p in b.get(k, ())}
                                      for k in ("tie_in", "tie_out")}))
            out[-1] = dict(p, staves=staves, len=ts_len, merged=True, rep_end=m["rep_end"],
                           ending=max(p["ending"], m["ending"]),
                           chords=p["chords"] + [(o + off, f) for o, f in m["chords"]])
        else:
            out.append(m)
    return out


def stitch(chunks, time_sig=None, do_repeats=False, pad_short=True):
    """chunks: list of dicts with 'data' (read_chunk result) and 't'.
    pad_short=False (time signature inferred, not read): a short bar keeps its
    length (Hugo's 3/4 bars in a piece whose "C" Audiveris didn't read).
    Returns (notes, measures_meta, chunk_beats)."""
    ts_len = (4.0 * time_sig[0] / time_sig[1]) if time_sig else None
    all_meas = bars_with_meters(chunks)
    if ts_len:
        for m, nominal in zip(all_meas, bar_nominals(all_meas, ts_len)):
            m["nominal"] = nominal
        all_meas = merge_split_bars(all_meas, ts_len)
    if do_repeats:
        all_meas = expand_repeats(all_meas)
    notes, pos, meta = [], 0.0, []
    last = {}    # (hand, pitch) -> [its latest note, tied into the next system]
    chunk_beats = [0.0] * len(chunks)
    for mi, m in enumerate(all_meas):
        L = m["len"]
        ts_len = m.get("nominal") or ts_len  # the meter of this bar's section
        lens = [st["len"] for st in m["staves"] if st and st["events"]]
        pickup = (mi == 0 and ts_len and lens and max(lens) <= ts_len * 0.75
                  and max(lens) - min(lens) < 0.26)
        late = ts_len and any(o >= ts_len + 1e-6 for st in m["staves"] if st
                              for o, _, _, _ in st["events"])
        if ts_len and L <= ts_len * 1.5 and not late and (pad_short or L > ts_len):
            # (notes the OMR put past the barline keep their bar's length: they
            # were dropped, 102 of Sunny's sheet notes; the audio times them)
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
            # grace notes before one note are played one after another, just before it
            n_gr, k_gr = {}, {}
            for j, (off, dur, ps, grace) in enumerate(evs):
                if grace or dur <= 0:
                    k_gr[j] = n_gr.get(off, 0)
                    n_gr[off] = k_gr[j] + 1
            for j, (off, dur, ps, grace) in enumerate(evs):
                g_off = off
                off += shift
                if off >= L + 1e-6:
                    continue
                s = pos + off
                d = dur
                if grace or d <= 0:
                    g = min(0.125, 0.375 / n_gr[g_off])
                    s, d = max(0.0, s - (n_gr[g_off] - k_gr[j]) * g), g
                conf = m.get("pconf") or {}
                tin, tout = st.get("tie_in") or (), st.get("tie_out") or ()
                for p in ps:
                    key_ = (round(g_off, 3), p)
                    prev = last.get((hand, p))
                    if key_ in tin and prev is not None and prev[1] and prev[0]["start"] < s - 1e-6 \
                            and -0.05 <= s - (prev[0]["start"] + prev[0]["dur"]) <= TIE_GAP / 2 + 1e-6:
                        # tied over the system break: the note goes on sounding
                        prev[0]["dur"] = s + max(0.05, d) - prev[0]["start"]
                        prev[1] = key_ in tout
                        continue
                    n = {"start": s, "dur": max(0.05, d), "pitch": p, "hand": hand, "measure": mi}
                    if key_ in conf:   # how sure the sheet reader is of its pitch
                        n["pconf"] = conf[key_]
                    notes.append(n)
                    last[(hand, p)] = [n, key_ in tout and not grace]
        meta.append({"start": pos, "len": L, "chords": m["chords"],
                     "chunk": m["chunk"], "nominal": ts_len,
                     # the bar's place in its chunk's MusicXML (two joined: the first's)
                     "index": m.get("index"), "merged": bool(m.get("merged"))})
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
               program=0, tempos=None):
    """Grid MIDI at `bpm`; tempos=[(beat, bpm)] writes that tempo map instead
    (a MusicXML score's tempo marks, a MIDI file's own tempo changes)."""
    tpb = 480
    mf = mido.MidiFile(ticks_per_beat=tpb)
    t0 = mido.MidiTrack()
    mf.tracks.append(t0)
    t0.append(mido.MetaMessage("track_name", name="Tempo", time=0))
    tmap = sorted((max(0, int(round(b * tpb))), v) for b, v in (tempos or []) if v and v > 0)
    if not tmap or tmap[0][0] > 0:
        tmap.insert(0, (0, bpm))
    t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tmap[0][1]), time=0))
    if time_sig:
        t0.append(mido.MetaMessage("time_signature", numerator=time_sig[0],
                                   denominator=time_sig[1], time=0))
    last, cur = 0, mido.bpm2tempo(tmap[0][1])
    for tick, v in tmap[1:]:
        if mido.bpm2tempo(v) == cur:   # a mark repeating the tempo in effect
            continue
        cur = mido.bpm2tempo(v)
        t0.append(mido.MetaMessage("set_tempo", tempo=cur, time=tick - last))
        last = tick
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


def bar_sig(length, time_sig=None):
    """Time signature holding a bar of `length` quarters: the piece's own when
    it fits, else an exact one (13/8), else the next 1/16 up (never overfull)."""
    if time_sig and abs(length - 4.0 * time_sig[0] / time_sig[1]) < 1e-6:
        return tuple(time_sig)
    for d in ((time_sig[1],) if time_sig else ()) + (4, 8, 16):
        n = length * d / 4
        if abs(n - round(n)) < 1e-6 and round(n) >= 1:
            return int(round(n)), d
    return max(1, int(-(-length * 4 // 1))), 16


def write_musicxml(chunks, path, n_staves, fifths, time_sig, clefs, do_repeats=False):
    """Editable score built from the OMR measures (open in MuseScore to fix).
    No time signature read: each bar gets one of its own length wherever the
    length changes (music21 would otherwise re-bar the whole score: 50 -> 94)."""
    sc = stream.Score()
    names = ["Right Hand", "Left Hand"] + [f"Staff {i}" for i in range(3, 10)]
    parts = [stream.PartStaff(id=f"P{i}") for i in range(n_staves)]
    for i, p in enumerate(parts):
        p.partName = names[i]
    all_meas = [m for ch in chunks for m in ch["data"]["measures"]]
    if do_repeats:
        all_meas = expand_repeats(all_meas)
    prev_sig = None
    for mi, m in enumerate(all_meas):
        sig = None if time_sig else bar_sig(m["len"])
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
            if sig and sig != prev_sig:
                for e in list(mm.recurse().getElementsByClass(meter.TimeSignature)):
                    e.activeSite.remove(e)
                mm.insert(0, meter.TimeSignature(f"{sig[0]}/{sig[1]}"))
            parts[si].append(mm)
        prev_sig = sig or prev_sig
    for p in parts:
        sc.insert(0, p)
    sc.insert(0, layout_group(parts))
    try:
        sc.write("musicxml", fp=path)
    except Exception:  # music21 re-notation trips over OMR voice ids: export as read
        sc.splitAtDurations(recurse=True)
        sc.write("musicxml", fp=path, makeNotation=False)


def layout_group(parts):
    from music21 import layout
    return layout.StaffGroup(parts, name="Piano", symbol="brace", barTogether=True)
