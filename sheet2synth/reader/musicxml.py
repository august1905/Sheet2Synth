"""Write a solved system (model.SystemResult) as MusicXML shaped like
Audiveris's output: one part, <staves>N</staves>, one <divisions> for the
file (the LCM that holds every duration exactly, tuplets included), voices
numbered per staff (staff 1: 1-4, staff 2: 5-8), backup/forward between
voices, default-x on every note and rest (tenths of an interline from the
measure's left barline), SOUNDING pitches (ottava applied to the octave)."""
from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from fractions import Fraction as F

from .model import TYPE_DUR

CLEF_SIGNS = {"G": ("G", 2), "F": ("F", 4), "C": ("C", 3)}


def _el(parent, tag, text=None, **attrib):
    e = ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrib.items()})
    if text is not None:
        e.text = str(text)
    return e


def _lcm(a, b):
    return a * b // math.gcd(a, b)


def divisions(res):
    """LCM of the denominators of every onset and duration (quarters)."""
    D = 1
    for m in res.measures:
        vals = [m.length or F(0)]
        for e in m.events:
            if e.onset is not None:
                vals.append(F(e.onset))
            if e.dur is not None:
                vals.append(F(e.dur))
        for v in vals:
            D = _lcm(D, F(v).denominator)
    return max(1, D)


def _clef(attrs, number, clef):
    sign, line, octv = clef
    c = _el(attrs, "clef", number=number)
    _el(c, "sign", sign)
    _el(c, "line", line)
    if octv:
        _el(c, "clef-octave-change", octv)


def _time(attrs, time, symbol=None):
    t = _el(attrs, "time", **({"symbol": symbol} if symbol else {}))
    _el(t, "beats", time[0])
    _el(t, "beat-type", time[1])


def _tenths(x, x0, il):
    return round((x - x0) / il * 10.0, 1)


def _note_type(e):
    if e.cand is not None:
        return e.cand.type, e.cand.dots
    return "quarter", 0


def _write_event(m_el, e, D, x0, il, voice, chord_written=None):
    """<note> elements of one event (a chord writes one per head)."""
    typ, dots = _note_type(e)
    dur = int(F(e.dur or 0) * D) if not e.grace else None
    notes = e.notes if e.kind == "chord" else [None]
    if e.kind == "chord":
        notes = sorted(e.notes, key=lambda n: (n.octave * 7 + "CDEFGAB".index(n.step)))
    dx = _tenths(e.x_left, x0, il)
    for k, n in enumerate(notes):
        ne = _el(m_el, "note", default_x=f"{dx:g}")
        if e.grace:
            _el(ne, "grace", **({"slash": "yes"} if e.grace_slash else {}))
        if k > 0:
            _el(ne, "chord")
        if n is None:
            if e.measure_rest:
                _el(ne, "rest", measure="yes")
            else:
                _el(ne, "rest")
        else:
            p = _el(ne, "pitch")
            _el(p, "step", n.step)
            if n.alter:
                _el(p, "alter", n.alter)
            _el(p, "octave", n.octave)
        if not e.grace:
            _el(ne, "duration", dur)
        if n is not None:
            if n.tie_stop:
                _el(ne, "tie", type="stop")
            if n.tie_start:
                _el(ne, "tie", type="start")
        _el(ne, "voice", voice)
        if not e.measure_rest:
            _el(ne, "type", typ)
            for _ in range(dots):
                _el(ne, "dot")
        if n is not None and n.acc:
            _el(ne, "accidental", n.acc)
        if e.tuplet and not e.grace:
            tm = _el(ne, "time-modification")
            _el(tm, "actual-notes", e.tuplet[0])
            _el(tm, "normal-notes", e.tuplet[1])
        if n is not None and e.stem:
            _el(ne, "stem", e.stem)
        _el(ne, "staff", n.staff if n is not None else e.staff)
        if k == 0 or n is not None:
            for num, tag in e.beam_tags:
                _el(ne, "beam", tag, number=num)
        nots = []
        if n is not None and (n.tie_start or n.tie_stop):
            nots.append(("tied", n))
        if e.tuplet and e.tuplet_pos and k == 0:
            nots.append(("tuplet", None))
        if nots:
            ns = _el(ne, "notations")
            for kind, nn in nots:
                if kind == "tied":
                    if nn.tie_stop:
                        _el(ns, "tied", type="stop")
                    if nn.tie_start:
                        _el(ns, "tied", type="start")
                else:
                    _el(ns, "tuplet", type=e.tuplet_pos, bracket="no")


def _move(m_el, tag, d, voice=None, staff=None):
    e = _el(m_el, tag)
    _el(e, "duration", d)
    if tag == "forward" and voice is not None:
        _el(e, "voice", voice)
        if staff is not None:
            _el(e, "staff", staff)


def build(res, title=None, software="Sheet2Synth reader"):
    """ElementTree root of the MusicXML of a solved system."""
    D = divisions(res)
    il = res.interline or 20.0
    root = ET.Element("score-partwise", version="4.0")
    ident = _el(root, "identification")
    enc = _el(ident, "encoding")
    _el(enc, "software", software)
    if title:
        w = _el(root, "work")
        _el(w, "work-title", title)
    pl = _el(root, "part-list")
    sp = _el(pl, "score-part", id="P1")
    _el(sp, "part-name", "Piano")
    part = _el(root, "part", id="P1")
    clefs_now = list(res.clefs)
    tie_split = _tie_splits(res)
    for mi, m in enumerate(res.measures):
        attrs_m = {"number": mi + (0 if res.measures[0].pickup else 1)}
        if m.pickup:
            attrs_m["implicit"] = "yes"
        attrs_m["width"] = f"{_tenths(m.x1, m.x0, il):g}"
        m_el = _el(part, "measure", **attrs_m)
        x0 = m.x0
        # ---- attributes at the start of the measure
        attrs = None

        def A():
            nonlocal attrs
            if attrs is None:
                attrs = _el(m_el, "attributes")
            return attrs
        if mi == 0:
            _el(A(), "divisions", D)
            key = m.key if m.key is not None else res.key
            if key is not None:
                k = _el(A(), "key")
                _el(k, "fifths", key)
            tm = m.time or res.time
            if tm:
                _time(A(), tm, m.time_symbol or res.time_symbol)
            _el(A(), "staves", res.n_staves)
            for s in range(res.n_staves):
                c = clefs_now[s] if s < len(clefs_now) and clefs_now[s] else ("G", 2, 0) if s == 0 else ("F", 4, 0)
                _clef(A(), s + 1, c)
        else:
            if m.key is not None:
                k = _el(A(), "key")
                _el(k, "fifths", m.key)
            if m.time:
                _time(A(), m.time, m.time_symbol)
        # clef changes at the very start of the bar (before any of its notes)
        mid_clefs = []
        for (s, x, c) in m.clefs:
            first_x = min((e.x for e in m.events if e.staff == s), default=1e9)
            if x < first_x:
                if mi > 0 or True:
                    _clef(A(), s, c)
            else:
                mid_clefs.append((s, x, c))
        if m.tempo:
            d = _el(m_el, "direction", placement="above")
            dt = _el(d, "direction-type")
            mt = _el(dt, "metronome")
            _el(mt, "beat-unit", "quarter")
            _el(mt, "per-minute", f"{m.tempo:g}")
            _el(d, "sound", tempo=f"{m.tempo:g}")
        # ---- left barline (repeat start / ending start)
        if m.rep_start or (m.ending and m.ending[1]) or m.left_bar:
            bl = _el(m_el, "barline", location="left")
            style = m.left_bar or ("heavy-light" if m.rep_start else None)
            if style:
                _el(bl, "bar-style", style)
            if m.ending and m.ending[1]:
                _el(bl, "ending", number=m.ending[0], type="start")
            if m.rep_start:
                _el(bl, "repeat", direction="forward")
        # ---- voices
        voices = {}
        for e in _split_tied_chords(m.events, tie_split):
            voices.setdefault(e.voice, []).append(e)
        pos = 0
        for vi, v in enumerate(sorted(voices)):
            evs = sorted(voices[v], key=lambda e: (F(e.onset or 0), e.x))
            if vi > 0 and pos:
                _move(m_el, "backup", pos)
                pos = 0
            for e in evs:
                t = int(F(e.onset or 0) * D)
                if t > pos:
                    _move(m_el, "forward", t - pos, v, e.staff)
                elif t < pos:
                    _move(m_el, "backup", pos - t)
                pos = t
                for (s, x, c) in list(mid_clefs):
                    if s == e.staff and x < e.x:
                        a = _el(m_el, "attributes")
                        _clef(a, s, c)
                        mid_clefs.remove((s, x, c))
                for g in e.graces:
                    _write_event(m_el, g, D, x0, il, v)
                _write_event(m_el, e, D, x0, il, v)
                pos += int(F(e.dur or 0) * D)
        if mid_clefs:   # a clef after the last note of its staff (courtesy, before the barline)
            for (s, x, c) in mid_clefs:
                a = _el(m_el, "attributes")
                _clef(a, s, c)
        # ---- right barline
        if m.rep_end or (m.ending and m.ending[2] is not None) or m.right_bar not in (None, "regular"):
            bl = _el(m_el, "barline", location="right")
            style = m.right_bar if m.right_bar not in (None, "regular") else ("light-heavy" if m.rep_end else None)
            if style:
                _el(bl, "bar-style", style)
            if m.ending and m.ending[2] is not None:
                _el(bl, "ending", number=m.ending[0], type=m.ending[2])
            if m.rep_end:
                _el(bl, "repeat", direction="backward")
    return root


def _tie_splits(res):
    """Ids of the tied notes to write apart from their chords. Readers that
    join ties chord by chord (music21's stripTies; score.read_chunk joins
    note to note) join a chord tied whole to the same chord right, but lengthen the
    whole chord when one of its notes is tied to a single note and count a
    note twice when a chord is tied to a different chord. A tie that is not
    chord-to-same-chord is therefore written note to note."""
    ev_of = {}
    for m in res.measures:
        for e in m.events:
            if e.kind == "chord" and not e.grace:
                for n in e.notes:
                    ev_of[id(n)] = e
    split = set()
    for m in res.measures:
        for e in m.events:
            if e.kind != "chord" or e.grace:
                continue
            for n in e.notes:
                if not n.tie_start:
                    continue
                h = getattr(n, "gid", None)
                to = getattr(h, "tie_to", None)
                b = getattr(to, "note", None) if to is not None and not isinstance(to, str) else None
                B = ev_of.get(id(b)) if b is not None else None
                if B is None:
                    # tied out of the system: whole chords stay chords
                    if not all(x.tie_start for x in e.notes):
                        split.add(id(n))
                    continue
                partners = []
                for x in e.notes:
                    hx = getattr(x, "gid", None)
                    tx = getattr(hx, "tie_to", None)
                    partners.append(getattr(tx, "note", None) if tx is not None and not isinstance(tx, str) else None)
                whole = all(pn is not None and ev_of.get(id(pn)) is B for pn in partners) and                     len(B.notes) == len(e.notes) and all(x.tie_stop for x in B.notes)
                if not whole:
                    split.add(id(n))
                    split.add(id(b))
    for m in res.measures:
        for e in m.events:
            if e.kind == "chord" and not e.grace and len(e.notes) > 1:
                if any(n.tie_stop for n in e.notes) and not all(n.tie_stop for n in e.notes):
                    # tied in from the previous system into part of a chord
                    for n in e.notes:
                        if n.tie_stop and getattr(getattr(n, "gid", None), "tie_from", None) == "in":
                            split.add(id(n))
    return split


def _split_tied_chords(events, split):
    """Write the notes in `split` (see _tie_splits) as notes of their own,
    each in a voice of its own; onsets and durations are unchanged."""
    out, extra = [], 0
    for e in events:
        if e.kind != "chord" or e.grace or len(e.notes) < 2:
            out.append(e)
            continue
        apart = [n for n in e.notes if id(n) in split]
        if not apart:
            out.append(e)
            continue
        if len(apart) == len(e.notes):
            apart = apart[1:]
        rest = copy.copy(e)
        rest.notes = [n for n in e.notes if n not in apart]
        out.append(rest)
        for n in apart:
            extra += 1
            se = copy.copy(e)
            se.notes = [n]
            se.graces = []
            se.beam_tags = []
            se.tuplet_pos = None
            se.voice = 1000 + 100 * (e.staff or 0) + extra
            out.append(se)
    return out


def write(res, path, title=None):
    root = build(res, title)
    ET.indent(root)
    tree = ET.ElementTree(root)
    with open(path, "wb") as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(b'<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
                b'"http://www.musicxml.org/dtds/partwise.dtd">\n')
        tree.write(f, encoding="utf-8", xml_declaration=False)
    return path


def beam_tags(events):
    """MusicXML <beam> tags for the events of one beam group (in x order),
    from each event's beam count."""
    n = len(events)
    for i, e in enumerate(events):
        tags = []
        prev = events[i - 1].beams if i > 0 else 0
        nxt = events[i + 1].beams if i + 1 < n else 0
        for k in range(1, e.beams + 1):
            a, b = prev >= k, nxt >= k
            if a and b:
                tags.append((k, "continue"))
            elif b:
                tags.append((k, "begin"))
            elif a:
                tags.append((k, "end"))
            else:
                tags.append((k, "forward hook" if i + 1 < n and (i == 0 or prev < nxt) else "backward hook"))
        e.beam_tags = tags
