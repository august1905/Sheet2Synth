"""Check every bar the sheet reader (Audiveris) wrote against the meter, and
fix what doesn't add up at the source, before any timing:

* a chord timed after another voice's note it really sounds with is moved to
  the voice it completes (Gymnopédie: the left hand's chord on beat 2, drawn
  with a stem from the treble staff, was read after the melody's dotted half:
  5 beats in a 3/4 bar);
* a system whose bars still don't add up is read again with other settings:
  the image 1.5x larger (a faint staff or barline is found: Skating's 6 bars
  read as one 18-beat bar) and small-note detection on (a grace note isn't
  taken for a full note: Anomalie bar 22 read 7 beats long). Each bar that
  didn't add up is taken from the reading where it does, without losing notes;
* the grace notes Audiveris recognises (small chords) but leaves out of its
  MusicXML are put back as grace notes, before the note they lead into.

The first reading may also be the homemade reader's (<stem>.musicxml with
<stem>.reader.json beside it: its bars' x spans); the re-reads are then
Audiveris's (engine "both"), or there are none (engine "reader").
"""
import copy
import json
import os
import threading
import zipfile
import xml.etree.ElementTree as ET
from fractions import Fraction
from math import gcd

VARIANTS = (  # (name, image scale, Audiveris processing switches)
    ("up", 1.5, ()),
    ("upsm", 1.5, ("smallHeads", "smallBeams")),
    ("sm", 1.0, ("smallHeads", "smallBeams")),
)
ALTERS = {"FLAT": -1, "SHARP": 1, "NATURAL": 0, "DOUBLE_FLAT": -2, "DOUBLE_SHARP": 2}
STEPS = "CDEFGAB"
SHARP_ORDER, FLAT_ORDER = "FCGDAEB", "BEADGCF"


# ---------------------------------------------------------------- MusicXML
def load(path):
    """Root element of a .mxl / .musicxml file, or None."""
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                name = None
                try:
                    for el in ET.fromstring(z.read("META-INF/container.xml")).iter():
                        if el.tag.endswith("rootfile"):
                            name = el.get("full-path")
                            break
                except (KeyError, ET.ParseError):
                    pass
                name = name or next(n for n in z.namelist()
                                    if n.endswith(".xml") and not n.startswith("META-INF"))
                return ET.fromstring(z.read(name))
        return ET.parse(path).getroot()
    except Exception:
        return None


def save(root, path):
    ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)


def _int(text):
    try:
        return int(round(float(text)))
    except (TypeError, ValueError):
        return 0


def _dur(el):
    return _int(el.findtext("duration"))


def _el(tag, text=None, **attrib):
    e = ET.Element(tag, attrib)
    if text is not None:
        e.text = str(text)
    return e


def _move(tag, d, voice=None):
    e = _el(tag)
    e.append(_el("duration", d))
    if voice is not None and tag == "forward":
        e.append(_el("voice", voice))
    return e


def part_measures(root):
    """[(part, [measure], [divisions in effect in each measure])]"""
    out = []
    for p in root.findall("part"):
        ms, divs, d = p.findall("measure"), [], 1
        for m in ms:
            for a in m.findall("attributes"):
                if a.findtext("divisions"):
                    d = max(1, _int(a.findtext("divisions")))
            divs.append(d)
        out.append((p, ms, divs))
    return out


def events(measure):
    """The notes of a measure as events in time (divisions): a note with its
    chord tones, or a rest. Grace notes take no time."""
    cur, evs, last = 0, [], None
    for el in list(measure):
        if el.tag == "note":
            if el.find("chord") is not None and last is not None:
                last["notes"].append(el)
                x = el.get("default-x")
                if x and (last["x"] is None or float(x) < last["x"]):
                    last["x"] = float(x)
                continue
            grace = el.find("grace") is not None
            x = el.get("default-x")
            ev = {"start": cur, "dur": 0 if grace else _dur(el), "voice": el.findtext("voice") or "1",
                  "staff": el.findtext("staff") or "1", "notes": [el], "grace": grace,
                  "rest": el.find("rest") is not None, "x": float(x) if x else None}
            evs.append(ev)
            last = ev
            cur += ev["dur"]
        elif el.tag in ("backup", "forward"):
            cur += _dur(el) * (-1 if el.tag == "backup" else 1)
            last = None
    return evs


def bar_stats(root):
    """Per measure index (all parts): how far each voice reaches (quarters),
    the bar's length (the furthest voice) and its number of notes."""
    pm = part_measures(root)
    out = []
    for i in range(max((len(ms) for _, ms, _ in pm), default=0)):
        fills, notes, main = {}, 0, 0
        for pi, (_, ms, divs) in enumerate(pm):
            if i >= len(ms):
                continue
            for ev in events(ms[i]):
                k = (pi, ev["voice"])
                fills[k] = max(fills.get(k, Fraction(0)), Fraction(ev["start"] + ev["dur"], divs[i]))
                if not ev["rest"]:
                    notes += len(ev["notes"])
                    main += 0 if ev["grace"] else len(ev["notes"])
        out.append({"fills": fills, "notes": notes, "main": main,
                    "len": max(fills.values(), default=Fraction(0))})
    return out


def xt_errors(evs):
    """Notes printed in one column sound together, a note printed further right
    never sounds earlier, and notes two staff spaces apart don't sound at once
    (a head pushed aside in a chord moves ~1.2): the number of note pairs of a
    bar that break this (default-x, tenths of a staff space). A reading that
    "adds up" by breaking it is wrong."""
    pts = sorted((e["x"], e["start"]) for e in evs
                 if e["x"] is not None and not e["grace"] and not e["rest"])
    bad = 0
    for i in range(len(pts)):
        x1, t1 = pts[i]
        for x2, t2 in pts[i + 1:]:
            if (x2 - x1 <= 3 and t1 != t2) or (x2 - x1 >= 10 and t2 < t1) or (x2 - x1 >= 20 and t2 == t1):
                bad += 1
    return bad


def bar_errors(root, i):
    """xt_errors of measure i, each part on its own (its divisions)."""
    bad = 0
    for _, ms, divs in part_measures(root):
        if i < len(ms):
            bad += xt_errors(events(ms[i]))
    return bad


def _frac(L):
    return Fraction(L).limit_denominator(96)


def len_at(L, i):
    """The length bar i should fill: L is one length (quarters) for the whole
    system, or one per bar (a bar past the list: the list's most common)."""
    if isinstance(L, (list, tuple)):
        if 0 <= i < len(L):
            return L[i]
        return max(set(L), key=L.count) if L else None
    return L


def _common(L):
    return len_at(L, -1) if isinstance(L, (list, tuple)) else L


def fits(stat, L):
    return L is not None and stat["len"] == _frac(L)


def complete(root, i, L):
    """Every staff with notes in bar i has a voice running from the downbeat
    to the barline without a gap (a dotted note read without its dot, or a
    voice that stops early, leaves none)."""
    for _, ms, divs in part_measures(root):
        if i < len(ms) and not _complete(events(ms[i]), _frac(L) * divs[i]):
            return False
    return True


def _complete(evs, Ld):
    evs = [e for e in evs if not e["grace"]]
    for st in {e["staff"] for e in evs if not e["rest"]}:
        ok = False
        for v in {e["voice"] for e in evs if e["staff"] == st}:
            pos = 0
            for e in sorted((e for e in evs if e["voice"] == v), key=lambda e: e["start"]):
                if e["start"] > pos:
                    break
                pos = max(pos, e["start"] + e["dur"])
            else:
                ok = ok or pos == Ld
        if not ok:
            return False
    return True


def bar_ok(root, i, stat, L):
    """Bar i adds up to L, each staff has a complete voice, and its notes keep
    their columns."""
    return fits(stat, L) and complete(root, i, L) and bar_errors(root, i) == 0


# ---------------------------------------------------------------- rewriting a measure
def _leading(m):
    """Elements before the first note/backup/forward."""
    out = []
    for el in m:
        if el.tag in ("note", "backup", "forward"):
            break
        out.append(el)
    return out


def rebuild(m, evs):
    """Write a measure's notes again from `evs` (their start and voice may have
    changed), voice by voice. Directions and chord symbols keep their time."""
    head, tail, anchored = [], [], []
    cur, seen = 0, False
    for el in list(m):
        if el.tag == "note":
            seen = True
            if el.find("chord") is None and el.find("grace") is None:
                cur += _dur(el)
        elif el.tag == "backup":
            cur -= _dur(el)
        elif el.tag == "forward":
            cur += _dur(el)
        elif el.tag == "barline":
            (head if el.get("location") == "left" else tail).append(el)
        elif el.tag in ("attributes", "print") and not seen:
            head.append(el)
        else:
            anchored.append((cur, el))
        m.remove(el)
    for el in head:
        m.append(el)
    order = []
    for ev in evs:
        if ev["voice"] not in order:
            order.append(ev["voice"])
    pos = 0
    for v in order:
        if pos:
            m.append(_move("backup", pos))
            pos = 0
        for ev in sorted((e for e in evs if e["voice"] == v), key=lambda e: (e["start"], not e["grace"])):
            if ev["start"] > pos:
                m.append(_move("forward", ev["start"] - pos, v))
            elif ev["start"] < pos:
                m.append(_move("backup", pos - ev["start"]))
            pos = ev["start"]
            for n in ev["notes"]:
                vv = n.find("voice")
                if vv is not None:
                    vv.text = v
                m.append(n)
            pos += ev["dur"]
    if anchored:
        if pos:
            m.append(_move("backup", pos))
        for t, el in anchored:
            if t and el.tag in ("harmony", "direction"):
                off = el.find("offset")
                if off is None:
                    off = _el("offset", 0)
                    el.append(off)
                off.text = str(_int(off.text) + t)
                m.append(el)
            elif t > 0:
                m.extend([_move("forward", t), el, _move("backup", t)])
            else:
                m.append(el)
    for el in tail:
        m.append(el)


# ---------------------------------------------------------------- voices
def fix_voices(root, lengths):
    """A voice running past the end of its bar whose last notes, moved to
    another voice of the bar that ends early (or one of their own), make the
    bar fill exactly (keeping the notes in left-to-right order): Audiveris put
    those notes in the wrong voice. Whole-bar rests get the bar's length.
    lengths[i]: the bar's length in quarters (None: unknown). Returns the
    measure indexes fixed."""
    fixed = []
    for p, ms, divs in part_measures(root):
        for i, m in enumerate(ms):
            L = lengths[i] if i < len(lengths) else None
            if not L:
                continue
            Ld = _frac(L) * divs[i]
            if Ld.denominator != 1:
                continue
            evs = events(m)
            rests = _fit_measure_rests(evs, int(Ld))
            if _fix_measure_voices(evs, int(Ld)) or rests:
                rebuild(m, evs)
                fixed.append(i)
    return sorted(set(fixed))


def _fit_measure_rests(evs, Ld):
    """A whole-bar rest lasts the bar. Audiveris gives it the length it found
    for the bar, too long when another voice overran (Gymnopédie No. 1: 5
    beats in 3/4, from a chord in the wrong voice)."""
    changed = False
    for ev in evs:
        r = ev["notes"][0].find("rest")
        if ev["rest"] and r is not None and r.get("measure") == "yes" and ev["start"] == 0 and ev["dur"] != Ld:
            ev["dur"] = Ld
            ev["notes"][0].find("duration").text = str(Ld)
            changed = True
    return changed


def _staves(evs):
    return {n.findtext("staff") or "1" for e in evs for n in e["notes"]}


def _new_voice(evs, staff):
    used, k = {e["voice"] for e in evs}, 5 if staff == "2" else 1
    while str(k) in used:
        k += 1
    return str(k)


def _fix_measure_voices(evs, Ld):
    """Moves, in order of preference: the tail of an overfull voice into a
    voice of the bar that ends early, so both fill the bar; or, when the tail
    is on a staff the rest of its voice isn't (a chord drawn across the staves
    whose beat-2 rest wasn't read: Gymnopédie No. 1), into a voice of its own
    that ends at the barline. Never if a note would leave its column."""
    changed = False
    err0 = xt_errors(evs)
    for _ in range(4):   # one move at a time, a few at most
        by = {}
        for ev in evs:
            by.setdefault(ev["voice"], []).append(ev)
        end = {v: max(e["start"] + e["dur"] for e in es) for v, es in by.items()}
        if max(end.values(), default=0) <= Ld:
            break
        move = None
        tails = []
        for v, es in by.items():
            if end[v] <= Ld:
                continue
            main = sorted((e for e in es if not e["grace"]), key=lambda e: e["start"])
            for k in range(len(main) - 1, 0, -1):
                tail, t0 = main[k:], main[k]["start"]
                if max(e["start"] + e["dur"] for e in main[:k]) > Ld or all(e["rest"] for e in tail):
                    continue
                tails.append((v, main[:k], tail, t0, end[v] - t0))

        def trial_ok(v, t0, shift):
            trial = [dict(e, start=e["start"] + shift) if e["voice"] == v and e["start"] >= t0
                     else e for e in evs]
            return xt_errors(trial) <= err0   # no note put out of its column

        for v, head, tail, t0, span in tails:
            for w, ws in by.items():
                if w == v or end[w] >= t0 or end[w] + span != Ld:
                    continue
                xs = [e["x"] for e in ws if e["x"] is not None]
                if tail[0]["x"] is not None and xs and max(xs) >= tail[0]["x"]:
                    continue
                if trial_ok(v, t0, end[w] - t0):
                    move = (v, w, t0, end[w] - t0)
                    break
            if move:
                break
        if not move:
            for v, head, tail, t0, span in tails:
                start = Ld - span
                if 0 < start < t0 and _staves(tail) - _staves(head) and trial_ok(v, t0, start - t0):
                    move = (v, _new_voice(evs, sorted(_staves(tail))[-1]), t0, start - t0)
                    break
        if not move:
            break
        v, w, t0, shift = move
        for e in evs:
            if e["voice"] == v and e["start"] >= t0:
                e["start"] += shift
                e["voice"] = w
        changed = True
    return changed


# ---------------------------------------------------------------- false barlines
def _cursor_end(m):
    cur = 0
    for el in m:
        if el.tag == "note":
            if el.find("chord") is None and el.find("grace") is None:
                cur += _dur(el)
        elif el.tag == "backup":
            cur -= _dur(el)
        elif el.tag == "forward":
            cur += _dur(el)
    return cur


def _real_barline(m1, m2):
    """A repeat, an ending or a double bar between the two: a barline for sure."""
    for m, loc in ((m1, "right"), (m2, "left")):
        for b in m.findall("barline"):
            if (b.get("location", "right") == loc
                    and (b.find("repeat") is not None or b.find("ending") is not None
                         or (b.findtext("bar-style") or "regular") != "regular")):
                return True
    return False


def _joined(m1, m2, d):
    """A copy of m1 with m2's notes and directions after it, m2 starting at
    time d (divisions); m2's voices renumbered where they would overlap m1's."""
    a, b = copy.deepcopy(m1), copy.deepcopy(m2)
    for bl in a.findall("barline"):
        if bl.get("location", "right") == "right":
            a.remove(bl)
    for bl in b.findall("barline"):
        if bl.get("location") == "left":
            b.remove(bl)
    ea, eb = events(a), events(b)
    w = _int(m1.get("width")) or max((e["x"] or 0 for e in ea), default=0) + 20
    end_a = {}
    for e in ea:
        end_a[e["voice"]] = max(end_a.get(e["voice"], 0), e["start"] + e["dur"])
    ren, used = {}, {e["voice"] for e in ea + eb}
    for v in sorted({e["voice"] for e in eb}):
        if end_a.get(v, 0) > d:
            st = sorted(_staves([e for e in eb if e["voice"] == v]))[-1]
            nv = _new_voice([{"voice": u} for u in used], st)
            ren[v] = nv
            used.add(nv)
    for n in b.iter("note"):
        x = n.get("default-x")
        if x is not None:
            n.set("default-x", str(float(x) + w))
        vv = n.find("voice")
        if vv is not None and vv.text in ren:
            vv.text = ren[vv.text]
    for f in b.findall("forward"):
        vv = f.find("voice")
        if vv is not None and vv.text in ren:
            vv.text = ren[vv.text]
    pos = _cursor_end(a)
    if pos:
        a.append(_move("backup", pos))
    if d:
        a.append(_move("forward", d))
    for el in list(b):
        a.append(el)
    rebuild(a, events(a))
    a.set("width", str(w + _int(m2.get("width"))))
    return a


def merge_split(root, L, protect=()):
    """Two neighbouring bars of a system, neither of which adds up, that add
    up as one bar with every staff complete and every note in its column:
    Audiveris split the bar at a line that isn't a barline. Regression
    (Gymnopédie No. 1: the video's playback cursor, read as a barline after
    beat 1, left the bass and the melody's first note in one bar and the
    chord and the rest of the melody in the next). Returns, in order, the
    index i of each bar that took in bar i + 1 (numbering at that moment).
    L: one length, or one per bar (a list: only two bars that should have
    the same length are joined, and the list loses the second's entry).
    protect: bar indexes never merged (negative: from the end)."""
    merged = []
    i = 0
    while True:
        pm = part_measures(root)
        n = max((len(ms) for _, ms, _ in pm), default=0)
        if i >= n - 1:
            break
        prot = {k if k >= 0 else n + k for k in protect}
        st = bar_stats(root)
        joined = None
        Li, Lj = len_at(L, i), len_at(L, i + 1)
        if (i not in prot and i + 1 not in prot and st[i]["notes"] and st[i + 1]["notes"]
                and Li is not None and Lj is not None and abs(Li - Lj) < 1e-6
                and not bar_ok(root, i, st[i], Li) and not bar_ok(root, i + 1, st[i + 1], Lj)):
            joined = _try_join(pm, i, Li)
        if joined:
            for (p, ms, _), a in zip(pm, joined):
                ms[i][:] = list(a)
                ms[i].set("width", a.get("width"))
                p.remove(ms[i + 1])
            merged.append(i)
            if isinstance(L, list) and i + 1 < len(L):
                del L[i + 1]
        i += 1
    return merged


def _try_join(pm, i, L):
    """The joined measures of every part, or None if no join adds up."""
    if any(len(ms) <= i + 1 for _, ms, _ in pm):
        return None
    for _, ms, divs in pm:
        if divs[i] != divs[i + 1] or _real_barline(ms[i], ms[i + 1]) or any(
                el.tag in ("attributes", "print") for el in _leading(ms[i + 1])):
            return None
    _, ms0, divs0 = pm[0]
    Ld = _frac(L) * divs0[i]
    if Ld.denominator != 1:
        return None
    Ld = int(Ld)
    e1, e2 = events(ms0[i]), events(ms0[i + 1])
    len2 = max((e["start"] + e["dur"] for e in e2), default=0)
    ends = {e["start"] + e["dur"] for e in e1 if not e["grace"]}
    for d in sorted({Ld - len2} | {t for t in ends if 0 < t < Ld}):
        if d <= 0 or d + len2 > Ld:
            continue
        out = []
        for _, ms, divs in pm:   # each part in its own divisions
            dp, Lp = Fraction(d * divs[i], divs0[i]), _frac(L) * divs[i]
            if dp.denominator != 1 or Lp.denominator != 1:
                break
            a = _joined(ms[i], ms[i + 1], int(dp))
            evs = events(a)
            if (max((e["start"] + e["dur"] for e in evs), default=0) != Lp
                    or not _complete(evs, Lp) or xt_errors(evs)):
                break
            out.append(a)
        else:
            return out
    return None


# ---------------------------------------------------------------- splicing readings
def _lcm(a, b):
    return a * b // gcd(a, b)


def _scale(m, f):
    if f == 1:
        return
    for el in m.iter():
        if el.tag in ("duration", "offset") and el.text:
            el.text = str(_int(el.text) * f)


def _normalize(root, D):
    """Express every duration of the reading in divisions D."""
    for p, ms, divs in part_measures(root):
        for m, d in zip(ms, divs):
            _scale(m, D // d)
            for a in m.findall("attributes"):
                dv = a.find("divisions")
                if dv is not None:
                    dv.text = str(D)


def splice(base, bi, alt, ai):
    """Measure bi of every part of `base` becomes measure ai of `alt` (same
    parts). Durations are brought to common divisions."""
    pb, pa = part_measures(base), part_measures(alt)
    D = 1
    for _, _, divs in pb:
        for d in divs:
            D = _lcm(D, d)
    for _, _, divs in pa:
        D = _lcm(D, divs[ai])
    _normalize(base, D)
    for (p, ms, _), (_, mas, das) in zip(pb, pa):
        mb, new = ms[bi], copy.deepcopy(mas[ai])
        _scale(new, D // das[ai])
        lead_b = [el for el in _leading(mb) if el.tag in ("attributes", "print")]
        lead_a = {id(el) for el in _leading(new) if el.tag in ("attributes", "print")}
        kids = [el for el in new if id(el) not in lead_a]
        for a in (el for el in kids if el.tag == "attributes"):
            for dv in a.findall("divisions"):
                a.remove(dv)
        for el in list(mb):
            mb.remove(el)
        for el in lead_b + kids:
            mb.append(el)


# ---------------------------------------------------------------- Audiveris book (.omr)
def omr_book(path, scale=1.0):
    """What Audiveris's project file says beyond its MusicXML, in the original
    image's pixels: each system's bars (x span, time slots) and the small
    chords (grace notes) it found."""
    try:
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.startswith("sheet#") and n.endswith(".xml"))
            root = ET.fromstring(z.read(name))
    except Exception:
        return None
    il = root.find("scale/interline")
    interline = float(il.get("main")) / scale if il is not None else 20.0
    systems, staff_of = [], {}
    for page in root.findall("page"):
        for sy in page.findall("system"):
            bars = []
            for st in sy.findall("stack"):
                left, right = float(st.get("left")) / scale, float(st.get("right")) / scale
                slots = [(left + float(s.get("x-offset")) / scale, Fraction(s.get("time-offset")) * 4)
                         for s in st.findall("slot")]
                bars.append({"left": left, "right": right, "slots": slots})
            for pi, part in enumerate(sy.findall("part")):
                for si, staff in enumerate(part.findall("staff")):
                    staff_of[staff.get("id")] = (len(systems), pi, si + 1)
            systems.append({"bars": bars, "small": []})
    inters = {}
    for el in root.iter():
        if el.get("id") and el.tag in ("head", "small-chord", "alter"):
            inters[el.get("id")] = el
    heads_of, alter_of = {}, {}
    for r in root.iter("relation"):
        kind = r[0].tag if len(r) else ""
        src, tgt = r.get("source"), r.get("target")
        if kind == "containment":
            heads_of.setdefault(src, []).append(tgt)
        elif kind == "alter-head":
            alter_of[tgt] = src
    for cid, ch in inters.items():
        if ch.tag != "small-chord" or float(ch.get("ctx-grade") or ch.get("grade") or 0) < 0.6:
            continue
        heads = []
        for hid in heads_of.get(cid, []):
            h = inters.get(hid)
            if h is None or h.tag != "head" or float(h.get("grade") or 0) < 0.5:
                continue
            b = h.find("bounds")
            a = inters.get(alter_of.get(hid))
            heads.append({"pitch": int(h.get("pitch")), "staff": h.get("staff"),
                          "x": (float(b.get("x")) + float(b.get("w")) / 2) / scale,
                          "alter": ALTERS.get(a.get("shape")) if a is not None else None})
        if not heads or heads[0]["staff"] not in staff_of:
            continue
        sy, pi, st = staff_of[heads[0]["staff"]]
        systems[sy]["small"].append({"x": min(h["x"] for h in heads), "part": pi, "staff": st,
                                     "heads": [h for h in heads if h["staff"] == heads[0]["staff"]]})
    return {"interline": interline, "systems": systems}


def reader_book(path):
    """The book of a homemade-reader reading (its <stem>.reader.json): one
    system, each bar's x span in the image's pixels; no small chords (the
    reader writes grace notes into its MusicXML itself)."""
    try:
        with open(path, encoding="utf-8") as f:
            j = json.load(f)
        bars = [{"left": float(m["x0"]), "right": float(m["x1"]), "slots": []} for m in j["measures"]]
    except Exception:   # noqa: BLE001
        return None
    return {"interline": float(j.get("interline") or 20.0), "systems": [{"bars": bars, "small": []}]}


def book_of(mxl, scale=1.0):
    """The book (bar spans, small chords) of a reading: the reader's
    .reader.json, else Audiveris's .omr project beside the MusicXML."""
    stem = os.path.splitext(mxl)[0]
    if os.path.exists(stem + ".reader.json"):
        return reader_book(stem + ".reader.json")
    return omr_book(stem + ".omr", scale)


def bar_spans(book):
    """[(system index, left, right)] for the MusicXML measures, in order."""
    if not book:
        return None
    return [(si, b["left"], b["right"]) for si, sy in enumerate(book["systems"]) for b in sy["bars"]]


# ---------------------------------------------------------------- grace notes
def _middle_line(sign, line, octave_change=0):
    """Diatonic index (C0 = 0) of a clef's middle staff line."""
    ref = {"G": 7 * 4 + 4, "F": 7 * 3 + 3, "C": 7 * 4 + 0}.get(sign, 7 * 4 + 4)
    return ref + 2 * (3 - line) + 7 * octave_change


def _clefs_keys(ms):
    """(clef per staff, key fifths) in effect in each measure of a part."""
    clefs, fifths, out = {"1": ("G", 2, 0), "2": ("F", 4, 0)}, 0, []
    for m in ms:
        for a in m.findall("attributes"):
            for c in a.findall("clef"):
                clefs[c.get("number") or "1"] = (c.findtext("sign") or "G", _int(c.findtext("line") or 2),
                                                 _int(c.findtext("clef-octave-change") or 0))
            k = a.find("key")
            if k is not None and k.findtext("fifths") is not None:
                fifths = _int(k.findtext("fifths"))
        out.append((dict(clefs), fifths))
    return out


def _key_alter(step, fifths):
    if fifths > 0 and step in SHARP_ORDER[:fifths]:
        return 1
    if fifths < 0 and step in FLAT_ORDER[:-fifths]:
        return -1
    return 0


def add_graces(root, book, bars):
    """Put the small chords of `book` that lie in the given bars back into the
    MusicXML as grace notes, before the note they lead into. bars: [(xml
    measure index, (system, left, right))]. Returns the number added."""
    pm = part_measures(root)
    ck = [_clefs_keys(ms) for _, ms, _ in pm]
    added = 0
    il = book["interline"]
    for mi, (si, left, right) in bars:
        sy = book["systems"][si]
        bar = next((b for b in sy["bars"] if abs(b["left"] - left) < 1 and abs(b["right"] - right) < 1), None)
        if bar is None:
            continue
        scs, seen = [], []
        for sc in sorted(sy["small"], key=lambda s: s["x"]):
            if not left <= sc["x"] < right or sc["part"] >= len(pm):
                continue
            heads = []
            for h in sc["heads"]:   # Audiveris may hold one small head in two chords
                key = (sc["part"], sc["staff"], h["pitch"])
                if not any(k == key and abs(x - h["x"]) < 0.5 * il for k, x in seen):
                    seen.append((key, h["x"]))
                    heads.append(h)
            if heads:
                scs.append(dict(sc, heads=heads))
        target = {}
        for k in range(len(scs) - 1, -1, -1):   # a grace leads into the next grace, or the next note
            sc = scs[k]
            slot = next((s for s in bar["slots"] if s[0] > sc["x"] + 0.3 * il), None)
            nxt = next((o for o in scs[k + 1:] if (o["part"], o["staff"]) == (sc["part"], sc["staff"])
                        and o["x"] > sc["x"] + 0.3 * il), None)
            if nxt is not None and (slot is None or nxt["x"] < slot[0]) and nxt["x"] - sc["x"] <= 3 * il:
                if k + 1 + scs[k + 1:].index(nxt) in target:
                    target[k] = target[k + 1 + scs[k + 1:].index(nxt)]
            elif slot is not None and slot[0] - sc["x"] <= 4 * il:
                target[k] = slot[1]
        for k, sc in enumerate(scs):   # left to right: each goes just before its note
            if k not in target:
                continue
            p, ms, divs = pm[sc["part"]]
            if mi >= len(ms):
                continue
            m, t = ms[mi], target[k] * divs[mi]
            if t.denominator != 1:
                continue
            evs = events(m)
            main = next((e for e in evs if e["start"] == t and not e["rest"] and not e["grace"]
                         and e["staff"] == str(sc["staff"])), None)
            if main is None:
                continue
            have = {(n.findtext("pitch/step"), n.findtext("pitch/octave")) for e in evs
                    if e["grace"] and e["start"] == t and e["staff"] == str(sc["staff"]) for n in e["notes"]}
            clefs, fifths = ck[sc["part"]][mi]
            sign, line, octv = clefs.get(str(sc["staff"]), ("G", 2, 0))
            mid = _middle_line(sign, line, octv)
            notes = []
            for h in sorted(sc["heads"], key=lambda h: -h["pitch"]):   # lowest first
                idx = mid - h["pitch"]
                step, octave = STEPS[idx % 7], idx // 7
                alter = h["alter"]
                if alter is None:   # an accidental earlier in the bar, else the key
                    prev = [n for e in evs if e["start"] < t and e["staff"] == str(sc["staff"])
                            for n in e["notes"] if n.findtext("pitch/step") == step
                            and n.findtext("pitch/octave") == str(octave)]
                    alter = _int(prev[-1].findtext("pitch/alter") or 0) if prev else _key_alter(step, fifths)
                if (step, str(octave)) in have:   # Audiveris wrote this one itself
                    continue
                n = _el("note")
                n.append(_el("grace", slash="no"))
                if notes:
                    n.append(_el("chord"))
                pt = _el("pitch")
                pt.append(_el("step", step))
                if alter:
                    pt.append(_el("alter", alter))
                pt.append(_el("octave", octave))
                n.append(pt)
                n.append(_el("voice", main["voice"]))
                n.append(_el("type", "eighth"))
                n.append(_el("staff", sc["staff"]))
                notes.append(n)
            if not notes:
                continue
            notes[0].remove(notes[0].find("chord")) if notes[0].find("chord") is not None else None
            at = list(m).index(main["notes"][0])
            for j, n in enumerate(notes):
                m.insert(at + j, n)
            added += 1
    return added


# ---------------------------------------------------------------- choosing readings
def small_heads(book, span):
    """Small note heads (grace notes) Audiveris found in a bar, written or not."""
    if not book or not span:
        return 0
    si, left, right = span
    xs = []
    for sc in book["systems"][si]["small"] if si < len(book["systems"]) else []:
        for h in sc["heads"]:
            if left <= h["x"] < right and not any(abs(h["x"] - x) < 0.5 * book["interline"] and p == h["pitch"]
                                                  for x, p in xs):
                xs.append((h["x"], h["pitch"]))
    return len(xs)


def _notes(reading, stat, j):
    """Notes of bar j, with the grace notes a small-head reading found but didn't write."""
    n = stat["notes"]
    if reading.get("small") and reading.get("spans") and j < len(reading["spans"]):
        n = max(n, stat["main"] + small_heads(reading["book"], reading["spans"][j]))
    return n


def _layout(root):
    return tuple(len({n.findtext("staff") or "1" for n in p.iter("note")}) for p in root.findall("part"))


def _score(root, stats, L):
    """How much of a reading adds up: beats in bars that fill L exactly, less
    what overruns."""
    ok = sum(float(_frac(L)) for i, s in enumerate(stats) if bar_ok(root, i, s, L))
    over = sum(float(s["len"] - _frac(L)) for s in stats if s["len"] > _frac(L))
    return ok - 0.5 * over


def choose(readings, L, protect=()):
    """readings: [{"name", "root", "spans", "small"}], the default first.
    Returns (root, report): the default reading with every bar that doesn't
    fill L replaced by the same bar (same barlines) from a reading where it
    does and holds at least 90% of its notes; or a whole other reading when
    the default's barlines are wrong (it adds up much better, nothing lost).
    protect: measure indexes of the default never replaced (a pickup bar)."""
    base = readings[0]
    stats = {id(r): bar_stats(r["root"]) for r in readings}
    n0 = sum(s["notes"] for s in stats[id(base)])
    best, report = base, []
    for r in readings[1:]:
        st = stats[id(r)]
        other = len(st) != len(stats[id(best)]) or _layout(r["root"]) != _layout(best["root"])
        errs = sum(bar_errors(r["root"], i) for i in range(len(st)))
        if (other and sum(s["notes"] for s in st) >= 0.9 * n0
                and errs <= sum(bar_errors(best["root"], i) for i in range(len(stats[id(best)])))
                and _score(r["root"], st, L) > _score(best["root"], stats[id(best)], L) + float(_frac(L)) - 1e-6):
            best = r
    if best is not base:
        report.append(f"whole system from the {best['name']} reading ({len(stats[id(best)])} bars, "
                      f"was {len(stats[id(base)])})")
    root = copy.deepcopy(best["root"])
    spans = best["spans"]
    graces = []
    if best.get("small") and spans:
        graces = [(i, spans[i], best) for i in range(len(spans))]
    bst = bar_stats(root)
    il = min((r["book"]["interline"] for r in readings if r.get("book")), default=20.0)
    for i, s in enumerate(bst):
        if bar_ok(root, i, s, L) or (best is base and i in protect) or not spans or i >= len(spans):
            continue
        si, left, right = spans[i]
        cands = []
        for r in readings:
            if r is best or not r["spans"] or _layout(r["root"]) != _layout(root):
                continue
            for j, (sj, l2, r2) in enumerate(r["spans"]):
                if sj == si and abs(l2 - left) <= 0.75 * il and abs(r2 - right) <= 0.75 * il:
                    sj_stat = stats[id(r)][j] if j < len(stats[id(r)]) else None
                    if (sj_stat and _notes(r, sj_stat, j) >= 0.9 * s["notes"]
                            and bar_ok(r["root"], j, sj_stat, L)):
                        cands.append((_notes(r, sj_stat, j), -readings.index(r), r, j))
        if cands:
            _, _, r, j = max(cands, key=lambda c: (c[0], c[1]))
            why = (f"{float(s['len']):g} beats, not {float(_frac(L)):g}" if not fits(s, L)
                   else "a staff's voice stopped short" if not complete(root, i, L)
                   else "notes out of their columns")
            splice(root, i, r["root"], j)
            report.append(f"bar {i + 1} ({why}): taken from the {r['name']} reading")
            if r.get("small"):
                graces.append((i, r["spans"][j], r))
    n_gr = sum(add_graces(root, r["book"], [(i, span)]) for i, span, r in graces)
    if n_gr:
        report.append(f"{n_gr} grace note(s) restored")
    return root, report


# ---------------------------------------------------------------- the whole step
def _join_spans(spans, joins):
    """Bar spans after merge_split joined bar i with bar i + 1 (for each i)."""
    if spans is None:
        return None
    spans = list(spans)
    for i in joins:
        if i + 1 >= len(spans) or spans[i][0] != spans[i + 1][0]:
            return None
        spans[i:i + 2] = [(spans[i][0], spans[i][1], spans[i + 1][2])]
    return spans


def expected_lengths(root, L):
    """One length per bar of root (L: one length, or one per bar already)."""
    return [len_at(L, i) for i in range(len(bar_stats(root)))]


def improve(items, lengths, odir, run_omr, log=print, check=None, protect=None, progress=None,
            variants=VARIANTS, bad=None):
    """items: [(image path, mxl path)] of the systems; lengths: the bar length
    (quarters) each system should have, or a list with one per bar (a
    system with 3/8, 4/8 and 7/8 bars); run_omr(images, out_dir, scale,
    switches, done) -> {image: [mxl]} runs Audiveris, calling done(n, total)
    as it goes. Returns {image: fixed path} for the systems that changed, and
    writes omr/fixes.txt. progress(fraction, detail) during the re-reads.
    variants: the re-reads [(name, scale, switches)] (() = none: only the
    voice fix and the false-barline merge). bad: a dict to fill with {image:
    ([indices of the bars that still don't add up], renumbered)}, renumbered
    when the bars are no longer the first reading's (some joined, or another
    reading's barlines)."""
    out, report, todo, roots, prot, voiced, joins = {}, [], [], {}, {}, set(), {}
    lens = {}   # per system: its lengths, per bar of the first reading after its joins

    def bad_bars(root, img):
        st = bar_stats(root)
        L = lens[img]
        if isinstance(L, list) and len(st) != len(bar_stats(roots[img])):
            L = _common(L)   # another reading's barlines: the system's most common length
        return [i for i, s in enumerate(st) if s["notes"] > 0
                and i not in prot.get(img, ()) and not bar_ok(root, i, s, len_at(L, i))]

    def tidy(root, L, img):
        """The voice fix and the false-barline merge; returns (fixed, merged,
        the lengths per bar after the merge)."""
        L = expected_lengths(root, L)
        fixed = fix_voices(root, L)
        return fixed, merge_split(root, L, (protect or {}).get(img, ())), L

    for img, mxl in items:
        L = lengths.get(img)
        root = load(mxl) if mxl else None
        if root is None or not L:
            continue
        fixed, joins[img], lens[img] = tidy(root, L, img)
        n = len(bar_stats(root))
        prot[img] = {i if i >= 0 else n + i for i in (protect or {}).get(img, ())}
        roots[img] = root
        if fixed or joins[img]:
            voiced.add(img)
        if fixed:
            report.append(f"{os.path.basename(mxl)}: bar(s) {', '.join(str(i + 1) for i in fixed)}: "
                          "voices put right")
        if joins[img]:
            report.append(f"{os.path.basename(mxl)}: bar(s) {', '.join(str(i + 1) for i in joins[img])}: "
                          "joined with the next (a line read as a barline)")
        if bad_bars(root, img):
            todo.append(img)
        elif img in voiced:
            out[img] = root
    n_bad = sum(len(bad_bars(roots[img], img)) for img in todo)
    if todo and not variants:
        log(f"sheet check: {n_bad} bar(s) in {len(todo)} system(s) don't add up; "
            "left to the recording's timing")
        for img in todo:
            if img in voiced:
                out[img] = roots[img]
    elif todo:
        log(f"sheet check: {n_bad} bar(s) in {len(todo)} system(s) look misread; reading them again")
        alt, threads, done, lock = {}, [], {}, threading.Lock()
        detail = f"checking the sheet: reading {len(todo)} system(s) again"

        def tick(name):
            def f(n, total):
                with lock:
                    done[name] = n
                    frac = sum(done.values()) / (len(variants) * len(todo))
                if progress:
                    progress(frac, detail)
            return f

        def go(name, scale, switches):
            try:
                alt[name] = run_omr(todo, os.path.join(odir, "reread_" + name), scale, switches, tick(name))
            except Exception:   # a failed (or cancelled) re-read keeps the first reading
                pass

        if progress:
            progress(0.0, detail)

        for name, scale, switches in variants:
            t = threading.Thread(target=go, args=(name, scale, switches), daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        if check:
            check()
        for img in todo:
            mxl = dict(items)[img]
            L = _common(lengths[img])   # (the re-reads have their own barlines)
            rd = [{"name": "first", "root": roots[img], "book": book_of(mxl),
                   "small": False, "joins": joins[img]}]
            for name, scale, switches in variants:
                paths = (alt.get(name) or {}).get(img) or []
                r = load(paths[0]) if len(paths) == 1 else None
                if r is None:
                    continue
                rd.append({"name": name, "root": r, "small": bool(switches), "joins": tidy(r, L, img)[1],
                           "book": book_of(paths[0], scale)})
            for r in rd:
                r["spans"] = _join_spans(bar_spans(r["book"]), r["joins"])
                if r["spans"] is not None and len(r["spans"]) != len(bar_stats(r["root"])):
                    r["spans"] = None
            # (a bar that fills its own length, a 3/8 bar in 7/8, is kept)
            st0 = bar_stats(roots[img])
            own = {i for i, s in enumerate(st0) if bar_ok(roots[img], i, s, len_at(lens[img], i))}
            root, rep = choose(rd, L, set(prot.get(img, ())) | own)
            if rep or img in voiced:
                out[img] = root
            if rep:
                report.append(f"{os.path.basename(mxl)}: " + "; ".join(rep))
        left = sum(len(bad_bars(out.get(img, roots[img]), img)) for img in todo)
        log(f"sheet check: {n_bad - left} of {n_bad} fixed"
            + (f"; {left} left to the recording's timing" if left else ""))
    if bad is not None:
        for img in roots:
            fin = out.get(img, roots[img])
            bad[img] = (bad_bars(fin, img),
                        bool(joins[img]) or len(bar_stats(fin)) != len(bar_stats(roots[img])))
    paths = {}
    os.makedirs(odir, exist_ok=True)
    for img, root in out.items():
        stem = os.path.splitext(os.path.basename(dict(items)[img]))[0]
        p = os.path.join(odir, stem + ".fixed.musicxml")
        save(root, p)
        paths[img] = p
    if report:
        with open(os.path.join(odir, "fixes.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(report) + "\n")
    return paths
