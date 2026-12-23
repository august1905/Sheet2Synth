"""The sheet check: bars the sheet reader got wrong are found from its own
output and fixed at the source (voices, re-reads, grace notes)."""
import zipfile
import xml.etree.ElementTree as ET
from fractions import Fraction

from sheet2synth import omrfix, score


def _note(step, octave, dur, voice, staff, typ="quarter", x=None, chord=False, rest=False, alter=None, dot=False):
    xa = f' default-x="{x}"' if x is not None else ""
    pitch = "<rest/>" if rest else (f"<pitch><step>{step}</step>" + (f"<alter>{alter}</alter>" if alter else "")
                                    + f"<octave>{octave}</octave></pitch>")
    return (f"<note{xa}>{'<chord/>' if chord else ''}{pitch}<duration>{dur}</duration><voice>{voice}</voice>"
            f"<type>{typ}</type>{'<dot/>' if dot else ''}<staff>{staff}</staff></note>")


def _score(*measures, divisions=1, beats=3, fifths=2):
    attrs = (f"<attributes><divisions>{divisions}</divisions><key><fifths>{fifths}</fifths></key>"
             f"<time><beats>{beats}</beats><beat-type>4</beat-type></time><staves>2</staves>"
             "<clef number=\"1\"><sign>G</sign><line>2</line></clef>"
             "<clef number=\"2\"><sign>F</sign><line>4</line></clef></attributes>")
    body = "".join(f'<measure number="{i + 1}">{attrs if i == 0 else ""}{m}</measure>'
                   for i, m in enumerate(measures))
    return ET.fromstring(f'<score-partwise version="3.1"><part-list><score-part id="P1"/></part-list>'
                         f'<part id="P1">{body}</part></score-partwise>')


# Gymnopédie bar: melody A4 dotted half; the left hand's chord on beat 2 is drawn
# with a stem from the treble staff, so Audiveris puts it in voice 1, after the A4.
GYMNO = (_note("A", 4, 3, 1, 1, "half", x=40, dot=True)
         + _note("A", 3, 2, 1, 2, "half", x=160)
         + _note("C", 4, 2, 1, 1, "half", x=160, chord=True, alter=1)
         + _note("F", 4, 2, 1, 1, "half", x=160, chord=True, alter=1)
         + "<backup><duration>5</duration></backup>"
         + _note(None, None, 1, 5, 2, x=40, rest=True)
         + "<backup><duration>1</duration></backup>"
         + _note("D", 2, 3, 6, 2, "half", x=40, dot=True))


def test_a_chord_put_after_another_voices_note_moves_to_the_voice_it_completes():
    """Regression (Gymnopédie No. 1, 34 bars): 5 beats in a 3/4 bar."""
    root = _score(GYMNO)
    assert omrfix.bar_stats(root)[0]["len"] == 5
    assert omrfix.fix_voices(root, [3.0]) == [0]
    st = omrfix.bar_stats(root)[0]
    assert st["len"] == 3 and st["notes"] == 5
    chord = [e for e in omrfix.events(root.find("part/measure")) if len(e["notes"]) == 3][0]
    assert chord["start"] == 1 and chord["voice"] == "5"      # beat 2, after the quarter rest
    assert omrfix.bar_ok(root, 0, st, 3.0)
    # and music21 reads it that way
    data = score.read_chunk([_write(root)], 2)
    m = data["measures"][0]
    assert m["len"] == 3.0
    # the chord spans both staves; music21 files it under the bass staff
    assert sorted((o, d, ps) for st in m["staves"] for o, d, ps, g in st["events"]) == [
        (0.0, 3.0, [38]), (0.0, 3.0, [69]), (1.0, 2.0, [57, 61, 66])]


def _write(root, tmp=[0]):
    import os
    import tempfile
    tmp[0] += 1
    p = os.path.join(tempfile.mkdtemp(), f"t{tmp[0]}.musicxml")
    omrfix.save(root, p)
    return p


def test_a_voice_move_that_breaks_the_columns_is_refused():
    """Regression (Anomalie bar 30): moving notes into an earlier voice made
    the bar add up but put a left-hand note before the right-hand note printed
    above it. Notes printed in one column sound together."""
    bar = (_note("E", 5, 1, 1, 1, x=40) + _note("D", 5, 1, 1, 1, x=100) + _note("C", 5, 2, 1, 1, "half", x=160)
           + "<backup><duration>4</duration></backup>"
           + _note("C", 3, 1, 5, 2, x=40)
           + "<forward><duration>1</duration></forward>"
           + _note("G", 2, 2, 5, 2, "half", x=160))     # G2 under the C5: both on beat 3
    root = _score(bar)
    assert omrfix.bar_stats(root)[0]["len"] == 4
    assert omrfix.fix_voices(root, [3.0]) == []          # C5 can't move to beat 2: G2 is at beat 3 under it


def test_column_errors_and_complete_voices():
    ok = _score(_note("A", 4, 3, 1, 1, "half", x=40, dot=True) + "<backup><duration>3</duration></backup>"
                + _note("D", 3, 3, 5, 2, "half", x=40, dot=True))
    assert omrfix.bar_ok(ok, 0, omrfix.bar_stats(ok)[0], 3.0)
    # the dot of the treble's dotted half not read: the bass fills the bar, the treble stops short
    short = _score(_note("A", 4, 2, 1, 1, "half", x=40) + "<backup><duration>2</duration></backup>"
                   + _note("D", 3, 3, 5, 2, "half", x=40, dot=True))
    st = omrfix.bar_stats(short)[0]
    assert omrfix.fits(st, 3.0) and not omrfix.complete(short, 0, 3.0)
    # a note printed to the right timed before one on its left
    swapped = _score(_note("A", 4, 1, 1, 1, x=40) + _note("B", 4, 2, 1, 1, "half", x=120)
                     + "<backup><duration>3</duration></backup>"
                     + _note("D", 3, 1, 5, 2, x=120) + _note("E", 3, 2, 5, 2, "half", x=200))
    assert omrfix.bar_errors(swapped, 0) > 0


def test_a_bar_is_taken_from_the_reading_where_it_adds_up():
    """Regression (Anomalie bar 22: a grace note read as a quarter + a half
    rest, 7 beats in 4/4): the bar comes from the re-read with small notes on;
    the bars that were right stay as first read."""
    good = (_note("C", 5, 2, 1, 1, "half", x=40) + _note("D", 5, 2, 1, 1, "half", x=120))
    bad = (_note("A", 4, 1, 1, 1, x=30) + _note(None, None, 2, 1, 1, "half", x=60, rest=True)
           + _note("B", 4, 2, 1, 1, "half", x=90) + _note("E", 5, 2, 1, 1, "half", x=150))
    fixed = (_note("B", 4, 4, 1, 1, "half", x=90) + _note("E", 5, 4, 1, 1, "half", x=150))   # divisions 2
    first = _score(good, bad, divisions=1, beats=4)
    alt = _score(good.replace("<duration>2</duration>", "<duration>4</duration>"), fixed, divisions=2, beats=4)
    spans = [(0, 50.0, 400.0), (0, 400.0, 800.0)]
    book = {"interline": 20.0, "systems": [{"bars": [{"left": 50.0, "right": 400.0, "slots": []},
                                                     {"left": 400.0, "right": 800.0, "slots": []}],
                                            "small": []}]}
    # the small-note reading sees the A4 as a small head before the B4
    sm_book = {"interline": 20.0, "systems": [{"bars": [
        {"left": 52.0, "right": 401.0, "slots": [(90.0, Fraction(0)), (170.0, Fraction(2))]},
        {"left": 401.0, "right": 799.0, "slots": [(490.0, Fraction(0)), (640.0, Fraction(2))]}],
        "small": [{"x": 450.0, "part": 0, "staff": 1,
                   "heads": [{"pitch": 1, "staff": "1", "x": 450.0, "alter": None}]}]}]}
    rd = [{"name": "first", "root": first, "book": book, "spans": spans, "small": False},
          {"name": "sm", "root": alt, "book": sm_book, "spans": [(0, 52.0, 401.0), (0, 401.0, 799.0)],
           "small": True}]
    root, rep = omrfix.choose(rd, 4.0)
    st = omrfix.bar_stats(root)
    assert [s["len"] for s in st] == [4, 4]
    assert rep == ["bar 2 (7 beats, not 4): taken from the sm reading", "1 grace note(s) restored"]
    data = score.read_chunk([_write(root)], 1)
    assert [m["len"] for m in data["measures"]] == [4.0, 4.0]
    assert [(o, d, ps, g) for o, d, ps, g in data["measures"][1]["staves"][0]["events"] if not g] == [
        (0.0, 2.0, [71], False), (2.0, 2.0, [76], False)]
    assert [ps for o, d, ps, g in data["measures"][1]["staves"][0]["events"] if g] == [[69]]
    # without the small head the re-read has a note fewer, and isn't trusted
    rd[1]["book"] = book
    assert omrfix.choose(rd, 4.0)[1] == []


def test_grace_notes_audiveris_found_but_left_out_are_put_back(tmp_path):
    """Regression (Anomalie bar 22): Audiveris finds the small heads (A4, Bb4)
    but writes no grace notes. They go back in, in order, before the note they
    lead into, with the flat it read and the key for the rest."""
    root = _score(_note(None, None, 4, 1, 1, "whole", rest=True),
                  _note("B", 4, 1, 1, 1, x=90) + _note("E", 5, 1, 1, 1, x=150) + _note("C", 5, 2, 1, 1, "half", x=210),
                  beats=4, fifths=1)
    book = {"interline": 20.0, "systems": [{"bars": [{"left": 0.0, "right": 400.0,
                                                      "slots": [(100.0, Fraction(0)), (160.0, Fraction(1)),
                                                                (220.0, Fraction(2))]}],
                                            "small": [
        {"x": 30.0, "part": 0, "staff": 1, "heads": [{"pitch": 1, "staff": "1", "x": 30.0, "alter": None}]},
        {"x": 62.0, "part": 0, "staff": 1, "heads": [{"pitch": 0, "staff": "1", "x": 62.0, "alter": -1}]}]}]}
    assert omrfix.add_graces(root, book, [(1, (0, 0.0, 400.0))]) == 2
    data = score.read_chunk([_write(root)], 1)
    evs = data["measures"][1]["staves"][0]["events"]
    assert [(ps, g) for o, d, ps, g in evs][:3] == [([69], True), ([70], True), ([71], False)]
    # they are played one after the other, just before the B4
    sc = {"data": data, "t": 0}
    notes, meta, _ = score.stitch([sc], (4, 4))
    first = sorted((n["start"], n["pitch"]) for n in notes)[:3]
    assert [p for _, p in first] == [69, 70, 71]
    assert first[0][0] < first[1][0] < first[2][0]


def test_an_audiveris_book_is_read(tmp_path):
    sheet = """<sheet><scale><interline main="30"/></scale><page><system>
      <stack left="60" right="600"><slot x-offset="90" time-offset="0"/><slot x-offset="300" time-offset="1/4"/></stack>
      <part id="1"><staff id="1"/><staff id="2"/></part>
      <sig><inters>
        <head pitch="1" shape="NOTEHEAD_BLACK_SMALL" grade="0.76" staff="1" id="10"><bounds x="300" y="1" w="18" h="14"/></head>
        <head pitch="-4" shape="NOTEHEAD_BLACK_SMALL" grade="0.2" staff="1" id="11"><bounds x="300" y="1" w="18" h="9"/></head>
        <small-chord grade="0.92" ctx-grade="0.92" staff="1" id="20"><bounds x="300" y="1" w="18" h="60"/></small-chord>
        <alter shape="FLAT" grade="0.8" id="30"/>
      </inters><relations>
        <relation source="20" target="10"><containment/></relation>
        <relation source="20" target="11"><containment/></relation>
        <relation source="30" target="10"><alter-head/></relation>
      </relations></sig></system></page></sheet>"""
    p = tmp_path / "x.omr"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("book.xml", "<book/>")
        z.writestr("sheet#1/sheet#1.xml", sheet)
    b = omrfix.omr_book(str(p), scale=1.5)
    assert b["interline"] == 20
    assert omrfix.bar_spans(b) == [(0, 40.0, 400.0)]
    assert b["systems"][0]["bars"][0]["slots"] == [(100.0, 0), (240.0, 1)]
    (sc,) = b["systems"][0]["small"]
    assert sc["staff"] == 1 and [(h["pitch"], h["alter"]) for h in sc["heads"]] == [(1, -1)]   # faint head dropped


def test_splice_brings_durations_to_common_divisions():
    a = _score(_note("C", 4, 3, 1, 1, "half", dot=True), _note("D", 4, 2, 1, 1, "half"), divisions=1)
    b = _score(_note("C", 4, 6, 1, 1, "half", dot=True), _note("E", 4, 6, 1, 1, "half", dot=True), divisions=2)
    omrfix.splice(a, 1, b, 1)
    st = omrfix.bar_stats(a)
    assert [s["len"] for s in st] == [3, 3]
    assert a.find("part/measure/attributes/divisions").text == "2"


def _staff_events(root, i):
    (part, ms, divs), = omrfix.part_measures(root)
    return sorted((float(Fraction(e["start"], divs[i])), float(Fraction(e["dur"], divs[i])),
                   " ".join(n.findtext("pitch/step") + n.findtext("pitch/octave") for n in e["notes"]))
                  for e in omrfix.events(ms[i]) if not e["rest"])


def _widths(root, *w):
    for m, x in zip(root.iter("measure"), w):
        m.set("width", str(x))
    return root


def test_a_bar_split_by_the_videos_cursor_is_joined_again():
    """Regression (Gymnopédie No. 1, the video's playback cursor read as a
    barline after beat 1): the melody's B4 and the bass in one bar, C5 D5 and
    the beat-2 chord in the next. Neither adds up; together they are one bar."""
    first = (_note("B", 4, 1, 1, 1, x=92)
             + "<backup><duration>1</duration></backup>"
             + _note(None, None, 1, 5, 2, x=90, rest=True)
             + "<backup><duration>1</duration></backup>"
             + _note("G", 2, 3, 6, 2, "half", x=92, dot=True))
    second = (_note("C", 5, 1, 1, 1, x=12) + _note("D", 5, 1, 1, 1, x=72)
              + "<backup><duration>2</duration></backup>"
              + _note("A", 3, 2, 2, 2, "half", x=11) + _note("D", 4, 2, 2, 1, "half", x=11, chord=True))
    after = _note("F", 4, 3, 1, 1, "half", x=15, dot=True) + "<backup><duration>3</duration></backup>" + \
        _note("D", 2, 3, 5, 2, "half", x=16, dot=True)
    root = _widths(_score(first, second, after), 140, 131, 170)
    assert omrfix.merge_split(root, 3.0) == [0]
    st = omrfix.bar_stats(root)
    assert [s["len"] for s in st] == [3, 3]
    assert omrfix.bar_ok(root, 0, st[0], 3.0)
    assert _staff_events(root, 0) == [(0.0, 1.0, "B4"), (0.0, 3.0, "G2"), (1.0, 1.0, "C5"),
                                      (1.0, 2.0, "A3 D4"), (2.0, 1.0, "D5")]
    data = score.read_chunk([_write(root)], 2)
    assert [m["len"] for m in data["measures"]] == [3.0, 3.0]


def test_a_run_of_sixteenths_split_by_the_cursor_is_joined_again():
    """Regression (cute, bar 34: a thin cursor line between the 10th and 11th
    sixteenth): 2.5 + 1.5 beats, the left hand's rests all in the first part."""
    six = lambda notes, x0: "".join(_note(s, 6, 1, 1, 1, "16th", x=x0 + 30 * k) for k, s in enumerate(notes))
    first = (six("GAGEFGFDEF", 58) + "<backup><duration>10</duration></backup>"
             + _note("C", 5, 4, 5, 2, x=58) + _note(None, None, 4, 5, 2, x=176, rest=True)
             + _note(None, None, 8, 5, 2, "half", x=294, rest=True))
    second = six("ECDEDB", 20)
    root = _widths(_score(first, second, divisions=4, beats=4), 334, 198)
    assert omrfix.merge_split(root, 4.0) == [0]
    (st,) = omrfix.bar_stats(root)
    assert st["len"] == 4 and st["notes"] == 17
    assert omrfix.bar_ok(root, 0, st, 4.0)


def test_bars_are_not_joined_at_a_repeat_or_when_they_still_dont_add_up():
    first = _note("B", 4, 1, 1, 1, x=92) + "<backup><duration>1</duration></backup>" + \
        _note("G", 2, 3, 6, 2, "half", x=92, dot=True)
    second = _note("C", 5, 1, 1, 1, x=12) + _note("D", 5, 1, 1, 1, x=72)
    rep = '<barline location="right"><bar-style>light-heavy</bar-style><repeat direction="backward"/></barline>'
    root = _widths(_score(first + rep, second), 140, 131)
    assert omrfix.merge_split(root, 3.0) == []
    # a missed note, not a false barline: B4 + C5 D5 E5 is 4 beats
    root = _widths(_score(first, second + _note("E", 5, 1, 1, 1, x=100)), 140, 131)
    assert omrfix.merge_split(root, 3.0) == []
    # protected (a pickup bar)
    root = _widths(_score(first, second), 140, 131)
    assert omrfix.merge_split(root, 3.0, protect=(0,)) == []


def test_bars_of_their_own_meter_are_checked_against_it(tmp_path):
    """Regression (Hiromi's Delusion: a 3/8 bar, then a 4/8 bar, in 7/8): with
    one length per system both "didn't add up" and could be joined into one
    7/8 bar. With a length per bar they add up and stay two bars; bars that
    should have the same length are still joined."""
    eighths = lambda notes, x0: "".join(_note(s, 5, 1, 1, 1, "eighth", x=x0 + 30 * k) for k, s in enumerate(notes))
    first = eighths("CDE", 20) + "<backup><duration>3</duration></backup>" + \
        _note("C", 3, 3, 5, 2, "quarter", x=20, dot=True)
    second = eighths("FGAB", 20) + "<backup><duration>4</duration></backup>" + _note("F", 2, 4, 5, 2, "half", x=20)
    mk = lambda: _widths(_score(first, second, divisions=2, beats=3), 110, 140)
    root = mk()
    L = [1.5, 2.0]
    assert omrfix.merge_split(root, L) == [] and L == [1.5, 2.0]
    st = omrfix.bar_stats(root)
    assert omrfix.bar_ok(root, 0, st[0], 1.5) and omrfix.bar_ok(root, 1, st[1], 2.0)
    root = mk()
    L = [3.5, 3.5]                                      # one 7/8 bar split at a false barline
    assert omrfix.merge_split(root, L) == [0] and L == [3.5]
    assert omrfix.merge_split(mk(), 3.5) == [0]         # (one length for the system: joined)
    mxl = str(tmp_path / "chunk_0001.musicxml")
    omrfix.save(mk(), mxl)
    logs = []
    out = omrfix.improve([("c1.png", mxl)], {"c1.png": [1.5, 2.0]}, str(tmp_path / "omr"),
                         None, log=logs.append, variants=())
    assert out == {} and logs == []


def test_a_chord_across_the_staves_without_its_rest_gets_a_voice_of_its_own():
    """Regression (Gymnopédie No. 1, bar 6 of system 2: the bass's beat-1 rest
    next to an "f" wasn't read, so the beat-2 chord, drawn from the treble
    staff down to the bass, followed the melody's dotted half: 5 beats)."""
    bar = (_note("F", 4, 3, 1, 1, "half", x=15, dot=True)
           + _note("B", 3, 2, 1, 2, "half", x=74) + _note("D", 4, 2, 1, 1, "half", x=74, chord=True)
           + "<backup><duration>5</duration></backup>"
           + _note("G", 2, 3, 5, 2, "half", x=16, dot=True))
    root = _score(bar)
    assert omrfix.fix_voices(root, [3.0]) == [0]
    st = omrfix.bar_stats(root)[0]
    assert st["len"] == 3 and omrfix.bar_ok(root, 0, st, 3.0)
    assert _staff_events(root, 0) == [(0.0, 3.0, "F4"), (0.0, 3.0, "G2"), (1.0, 2.0, "B3 D4")]


def test_a_melody_that_runs_over_is_not_moved_into_a_voice_of_its_own():
    """A quarter too many in a melody (a misread rhythm) can't be fixed by
    voices: on its own staff, the notes would leave their columns."""
    bar = ("".join(_note(s, 5, 1, 1, 1, x=20 + 40 * k) for k, s in enumerate("CDEF"))
           + "<backup><duration>4</duration></backup>"
           + "".join(_note(s, 3, 1, 5, 2, x=20 + 40 * k) for k, s in enumerate("CEG")))
    assert omrfix.fix_voices(_score(bar), [3.0]) == []


def test_a_whole_bar_rest_lasts_the_bar():
    """Regression (Gymnopédie No. 1: a whole-bar rest given 5 beats in 3/4, the
    length Audiveris found for the bar before its chord was in the right voice)."""
    bar = ('<note default-x="78"><rest measure="yes"/><duration>5</duration><voice>1</voice><staff>1</staff></note>'
           "<backup><duration>5</duration></backup>"
           + _note(None, None, 1, 5, 2, x=13, rest=True) + "<backup><duration>1</duration></backup>"
           + _note("G", 2, 3, 6, 2, "half", x=15, dot=True)
           + _note("B", 3, 2, 6, 2, "half", x=74) + _note("D", 4, 2, 6, 1, "half", x=74, chord=True))
    root = _score(bar)
    assert omrfix.fix_voices(root, [3.0]) == [0]
    st = omrfix.bar_stats(root)[0]
    assert st["len"] == 3 and omrfix.bar_ok(root, 0, st, 3.0)


def test_a_whole_bar_rest_in_a_system_without_a_time_signature_keeps_its_length():
    """Regression (Skating, 3/4): only the first system shows the time
    signature; music21 made each later whole-bar rest a 4/4 bar, 4 beats."""
    bar = ('<note default-x="67"><rest measure="yes"/><duration>3</duration><voice>1</voice><staff>1</staff></note>'
           "<backup><duration>3</duration></backup>" + _note("F", 2, 3, 5, 2, "half", x=13, dot=True))
    root = _score(bar, bar)
    attrs = root.find("part/measure/attributes")
    attrs.remove(attrs.find("time"))
    assert [m["len"] for m in score.read_chunk([_write(root)], 2)["measures"]] == [3.0, 3.0]


def test_a_note_tied_into_the_next_bar_does_not_lengthen_its_bar():
    """Regression (Skating: an eighth-note chord tied over the barline to a
    half made its 3/4 bar 5 beats long; Hugo: a tied dotted half, 4 beats)."""
    tie = lambda t: f'<tie type="{t}"/>'
    a = _note("C", 4, 2, 1, 1, "half", x=10) + _note("F", 4, 1, 1, 1, x=60).replace("<voice>", tie("start") + "<voice>")
    b = _note("F", 4, 2, 1, 1, "half", x=10).replace("<voice>", tie("stop") + "<voice>") + _note("G", 4, 1, 1, 1, x=60)
    data = score.read_chunk([_write(_score(a, b))], 1)
    assert [m["len"] for m in data["measures"]] == [3.0, 3.0]
    # the tied note still sounds as one: 1 + 2 beats
    assert (2.0, 3.0, [65], False) in data["measures"][0]["staves"][0]["events"]


# ---------------------------------------------------------------- the homemade reader's readings
def _reader_report(path, spans, interline=20.0):
    import json
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"schema": 1, "interline": interline,
                   "measures": [{"index": i, "x0": a, "x1": b} for i, (a, b) in enumerate(spans)]}, f)


def test_a_reader_reading_has_its_bar_spans_from_its_report(tmp_path):
    mxl = str(tmp_path / "chunk_0001.musicxml")
    omrfix.save(_score(GYMNO), mxl)
    _reader_report(str(tmp_path / "chunk_0001.reader.json"), [(50.0, 400.0)], 16.0)
    b = omrfix.book_of(mxl)
    assert b["interline"] == 16.0 and omrfix.bar_spans(b) == [(0, 50.0, 400.0)]
    assert b["systems"][0]["small"] == []
    assert omrfix.book_of(str(tmp_path / "other.musicxml")) is None   # no report, no .omr


GOOD_BAR = _note("C", 5, 2, 1, 1, "half", x=40) + _note("D", 5, 2, 1, 1, "half", x=120)
# a half note read as a dotted half: 5 beats in a 4/4 bar
LONG_BAR = _note("B", 4, 3, 1, 1, "half", x=90, dot=True) + _note("E", 5, 2, 1, 1, "half", x=150)
RIGHT_BAR = _note("B", 4, 2, 1, 1, "half", x=90) + _note("E", 5, 2, 1, 1, "half", x=150)


def test_engine_reader_sheet_check_does_not_read_again(tmp_path):
    mxl = str(tmp_path / "chunk_0001.musicxml")
    omrfix.save(_score(GOOD_BAR, LONG_BAR, beats=4), mxl)
    _reader_report(str(tmp_path / "chunk_0001.reader.json"), [(50.0, 400.0), (400.0, 800.0)])

    def run_omr(*a, **k):
        raise AssertionError("engine reader: nothing is read again")
    logs = []
    out = omrfix.improve([("c1.png", mxl)], {"c1.png": 4.0}, str(tmp_path / "omr"), run_omr,
                         log=logs.append, variants=())
    assert out == {}
    assert logs == ["sheet check: 1 bar(s) in 1 system(s) don't add up; left to the recording's timing"]


def test_sheet_check_reports_the_bars_that_dont_add_up_by_their_place(tmp_path):
    """For the recording's choice among the reader's readings (readings.py):
    the bars still wrong, by their place in the reading, and whether the
    check renumbered them (joined bars: then they are not the reading's)."""
    mxl = str(tmp_path / "chunk_0001.musicxml")
    omrfix.save(_score(GOOD_BAR, LONG_BAR, beats=4), mxl)
    _reader_report(str(tmp_path / "chunk_0001.reader.json"), [(50.0, 400.0), (400.0, 800.0)])
    bad = {}
    omrfix.improve([("c1.png", mxl)], {"c1.png": 4.0}, str(tmp_path / "omr"), None,
                   log=lambda *a: None, variants=(), bad=bad)
    assert bad == {"c1.png": ([1], False)}


def test_engine_both_takes_a_bar_that_doesnt_add_up_from_audiveris(tmp_path):
    """The reader's reading comes first; Audiveris reads the system again and
    the bar that doesn't add up is taken from its reading, by bar position."""
    import os
    mxl = str(tmp_path / "chunk_0001.musicxml")
    omrfix.save(_score(GOOD_BAR, LONG_BAR, beats=4), mxl)
    _reader_report(str(tmp_path / "chunk_0001.reader.json"), [(50.0, 400.0), (400.0, 800.0)])
    sheet = """<sheet><scale><interline main="30"/></scale><page><system>
      <stack left="78" right="601.5"/><stack left="601.5" right="1198.5"/>
      <part id="1"><staff id="1"/><staff id="2"/></part></system></page></sheet>"""
    calls = []

    def run_omr(images, out, scale, switches, done=None):
        calls.append((list(images), scale, switches))
        os.makedirs(out, exist_ok=True)
        p = os.path.join(out, "chunk_0001.mxl")
        omrfix.save(_score(GOOD_BAR, RIGHT_BAR, beats=4), p)
        with zipfile.ZipFile(os.path.join(out, "chunk_0001.omr"), "w") as z:
            z.writestr("sheet#1/sheet#1.xml", sheet)
        return {images[0]: [p]}
    out = omrfix.improve([("c1.png", mxl)], {"c1.png": 4.0}, str(tmp_path / "omr"), run_omr,
                         log=lambda *a: None, variants=(("up", 1.5, ()),))
    assert calls == [(["c1.png"], 1.5, ())]
    root = omrfix.load(out["c1.png"])
    assert [s["len"] for s in omrfix.bar_stats(root)] == [4, 4]
    assert "bar 2 (5 beats, not 4): taken from the up reading" in (tmp_path / "omr" / "fixes.txt").read_text()
