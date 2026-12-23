"""score.musicxml keeps the sheet's bars."""
from music21 import converter, note, stream

from sheet2synth import score


def _chunks(lens):
    ms = []
    for L in lens:
        row = []
        for p in (72, 48):
            m = stream.Measure()
            t = 0.0
            while t < L - 1e-6:
                m.insert(t, note.Note(p, quarterLength=min(1.0, L - t)))
                t += 1.0
            row.append({"m21": m, "len": L})
        ms.append({"staves": row, "len": L})
    return [{"data": {"measures": ms}}]


def test_no_time_signature_keeps_the_bars(tmp_path):
    """Regression (Anomalie, Hugo: Audiveris read no time signature):
    music21 re-barred the exported score, 50 sheet bars -> 94."""
    lens = [4.0, 4.0, 4.5, 3.0, 4.0, 6.0, 25 / 6, 4.0]
    for ts in (None, (4, 4)):
        path = str(tmp_path / f"s{bool(ts)}.musicxml")
        score.write_musicxml(_chunks(lens), path, 2, 0, ts, ["treble", "bass"])
        sc = converter.parse(path)
        assert [len(p.getElementsByClass("Measure")) for p in sc.parts] == [len(lens)] * 2, ts
    assert score.bar_sig(4.5) == (9, 8) and score.bar_sig(25 / 6) == (17, 16)


def test_notes_past_the_barline_are_kept():
    """Regression (Sunny: 102 sheet notes): in a 4/4 bar the OMR read as 4.75
    beats (voice slip), notes starting after beat 4 were silently dropped, so
    they were missing from synthesia.mid. They stay (the audio times them)."""
    def meas(rh, lh, L):
        return {"staves": [{"events": rh, "len": L}, {"events": lh, "len": 4.0}], "len": L,
                "chords": [], "rep_start": False, "rep_end": False, "ending": 0}
    ms = [meas([(0.0, 1.0, [60], False), (4.25, 0.5, [62], False)], [(0.0, 4.0, [48], False)], 4.75),
          meas([(0.0, 4.0, [64], False)], [(0.0, 4.0, [50], False)], 4.0),
          meas([(0.0, 4.0, [65], False), (3.5, 1.0, [67], False)], [(0.0, 4.0, [52], False)], 4.5)]
    notes, meta, _ = score.stitch([{"data": {"measures": ms}, "t": 0.0}], (4, 4))
    assert sorted(n["pitch"] for n in notes) == [48, 50, 52, 60, 62, 64, 65, 67]
    assert [m["len"] for m in meta] == [4.75, 4.0, 4.0]   # a note overhanging the bar: still 4/4


def test_a_bar_split_by_a_false_barline_is_one_bar():
    """Regression (George Collier "season the music": a grey playback cursor
    read as a barline): bar 25 came out as 2+2 beats, bar 31 as 3+1, so every
    later bar number was off and each half was padded to a full bar."""
    def meas(L, p, chunk=0):
        ev = [(float(k), 1.0, [p + k], False) for k in range(int(L))]
        return {"staves": [{"events": ev, "len": L}, {"events": [(0.0, L, [40], False)], "len": L}],
                "len": L, "chords": [], "rep_start": False, "rep_end": False, "ending": 0}
    ms = [meas(4, 60), meas(2, 64), meas(2, 66), meas(3, 70), meas(1, 73), meas(2, 76), meas(4, 80)]
    notes, meta, _ = score.stitch([{"data": {"measures": ms}, "t": 0.0}], (4, 4))
    assert [m["start"] for m in meta] == [0.0, 4.0, 8.0, 12.0, 16.0]   # 2+2 and 3+1 merged; the 2/4 bar stays
    starts = sorted(n["start"] for n in notes if n["hand"] == "R")
    assert starts[4:8] == [4.0, 5.0, 6.0, 7.0] and starts[8:12] == [8.0, 9.0, 10.0, 11.0]
    # never across a system break
    ms2 = [meas(4, 60), dict(meas(2, 64)), dict(meas(2, 66))]
    chunks = [{"data": {"measures": ms2[:2]}, "t": 0.0}, {"data": {"measures": ms2[2:]}, "t": 1.0}]
    assert len(score.stitch(chunks, (4, 4))[1]) == 3


def _bar(L, p, ts=None, rep_start=False, rep_end=False):
    from music21 import meter
    m21 = stream.Measure()
    if ts:
        m21.insert(0, meter.TimeSignature(ts))
    ev = [(float(k), 1.0, [p + k], False) for k in range(int(L))]
    return {"staves": [{"events": ev, "len": L, "m21": m21}, {"events": [(0.0, L, [40], False)], "len": L}],
            "len": L, "chords": [], "rep_start": rep_start, "rep_end": rep_end, "ending": 0}


def test_real_short_bars_are_not_merged():
    """A real meter change (2/4 + 2/4 with their own time signatures, or a system
    the OMR read in another meter) and a repeat barline between 3 + 1 beats are
    real barlines: those bars stay apart (bar numbers and --expand-repeats)."""
    ms = [_bar(4, 60), _bar(2, 64, "2/4"), _bar(2, 66), _bar(4, 70, "4/4")]
    assert len(score.stitch([{"data": {"measures": ms}, "t": 0.0}], (4, 4))[1]) == 4
    ms = [_bar(4, 60), _bar(2, 64), _bar(2, 66), _bar(4, 70)]
    other = {"measures": ms, "time": (2, 4)}                    # this system is in 2/4
    assert len(score.stitch([{"data": other, "t": 0.0}], (4, 4))[1]) == 4
    ms = [_bar(4, 60), _bar(3, 64, rep_end=True), _bar(1, 67, rep_start=True), _bar(4, 70)]
    meta = score.stitch([{"data": {"measures": ms}, "t": 0.0}], (4, 4), do_repeats=False)[1]
    assert len(meta) == 4
    notes, meta, _ = score.stitch([{"data": {"measures": ms}, "t": 0.0}], (4, 4), do_repeats=True)
    assert len(meta) == 6          # the repeat still expands: 1 2 | 1 2 then 3 4
    # after a printed 2/4 bar the meter stays 2/4 until the next signature: two
    # bars read as 2 + 2 there are not a split 4/4 bar (George Collier bars 4-6)
    ms = [_bar(4, 60), _bar(2, 62, "2/4"), _bar(2, 64), _bar(2, 66), _bar(4, 70)]
    assert len(score.stitch([{"data": {"measures": ms}, "t": 0.0}], (4, 4))[1]) == 5
    ms = [_bar(4, 60), _bar(2, 64), _bar(2, 66), _bar(4, 70)]   # the cursor split: merged
    assert len(score.stitch([{"data": {"measures": ms}, "t": 0.0}], (4, 4))[1]) == 3


def _m(lens_by_staff, p=60):
    staves = []
    for k, L in enumerate(lens_by_staff):
        ev = [(float(i), 1.0, [p + 12 * k + i], False) for i in range(int(L))]
        staves.append({"events": ev, "len": float(L)})
    return {"staves": staves, "len": float(max(lens_by_staff)), "chords": [], "rep_start": False,
            "rep_end": False, "ending": 0}


def test_meter_inferred_when_none_is_read():
    """Hugo's "C" and Anomalie's 4/4 (cut-off first system) were never read:
    infer the meter from the length most bars fill. A voice slip inflates one
    staff only (Gymnopedie: 3 + 5), so 3/4 is still found."""
    four = [{"data": {"measures": [_m([4, 4])] * 9 + [_m([4.5, 4]), _m([3, 3])]}}]
    assert score.infer_time_sig(four) == (4, 4)
    gym = [{"data": {"measures": [_m([3, 5])] * 6 + [_m([3, 3])] * 6}}]
    assert score.infer_time_sig(gym) == (3, 4)
    assert score.infer_time_sig([{"data": {"measures": [_m([5, 5]), _m([7, 7])] * 4}}]) is None


def test_sections_in_another_meter():
    """Ballade No. 1: a 4/4 Largo (the only signature Audiveris read), then 6/4,
    then a 2/2 coda. The 6/4 bars keep 6 beats and get 6/4 in the MIDI; a piece
    in one meter with the odd slipped bar is left alone."""
    ms = [_m([4, 4])] * 7 + [_m([6, 6])] * 30 + [_m([4, 4])] * 20
    nom = score.section_meters([dict(m, chunk=0) for m in ms], 4.0)
    assert nom[:5] == [4.0] * 5 and set(nom[10:34]) == {6.0} and nom[-10:] == [4.0] * 10
    notes, meta, _ = score.stitch([{"data": {"measures": ms}, "t": 0.0}], (4, 4))
    assert [m["len"] for m in meta[10:34]] == [6.0] * 24 and meta[12]["nominal"] == 6.0
    one = [_m([4, 4])] * 20 + [_m([6, 4])] + [_m([4, 4])] * 20
    assert set(score.section_meters([dict(m, chunk=0) for m in one], 4.0)) == {4.0}


def _eighths(L, p, ts=None):
    """A bar of eighths filling L quarters (a time signature printed in it: ts)."""
    from music21 import meter
    m21 = stream.Measure()
    if ts:
        m21.insert(0, meter.TimeSignature(ts))
    ev = [(0.5 * k, 0.5, [p + k], False) for k in range(int(round(2 * L)))]
    return {"staves": [{"events": ev, "len": L, "m21": m21}, {"events": [(0.0, L, [40], False)], "len": L}],
            "len": L, "chords": [], "rep_start": False, "rep_end": False, "ending": 0}


def test_bars_that_fill_their_own_printed_meter_keep_it():
    """Regression (Hiromi's Delusion: 7/8 with printed 3/8, 4/8 and 6/8 bars and
    a 4/4 section): every bar was padded to the piece's 7/8, so the 3/8 and 4/8
    bars got silent eighths and the start was out of time. A bar that fills
    the meter in effect keeps its length; a 3/8 bar then a 4/8 bar are two
    bars, not one 7/8 bar split by a false barline; a 7/8 bar read short is
    still padded to 7/8."""
    ms = ([_eighths(3.5, 60), _eighths(3.5, 60), _eighths(1.5, 60, "3/8"), _eighths(2.0, 60, "4/8"),
           _eighths(3.5, 60, "7/8"), _eighths(3.0, 60), _eighths(3.5, 60), _eighths(3.0, 60, "6/8"),
           _eighths(3.5, 60, "7/8"), _eighths(3.5, 60)]
          + [_eighths(4.0, 60, "4/4")] + [_eighths(4.0, 60)] * 3)
    data = {"measures": ms, "time": (7, 8)}
    notes, meta, _ = score.stitch([{"data": data, "t": 0.0}], (7, 8))
    lens = [m["len"] for m in meta]
    assert lens == [3.5, 3.5, 1.5, 2.0, 3.5, 3.5, 3.5, 3.0, 3.5, 3.5, 4.0, 4.0, 4.0, 4.0]
    assert [m["start"] for m in meta][:5] == [0.0, 3.5, 7.0, 8.5, 10.5]
    # the sheet check expects the same lengths
    bars = score.bars_with_meters([{"data": data}])
    assert score.bar_nominals(bars, 3.5)[:5] == [3.5, 3.5, 1.5, 2.0, 3.5]


def test_inferred_meter_keeps_short_bars():
    """With an inferred meter a 3-beat bar stays 3 beats (Hugo's 3/4 section);
    with a read 4/4 it is padded as before."""
    ms = [_m([4, 4])] * 6 + [_m([3, 3])] + [_m([4, 4])] * 6
    _, meta, _ = score.stitch([{"data": {"measures": ms}, "t": 0.0}], (4, 4), pad_short=False)
    assert meta[6]["len"] == 3.0
    _, meta, _ = score.stitch([{"data": {"measures": ms}, "t": 0.0}], (4, 4))
    assert meta[6]["len"] == 4.0


def test_the_readers_confidence_reaches_the_notes(tmp_path):
    """pipeline.attach_confidence: each note the homemade reader read gets its
    pitch confidence ("pconf", not the detection "conf") from
    <stem>.reader.json (bar, onset, pitch), and stitch passes it on to the
    notes the alignment sees."""
    import json
    from sheet2synth import pipeline
    xml = tmp_path / "chunk_0001.musicxml"
    xml.write_text(TWO_BARS, encoding="utf-8")
    (tmp_path / "chunk_0001.reader.json").write_text(json.dumps({"measures": [
        {"x0": 0, "x1": 1, "notes": [{"midi": 60, "staff": 1, "onset": "0", "dur": "2", "conf": 0.5, "pconf": 0.97},
                                     {"midi": 64, "staff": 1, "onset": "2", "dur": "2", "conf": 0.99, "pconf": 0.55}]},
        {"x0": 1, "x1": 2, "notes": [{"midi": 67, "staff": 1, "onset": "0", "dur": "4", "conf": 0.3, "pconf": 0.91},
                                     {"midi": 65, "staff": 1, "onset": "1/2", "dur": "0", "grace": True,
                                      "conf": 0.2, "pconf": 0.4}]}]}), encoding="utf-8")
    c = {"path": "img.png", "data": score.read_chunk([str(xml)], 1), "t": 0.0}
    assert pipeline.attach_confidence([c], {"img.png": [str(xml)]}) == 3
    notes, meta, _ = score.stitch([c], (4, 4))
    # (the grace note F4 is played, without a confidence: graces keep theirs out)
    assert [(n["pitch"], n.get("pconf")) for n in notes] == [(60, 0.97), (64, 0.55), (65, None), (67, 0.91)]
    # an Audiveris reading (no report) has none
    c = {"path": "img.png", "data": score.read_chunk([str(xml)], 1), "t": 0.0}
    assert pipeline.attach_confidence([c], {"img.png": [str(tmp_path / "x.mxl")]}) == 0


TWO_BARS = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>P</part-name></score-part></part-list>
<part id="P1">
<measure number="1"><attributes><divisions>1</divisions><key><fifths>0</fifths></key>
<time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
</measure>
<measure number="2">
<note><grace/><pitch><step>F</step><octave>4</octave></pitch><voice>1</voice><type>eighth</type></note>
<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
</measure></part></score-partwise>"""


# ---------------------------------------------------------------- ties
def _n(step, octave, dur, voice, typ, tie=None, alter=0, chord=False, staff=1):
    t = f'<tie type="{tie}"/>' if tie else ""
    a = f"<alter>{alter}</alter>" if alter else ""
    c = "<chord/>" if chord else ""
    nots = f'<notations><tied type="{tie}"/></notations>' if tie else ""
    return (f"<note>{c}<pitch><step>{step}</step>{a}<octave>{octave}</octave></pitch><duration>{dur}</duration>"
            f"{t}<voice>{voice}</voice><type>{typ}</type><staff>{staff}</staff>{nots}</note>")


def _system(*bars, divisions=2, time=True):
    attrs = (f"<attributes><divisions>{divisions}</divisions><key><fifths>-5</fifths></key>"
             + ("<time><beats>4</beats><beat-type>4</beat-type></time>" if time else "")
             + "<clef><sign>G</sign><line>2</line></clef></attributes>")
    ms = "".join(f'<measure number="{i + 1}">{attrs if i == 0 else ""}{b}</measure>' for i, b in enumerate(bars))
    return ('<?xml version="1.0" encoding="UTF-8"?><score-partwise version="3.1"><part-list>'
            '<score-part id="P1"><part-name>P</part-name></score-part></part-list>'
            f'<part id="P1">{ms}</part></score-partwise>')


def _write_xml(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


# The Name of Life (Joe Hisaishi), the first bar: a chord, then E-flat 5 an
# eighth tied to a quarter in the upper voice, and B-flat 4 an eighth tied to
# a half in the lower one.
HISAISHI_BAR1 = (_n("B", 4, 3, 1, "quarter", alter=-1) + _n("C", 5, 3, 1, "quarter", chord=True)
                 + _n("F", 5, 3, 1, "quarter", chord=True)
                 + _n("E", 5, 1, 1, "eighth", "start", alter=-1) + _n("E", 5, 2, 1, "quarter", "stop", alter=-1)
                 + _n("A", 5, 2, 1, "quarter", alter=-1)
                 + "<backup><duration>8</duration></backup>"
                 + _n("G", 4, 2, 2, "quarter", alter=-1) + _n("A", 4, 1, 2, "eighth", alter=-1)
                 + _n("B", 4, 1, 2, "eighth", "start", alter=-1) + _n("B", 4, 4, 2, "half", "stop", alter=-1))


def test_tied_notes_in_two_voices_are_held_not_struck_again(tmp_path):
    """Regression (The Name of Life, Joe Hisaishi: 25 tied notes in 11 systems
    played twice). music21's stripTies flattened the staff's voices: the
    E-flat's tie swallowed the next voice's notes and the B-flat tied over
    beat 3 was struck again there. Ties join note to note, by pitch."""
    data = score.read_chunk([_write_xml(tmp_path, "h.musicxml", _system(HISAISHI_BAR1))], 1)
    ev = sorted((o, d, p) for o, d, ps, g in data["measures"][0]["staves"][0]["events"] for p in ps)
    assert ev == [(0.0, 1.0, 66), (0.0, 1.5, 70), (0.0, 1.5, 72), (0.0, 1.5, 77),
                  (1.0, 0.5, 68), (1.5, 1.5, 75), (1.5, 2.5, 70), (3.0, 1.0, 80)]
    assert data["measures"][0]["len"] == 4.0
    # a chord stays one event
    assert (0.0, 1.5, [70, 72, 77], False) in data["measures"][0]["staves"][0]["events"]


def test_a_chain_of_ties_over_the_barline_is_one_note(tmp_path):
    bar1 = _n("C", 5, 4, 1, "half") + _n("E", 5, 2, 1, "quarter") + _n("G", 5, 2, 1, "quarter", "start")
    bar2 = (_n("G", 5, 8, 1, "whole", "continue").replace('<tie type="continue"/>', '<tie type="stop"/><tie type="start"/>')
            .replace('<tied type="continue"/>', '<tied type="stop"/><tied type="start"/>'))
    bar3 = _n("G", 5, 4, 1, "half", "stop") + _n("G", 5, 4, 1, "half")
    data = score.read_chunk([_write_xml(tmp_path, "c.musicxml", _system(bar1, bar2, bar3))], 1)
    evs = [m["staves"][0]["events"] for m in data["measures"]]
    assert (3.0, 7.0, [79], False) in evs[0]
    assert evs[1] == [] and evs[2] == [(2.0, 2.0, [79], False)]   # the last G is struck again
    assert [m["len"] for m in data["measures"]] == [4.0, 4.0, 4.0]


def test_a_tie_with_no_note_to_end_on_does_not_join_a_later_one(tmp_path):
    """A tie start whose next note of that pitch has no tie stop went nowhere:
    a later tie stop of that pitch is not joined to it."""
    bar1 = _n("G", 5, 2, 1, "quarter", "start") + _n("G", 5, 2, 1, "quarter") + _n("A", 5, 4, 1, "half")
    bar2 = _n("G", 5, 8, 1, "whole", "stop")
    data = score.read_chunk([_write_xml(tmp_path, "n.musicxml", _system(bar1, bar2))], 1)
    evs = [m["staves"][0]["events"] for m in data["measures"]]
    assert (0.0, 1.0, [79], False) in evs[0] and (1.0, 1.0, [79], False) in evs[0]
    assert evs[1] == [(0.0, 4.0, [79], False)]


def test_a_tie_over_the_system_break_is_one_note(tmp_path):
    """Regression (The Name of Life: three notes tied from the end of a system
    into the next were played again on its downbeat): the reader writes the
    tie's start in one system and its stop in the next; stitch joins them."""
    a = _system(_n("C", 5, 4, 1, "half") + _n("E", 5, 4, 1, "half", "start"))
    b = _system(_n("E", 5, 4, 1, "half", "stop") + _n("D", 5, 4, 1, "half"), time=False)
    c = _system(_n("D", 5, 4, 1, "half") + _n("C", 5, 4, 1, "half"), time=False)   # no tie: struck again
    chunks = [{"data": score.read_chunk([_write_xml(tmp_path, f"{k}.musicxml", x)], 1), "t": float(i)}
              for i, (k, x) in enumerate((("a", a), ("b", b), ("c", c)))]
    notes, meta, _ = score.stitch(chunks, (4, 4))
    assert [(n["start"], n["dur"], n["pitch"]) for n in notes] == [
        (0.0, 2.0, 72), (2.0, 4.0, 76), (6.0, 2.0, 74), (8.0, 2.0, 74), (10.0, 2.0, 72)]
