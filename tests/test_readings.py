"""The recording choosing among the homemade reader's readings of a bar
(sheet2synth.readings): a reading replaces the reader's choice only where
the recording clearly plays it; where the recording is ambiguous, or plays
the reader's choice, the reader's choice stays."""
import json
import random
from fractions import Fraction as F

import numpy as np

from sheet2synth import readings as RD
from sheet2synth import reader as R
from sheet2synth.reader import assemble, toy

G, Fc = ("G", 2, 0), ("F", 4, 0)
T0, SPQ = 10.0, 0.5            # the bar starts at 10 s, a quarter lasts 0.5 s


def _dotless_bar(tmp_path):
    """A dotted quarter whose dot the net missed: the reader restores it (its
    choice, unsure), its next reading plays the quarter undotted (D on beat 2)."""
    spec = {"fifths": 0, "time": (4, 4), "staves": 2, "clefs": [G, Fc],
            "measures": [{"voices": [(1, "C5/4. D5/8 E5/2"), (2, "C3/1")]}]}
    d = toy.engrave(spec)
    d.glyphs.remove(next(g for g in d.glyphs if g.cls == "dot_augmentation"))
    res, _, _ = assemble.assemble(d)
    R.write_outputs(res, str(tmp_path), "s")
    m = json.load(open(tmp_path / "s.reader.json", encoding="utf-8"))["measures"][0]
    rd = [(m["notes"], RD._q(m["length"]))] + [(x["notes"], RD._q(x["length"])) for x in m["readings"]]
    costs = [m["cost"]] + [x["cost"] for x in m["readings"]]
    return rd, costs


def _played(notes, jitter=0.0, rng=None, drop=()):
    """The recording of a reading at SPQ seconds a quarter: {pitch: onsets}."""
    rng = rng or random.Random(0)
    out = {}
    for o, p in RD.struck(notes):
        if (o, p) in drop:
            continue
        out.setdefault(p, []).append(T0 + o * SPQ + rng.uniform(-jitter, jitter))
    return {p: np.array(sorted(v)) for p, v in out.items()}


def _decide(rd, costs, audio):
    win = float(np.clip(RD.WIN_Q * SPQ, RD.WIN_MIN, RD.WIN_MAX))
    sc = RD.score_bar(rd, T0, T0 + 4 * SPQ, 4.0, audio, win)
    return RD.decide(sc, costs), sc


def test_the_recording_playing_another_reading_chooses_it(tmp_path):
    rd, costs = _dotless_bar(tmp_path)
    assert (1.0, 74) in RD.struck(rd[1][0]) and (1.5, 74) in RD.struck(rd[0][0])
    k, sc = _decide(rd, costs, _played(rd[1][0], jitter=0.02))
    assert k == 1, sc


def test_the_recording_playing_the_reader_s_choice_keeps_it(tmp_path):
    rd, costs = _dotless_bar(tmp_path)
    k, sc = _decide(rd, costs, _played(rd[0][0], jitter=0.02))
    assert k is None, sc


def test_an_ambiguous_recording_keeps_the_reader_s_choice(tmp_path):
    rd, costs = _dotless_bar(tmp_path)
    # the note the readings disagree on is not heard (or heard halfway between)
    assert _decide(rd, costs, _played(rd[0][0], drop={(1.5, 74)}))[0] is None
    a = _played(rd[0][0])
    a[74] = np.array([T0 + 1.25 * SPQ])
    assert _decide(rd, costs, a)[0] is None
    # nothing heard at all
    assert _decide(rd, costs, {})[0] is None


def _system(tmp_path):
    """A 4-bar system read by the reader (bar 2: the dotted quarter whose dot
    the net missed), as the pipeline has it after the sheet check: (r, args)."""
    from sheet2synth import pipeline, score
    spec = {"fifths": 0, "time": (4, 4), "staves": 2, "clefs": [G, Fc], "measures": [
        {"voices": [(1, "C5/4 E5/4 G5/4 C6/4"), (2, "C3/1")]},
        {"voices": [(1, "C5/4. D5/8 E5/2"), (2, "G2/1")]},
        {"voices": [(1, "F5/4 A5/4 C6/2"), (2, "F2/1")]},
        {"voices": [(1, "E5/2 C5/2"), (2, "C3/1")]}]}
    d = toy.engrave(spec)
    d.glyphs.remove(next(g for g in d.glyphs if g.cls == "dot_augmentation"))
    res, _, _ = assemble.assemble(d)
    odir = tmp_path / "omr"
    odir.mkdir()
    xml = R.write_outputs(res, str(odir), "chunk_0001")
    png = str(tmp_path / "chunks" / "chunk_0001.png")
    read = {png: [xml]}
    chunks = [{"path": png, "data": score.read_chunk([xml], 2), "t": None}]
    args = pipeline.build_parser().parse_args(["x.mp4", "-o", str(tmp_path / "song")])
    r = pipeline._check_and_stitch(chunks, read, args, str(odir), str(tmp_path / "chunks"), 0, (4, 4), None,
                                   "reader", lambda *a: None, lambda *a, **k: None, lambda: None)
    return r, args


def _recording(r, bar2):
    """The system played at SPQ seconds a quarter from T0, bar 2 as given:
    [(beat in the bar, pitch)] of its right hand."""
    notes = []
    for n in r["notes"]:
        if 4.0 <= n["start"] < 8.0 and n["hand"] == "R":
            continue
        notes.append((n["start"], n["pitch"]))
    notes += [(4.0 + b, p) for b, p in bar2]
    rng = random.Random(3)
    tn = [(T0 + b * SPQ + rng.uniform(-0.015, 0.015), T0 + b * SPQ + 0.3, p, 80) for b, p in notes]
    return {"notes": sorted(tn), "pedal": [], "rolls": None}


def _hear(r, args, tr, tmp_path, monkeypatch):
    from sheet2synth import pipeline
    monkeypatch.setattr(pipeline, "_transcription", lambda *a, **k: tr)
    logs = []
    work = tmp_path / "song" / "work"
    work.mkdir(parents=True, exist_ok=True)
    r2 = pipeline._hear_readings(r, args, str(work), "a.m4a", logs.append, lambda *a, **k: None,
                                 lambda: None, video=False)
    return r2, logs


def test_the_pipeline_reads_the_bar_the_way_the_recording_plays_it(tmp_path, monkeypatch):
    r, args = _system(tmp_path)
    d = lambda rr: sorted(n["start"] for n in rr["notes"] if n["pitch"] == 74)  # noqa: E731
    assert d(r) == [5.5]                                    # the reader's choice: D after the dotted quarter
    tr = _recording(r, [(0.0, 72), (1.0, 74), (2.0, 76)])  # played: D on beat 2
    r2, logs = _hear(r, args, tr, tmp_path, monkeypatch)
    assert r2["heard"] == 1 and d(r2) == [5.0], logs
    assert any(x.startswith("recording: 1 of ") for x in logs)
    assert (tmp_path / "omr" / "chunk_0001.heard.musicxml").exists()
    rj = json.load(open(tmp_path / "omr" / "chunk_0001.heard.reader.json", encoding="utf-8"))
    assert rj["measures"][1]["heard"]["k"] >= 1 and "heard" not in rj["measures"][0]
    # every other note as read
    same = lambda rr: sorted((n["start"], n["pitch"]) for n in rr["notes"] if n["pitch"] != 74)  # noqa: E731
    assert same(r2) == same(r)


def test_the_pipeline_keeps_the_reader_s_choice_the_recording_plays(tmp_path, monkeypatch):
    r, args = _system(tmp_path)
    tr = _recording(r, [(0.0, 72), (1.5, 74), (2.0, 76)])
    r2, logs = _hear(r, args, tr, tmp_path, monkeypatch)
    assert r2.get("heard") == 0 and r2["notes"] == r["notes"], logs
    assert not (tmp_path / "omr" / "chunk_0001.heard.musicxml").exists()


def test_a_reading_that_drops_a_chord_the_recording_plays_is_not_chosen():
    """Anomalie bar 5: the first beats' sixteenths and eighths (beamed below
    the staff) read as quarters, the bar overfull (23/4). The 4-beat readings
    get the second half right but each drops one of the first half's chords.
    The recording plays every chord: the reader's reading stays (the alignment
    repairs its timing; a dropped chord would be lost: onset F1 0.614 -> 0.608
    when it was dropped)."""
    def q(chords):
        return [{"onset": str(F(o)), "midi": p, "dur": "1/4"} for o, ps in chords for p in ps]
    G_, E_, Fs, Ds = (67, 71, 79), (64, 71, 76), (66, 71, 78), (63, 66, 75)
    tail = [(64, 67, 76), (60,), (62, 64, 67, 74), (64, 67, 71)]
    best = q([("1/2", G_), ("3/2", E_), ("7/4", G_), ("11/4", Fs), ("15/4", Ds)]
             + list(zip(("17/4", "9/2", "19/4", "5"), tail)))
    drop = q([("1/2", E_), ("3/4", G_), ("7/4", Fs), ("9/4", Ds)] + list(zip(("5/2", "11/4", "3", "13/4"), tail)))
    truth = ([("1/2", G_), ("3/4", E_), ("1", G_), ("3/2", Fs), ("2", Ds)]
             + list(zip(("5/2", "11/4", "3", "13/4"), tail)))
    audio = {}
    for o, ps in truth:
        for p in ps:
            audio.setdefault(p, []).append(T0 + float(F(o)) * SPQ)
    audio = {p: np.array(sorted(v)) for p, v in audio.items()}
    win = float(np.clip(RD.WIN_Q * SPQ, RD.WIN_MIN, RD.WIN_MAX))
    sc = RD.score_bar([(best, F(23, 4)), (drop, F(4))], T0, T0 + 4 * SPQ, 4.0, audio, win)
    assert sc[1][0] < sc[0][0] - 3       # it fits the recording far better ...
    assert sc[1][3] == 3                 # ... but drops the reader's chord (3 notes)
    assert RD.decide(sc, [15.0, 16.0]) is None


# ----------------------------------------------------------------------------- real bars, as the pipeline saw them
# (each reading's struck notes, the recording's window and onsets: work/omr/readings.json of the bench run)
def _real(readings, costs, window, audio):
    rd = [([{"onset": o, "midi": p} for o, ps in notes for p in ps], F(L)) for notes, L in readings]
    t0, t1, win, nominal = window
    sc = RD.score_bar(rd, t0, t1, nominal, {p: np.array(v) for p, v in audio.items()}, win)
    return RD.decide(sc, costs), sc


def test_ballade_bar_191_left_hand_on_the_beats_as_played():
    """Ballade bar 191 (Meno mosso, 6/4): the left hand's D's (rest, D, D,
    rest, D, D) were read on the off-beats; the recording plays them on the
    beats, as printed: the reading with them there is taken."""
    tail = [("3", (60, 62)), ("4", (38, 62)), ("9/2", (66, 66)), ("5", (38, 70)), ("11/2", (69,))]
    readings = [([("0", (50,)), ("1/2", (38,)), ("3/2", (38,))] + tail, "6"),
                ([("0", (50,)), ("1/2", (38,)), ("3/2", (38,)), ("3", (60, 60)), ("4", (38, 62, 62)),
                  ("19/4", (66, 66)), ("5", (38, 70)), ("11/2", (69,))], "6"),
                ([("0", (50,)), ("1", (38,)), ("3/2", (38,))] + tail, "6"),
                ([("0", (50,)), ("1", (38,)), ("2", (38,))] + tail, "6")]
    audio = {50: [447.6564], 38: [448.304, 449.0171, 450.8809, 451.416], 60: [450.5634], 62: [450.8642],
             66: [451.1334], 70: [451.3821], 69: [451.6195]}
    k, sc = _real(readings, [30.02, 30.607, 31.104, 31.104], (447.6588, 451.8587, 0.35, 6.0), audio)
    assert k == 3, sc


def test_ballade_bar_187_an_arpeggio_played_with_rubato_keeps_the_reader_s_choice():
    """Ballade bar 187: the plain eighth arpeggio (right) is played with
    rubato; a wrong reading (its 2nd and 3rd notes later) fits the recording
    a little better, but the reader's notes are heard near their places too:
    the recording does not contradict the reader, its choice stays."""
    tail = [("3/2", (58,)), ("2", (62,)), ("5/2", (58,)), ("3", (65, 74)), ("7/2", (62, 70)), ("4", (58, 74)),
            ("9/2", (55, 82)), ("5", (50, 81)), ("11/2", (43, 79))]
    readings = [([("0", (43, 74)), ("1/2", (50,)), ("1", (55,))] + tail, "6"),
                ([("0", (43, 74)), ("1", (50,)), ("5/4", (55,))] + tail, "6"),
                ([("0", (43, 74)), ("1/4", (50,)), ("5/4", (55,))] + tail, "6")]
    audio = {74: [433.0157, 435.6956], 43: [433.0318, 436.5602], 62: [433.0349, 434.3369, 435.3459],
             50: [433.5764, 436.304], 55: [433.8515, 436.0066], 58: [434.0855, 434.588, 435.7261], 70: [435.3462],
             82: [436.0022], 81: [436.2603], 79: [436.5465]}
    k, sc = _real(readings, [0.6, 1.0, 1.0], (433.0514, 436.8393, 0.35, 6.0), audio)
    assert sc[1][0] < sc[0][0] and k is None, sc


def test_delusion_bar_26_a_reading_dropping_a_printed_chord_is_not_chosen():
    """Delusion bar 26 (printed 27, 7/8): on beat 3 the left hand's G#3 and the
    right hand's G#4-G#5 (tied over). The transcription hears only the G#5;
    a reading that drops G#3 and G#4 and strikes G#5 there fits it better.
    The recording can say a note is there, not that it isn't: a reading that
    drops one of the reader's notes is never taken."""
    head = [("0", (59, 75, 78)), ("1/2", (54,)), ("1", (61, 71, 83)), ("3/2", (63,))]
    tail = [("5/2", (52, 80)), ("3", (59, 66, 78))]
    readings = [(head + [("2", (56, 68))] + tail, "7/2"),
                (head + [("2", (80,))] + tail, "7/2"),
                (head + [("2", (56, 80))] + tail, "7/2")]
    audio = {78: [36.0119, 36.3709, 37.0476], 61: [36.3661], 75: [36.3661], 83: [36.3681, 36.71], 63: [36.5134],
             80: [36.7048], 71: [36.7105, 37.0614], 59: [37.0531, 37.3804]}
    k, sc = _real(readings, [13.0, 14.169, 14.756], (36.016, 37.2049, 0.2038, 3.5), audio)
    assert sc[1][0] < sc[0][0] - 1.5 and sc[1][3] == 2       # it fits better, dropping two notes ...
    assert k is None, sc                                     # ... so it is not taken


def test_hisaishi_bar_22_the_tied_eighth_and_the_sixteenths_as_played():
    """Hisaishi bar 22 (4/4): after the eighths, Bb5 on beat 3 tied over, then
    two sixteenths on 3 1/2 and 3 3/4; the reader had them as triplets (19/6,
    10/3). The recording plays them where printed: that reading is taken."""
    head = [("0", (41, 63, 68, 73)), ("1/2", (49, 73)), ("1", (53, 65, 73)), ("3/2", (56, 58, 65, 73)),
            ("2", (75,))]
    readings = [(head + [("5/2", (73,)), ("19/6", (70,)), ("10/3", (72,))], "4"),
                (head + [("3", (73,)), ("11/3", (70,)), ("23/6", (72,))], "4"),
                (head + [("5/2", (73,)), ("7/2", (70,)), ("15/4", (72,))], "4")]
    audio = {68: [56.155, 57.4831, 58.062, 58.7185], 63: [56.166], 41: [56.1745],
             73: [56.2197, 56.5048, 56.8326, 57.1539, 57.8064, 58.1434], 53: [56.3492, 56.8322, 57.1547, 57.8097],
             49: [56.5102, 56.7024, 58.3654], 65: [57.1537, 57.9701], 58: [57.1542], 56: [57.1542], 75: [57.4837],
             70: [57.9744, 58.4637], 72: [58.6274]}
    k, sc = _real(readings, [7.5, 9.737, 10.0], (56.1757, 58.8047, 0.35, 4.0), audio)
    assert k == 2, sc


def test_gymnopedie_bar_56_d_on_beat_2_as_played():
    """Gymnopédie bar 56 (system 9, its second bar as read): a stem with an
    accent was read as a barline, cutting the 3/4 bar in two; the reader made
    the 2-beat half add up by pushing D5 from beat 2 to beat 3. The recording
    plays D on beat 2: the reading with the half as printed (2 beats, D on
    beat 2) is taken, and the sheet check then joins the halves."""
    chord = ("0", (59, 62, 66, 73))
    readings = [([chord, ("2", (74,))], "3"), ([chord, ("1", (74,))], "2"), ([chord, ("1", (74,))], "3")]
    k, sc = _real(readings, [5.5, 6.0, 6.085], (139.8687, 141.1308, 0.2524, 3.0), {74: [140.255]})
    assert k == 1, sc
