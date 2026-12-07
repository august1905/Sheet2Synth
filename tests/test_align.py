"""Synthetic score-informed alignment. A 16-bar score and a simulated
performance with tempo drift, rubato, chord asynchrony, velocities and pedal,
plus everything the sheet must win against: a channel intro before the sheet
appears, a backing track (very high / low notes, short ghosts), an unplayed
note, an OMR 1-semitone misread (takes the played pitch) and an OMR-missed
8va run. The transcriber is
stubbed. Rule: the sheet decides every note; the audio decides timing, length,
loudness and pedal."""
import json
from collections import Counter

import mido
import numpy as np
import pytest

from sheet2synth import align, audio, pipeline

BARS = 16
T0 = 3.0          # first downbeat in the audio
SHEET_AT = 2.6    # the video shows the sheet from here


def make_score(seed=1):
    rng = np.random.default_rng(seed)
    notes, meta = [], []
    mel = 74
    for m in range(BARS):
        meta.append({"start": 4.0 * m, "len": 4.0, "chunk": m // 4})
        root = [48, 53, 55, 50, 45, 52, 47, 55][m % 8]
        for k in range(8):  # RH eighths, random walk
            mel = int(np.clip(mel + rng.choice([-3, -2, -1, 1, 2, 3, 5]), 67, 86))
            notes.append({"start": 4.0 * m + 0.5 * k, "dur": 0.5, "pitch": mel, "hand": "R",
                          "measure": m})
        for k, iv in enumerate([0, 7, 12, 7]):  # LH: bass + broken chord
            notes.append({"start": 4.0 * m + k, "dur": 1.0, "pitch": root + iv, "hand": "L",
                          "measure": m})
        notes.append({"start": 4.0 * m, "dur": 2.0, "pitch": root + 16, "hand": "L",
                      "measure": m})
    return notes, meta


def beat_time(b, t0=T0):
    """Tempo drifts from 0.50 to 0.62 s/beat with rubato on top."""
    g = np.arange(0, 4 * BARS + 2, 0.01)
    d = 0.50 + 0.12 * g / (4 * BARS) + 0.04 * np.sin(g / 2.3)
    tau = t0 + np.concatenate([[0], np.cumsum(d[:-1] * 0.01)])
    return np.interp(b, g, tau)


def perform(notes, skip, octave, seed=2):
    """The piano part as played (8va run an octave up, `skip` not played) plus
    intro and backing-track junk. Returns (transcription, {note: (onset, pitch)})."""
    rng = np.random.default_rng(seed)
    tn, truth = [], {}
    for i, n in enumerate(notes):
        if i == skip:
            continue
        on = float(beat_time(n["start"]) + np.clip(rng.normal(0, 0.012), -0.025, 0.025))
        off = float(beat_time(n["start"] + n["dur"]) - 0.03 + rng.normal(0, 0.01))
        p = n["pitch"] + (12 if i in octave else 0)
        tn.append((on, max(off, on + 0.05), p, int(rng.integers(60, 100))))
        truth[i] = (on, p)
    junk = [(0.2 + 0.25 * k, 0.4 + 0.25 * k, [60, 64, 67, 72, 48][k % 5], 70)  # channel intro
            for k in range(5)]
    for t in np.arange(T0, float(beat_time(64)), 1.37):  # backing track, far outside the piano
        junk += [(float(t), float(t) + 0.3, 103, 90), (float(t) + 0.4, float(t) + 0.6, 26, 85)]
    ps = Counter(n["pitch"] for n in notes)
    for t in np.arange(T0 + 0.6, float(beat_time(64)), 2.9):  # short ghosts at sheet pitches
        p = next(q for q in sorted(ps) if all(abs(x[0] - t) > 0.5 for x in tn if x[2] == q))
        junk.append((float(t), float(t) + 0.03, p, 25))
    pedal = [(0.3, 1.5)] + [(float(beat_time(4 * m) + 0.05), float(beat_time(4 * m + 4) - 0.02))
                            for m in range(BARS)]
    return {"notes": sorted(tn + junk), "pedal": pedal, "rolls": None}, truth


@pytest.fixture(scope="module")
def case():
    notes, meta = make_score()
    skip = next(i for i, n in enumerate(notes) if n["measure"] == 6 and n["hand"] == "R")
    octave = [i for i, n in enumerate(notes) if n["measure"] == 11 and n["hand"] == "R"][:6]
    slip = next(i for i, n in enumerate(notes) if n["measure"] == 9 and n["hand"] == "R")
    tr, truth = perform(notes, skip, octave)
    sheet = [dict(n) for n in notes]
    sheet[slip]["pitch"] -= 1  # OMR misread: the sheet says a semitone lower
    anchors = [(4.0 * m, float(beat_time(4 * m)) - 0.4) for m in range(0, BARS, 4)]
    anchors[0] = (0.0, SHEET_AT)
    res = align.align(sheet, meta, tr, anchors, log=lambda *a: None, timing="performance")
    return dict(notes=sheet, meta=meta, tr=tr, truth=truth, skip=skip, octave=octave,
                slip=slip, anchors=anchors, res=res)


@pytest.fixture(scope="module")
def written(case, tmp_path_factory):
    path = str(tmp_path_factory.mktemp("mid") / "s.mid")
    grid = align.write_midi(case["res"], path, case["meta"], (4, 4))
    return path, grid, align.midi_notes(path)


def test_counts(case):
    st = case["res"]["stats"]
    n = len(case["notes"])
    assert st["matched"] == n - 1  # all but the unplayed note (the misread is matched)
    assert st["misreads_fixed"] == 1
    assert case["res"]["report"]["misreads_fixed"][0]["measure"] == 10
    assert st["octave_shifts"] == 1 and st["octave_shifted_notes"] == 6
    assert st["score_only"] == 1 and st["score_only_by_chord"] == 1
    assert st["audio_only_ignored"] == len(case["tr"]["notes"]) - (n - 1)
    assert len(case["res"]["report"]["octave_shifts"]) == 1
    assert case["res"]["report"]["octave_shifts"][0]["from"]["measure"] == 12


def test_midi_notes_are_the_sheet(case, written):
    _, _, back = written
    fixed = {case["slip"]: 1}  # the OMR misread takes the played pitch
    want = Counter((n["pitch"] + (12 if i in case["octave"] else 0) + fixed.get(i, 0),
                    "RL"[n["hand"] == "L"]) for i, n in enumerate(case["notes"]))
    got = Counter((p, "RL"[ch]) for _, _, p, _, ch in back)
    assert len(back) == len(case["notes"]) and got == want  # one MIDI note per sheet note
    t, p0 = case["truth"][case["slip"]]
    assert any(p == p0 and abs(a + case["res"]["offset"] - t) < 0.005
               for a, _, p, _, _ in back)  # played pitch, exact played time
    lo = min(n["pitch"] for n in case["notes"])
    hi = max(n["pitch"] for n in case["notes"]) + 12
    assert all(lo <= p <= hi for _, _, p, _, _ in back)  # no backing track
    assert min(e - s for s, e, _, _, _ in back) >= 0.05  # no ghost-length notes


def test_lead_in_and_offset(case, written):
    path, _, back = written
    off = case["res"]["offset"]
    d0 = beat_time(1) - beat_time(0)
    assert abs(off - (T0 - d0)) < 0.03  # one beat before the first downbeat
    first = min(a for a, *_ in back)
    assert abs(first - d0) < 0.03
    t, ped = 0.0, []
    for msg in mido.MidiFile(path):
        t += msg.time
        if msg.type == "control_change" and msg.control == 64:
            ped.append((t, msg.channel, msg.value))
    assert min(x[0] for x in ped) >= first - 1e-3  # no intro pedal
    assert len(ped) == 2 * 2 * BARS


def test_onsets_recovered_within_5ms(case, written):
    _, _, back = written
    off = case["res"]["offset"]
    by = {}
    for a, _, p, v, ch in back:
        by.setdefault(p, []).append(a + off)
    for i, (t, p) in case["truth"].items():
        if i == case["slip"]:
            continue
        assert min(abs(np.array(by[p]) - t)) < 0.005, (i, p, t)
    vel = {(round(a, 2), p): v for a, _, p, v in case["tr"]["notes"]}
    same = sum(vel.get((round(a + off, 2), p)) == v for a, _, p, v, _ in back)
    assert same > 0.9 * len(back)


def test_tempo_map_round_trip_1ms(case, written):
    path, grid, back = written
    assert align.placement_error(case["res"]["notes"], back) < 0.001
    mf = mido.MidiFile(path)
    assert mf.ticks_per_beat == 960
    tempos = [m for m in mf.tracks[0] if m.type == "set_tempo"]
    assert len(tempos) == len(grid["tempos"]) >= 4 * BARS
    t = np.linspace(0, grid["times"][-1] - 1e-3, 500)
    assert np.max(np.abs(align.tick_to_time(grid, align.time_to_tick(grid, t)) - t)) < 0.001
    # bar lines land on the performed downbeats
    sig = grid["sigs"]
    bars, tick = [], 0
    for k, (t0, (num, den)) in enumerate(sig):
        end = sig[k + 1][0] if k + 1 < len(sig) else grid["ticks"][-1]
        while tick < end:
            bars.append(tick)
            tick += num * 4 * 960 // den
    bt = align.tick_to_time(grid, bars) + case["res"]["offset"]
    first = int(np.argmin(np.abs(bt - beat_time(0))))
    for m in range(BARS):
        assert abs(bt[first + m] - beat_time(4 * m)) < 0.03, m


def test_unmatched_timing_from_activation():
    """No chord-mate: an unmatched note takes the model's onset activation;
    without activation, the warp."""
    meta = [{"start": 4.0 * m, "len": 4.0} for m in range(4)]
    notes = [{"start": float(b), "dur": 1.0, "pitch": 60 + (b % 5), "hand": "R", "measure": b // 4}
             for b in range(16)]
    notes += [{"start": 5.5, "dur": 0.5, "pitch": 80, "hand": "R", "measure": 1},
              {"start": 9.5, "dur": 0.5, "pitch": 81, "hand": "R", "measure": 2}]
    tn = [(1.0 + 0.5 * b, 1.3 + 0.5 * b, 60 + (b % 5), 70) for b in range(16)]
    R = np.zeros((1200, 88), np.float32)
    R[int(round((1.0 + 0.5 * 5.5 + 0.03) * 100)), 80 - 21] = 0.12  # weak re-strike, 30 ms late
    tr = {"notes": tn, "pedal": [], "rolls": {"onset": R}}
    res = align.align(notes, meta, tr, [(0.0, 0.8)], log=lambda *a: None, timing="performance")
    st = res["stats"]
    assert st["score_only_by_onset"] == 1 and st["score_only_by_warp"] == 1
    got = {x["pitch"]: x["on"] + res["offset"] for x in res["notes"]}
    assert abs(got[80] - (1.0 + 0.5 * 5.5 + 0.03)) < 0.011
    assert abs(got[81] - (1.0 + 0.5 * 9.5)) < 0.03


def test_same_pitch_overlap(tmp_path):
    notes = [{"on": 1.0, "off": 2.0, "pitch": 60, "vel": 70, "hand": "R"},
             {"on": 1.5, "off": 2.5, "pitch": 60, "vel": 80, "hand": "R"},
             {"on": 1.5, "off": 1.7, "pitch": 60, "vel": 50, "hand": "R"}]
    meta = [{"start": 0.0, "len": 4.0}]
    res = {"notes": notes, "pedal": [], "warp": align.Warp([0, 4], [0.5, 2.5])}
    path = str(tmp_path / "o.mid")
    align.write_midi(res, path, meta, (4, 4))
    back = align.midi_notes(path)
    assert len(back) == 2
    assert abs(back[0][1] - 1.5) < 0.001  # first strike released at the re-strike
    assert back[1][3] == 80 and abs(back[1][1] - 2.5) < 0.001


def test_grid_gap_and_compound_meter(tmp_path):
    """6/8, a 20 s stretch the sheet doesn't have (repeat played twice) and a
    fermata: every MIDI beat stays <= DMAX, bars re-sync after the gap and
    the round trip is still < 1 ms."""
    meta = [{"start": 3.0 * m, "len": 3.0} for m in range(12)]
    beats = np.arange(0, 36.5, 0.5)
    times = 2.0 + beats * 0.4
    times[beats >= 18] += 20.0  # gap before bar 7
    times[beats >= 30] += 2.5   # fermata before bar 11
    warp = align.Warp(beats, times)
    notes = [{"on": float(t), "off": float(t) + 0.3, "pitch": 60 + int(b) % 12, "vel": 64,
              "hand": "R" if b % 1 else "L"} for b, t in zip(beats, times)]
    res = {"notes": notes, "pedal": [(5.0, 9.0)], "warp": warp}
    path = str(tmp_path / "g.mid")
    grid = align.write_midi(res, path, meta, (6, 8))
    dur = np.diff(grid["times"]) / (np.diff(grid["ticks"]) / 960)
    assert dur.max() <= align.DMAX + 1e-6
    assert align.placement_error(notes, align.midi_notes(path)) < 0.001
    assert grid["sigs"][0][1] == (6, 8) or grid["sigs"][1][1] == (6, 8)
    # bar 7 (beat 18) starts on a bar line of the MIDI
    bars, tick = [], 0
    for k, (t0, (num, den)) in enumerate(grid["sigs"]):
        end = grid["sigs"][k + 1][0] if k + 1 < len(grid["sigs"]) else grid["ticks"][-1]
        while tick < end:
            bars.append(tick)
            tick += num * 4 * 960 // den
    bt = align.tick_to_time(grid, bars)
    for b in (0, 18, 33):
        assert np.min(np.abs(bt - warp(b))) < 0.002, b


def test_grid_regularizes_omr_bar_lengths():
    """Bar 3 was read as 6.5 beats but lasts two bars in the audio -> two 4/4
    bars; bar 6 is a real 2/4 bar (half a bar of audio) -> stays 2/4."""
    lens = [4, 4, 6.5, 4, 4, 2, 4, 4]
    meta, s = [], 0.0
    for ln in lens:
        meta.append({"start": s, "len": float(ln)})
        s += ln
    real = {2: 8.0, 5: 2.0}  # audio length of each bar in beats (0.5 s each)
    bt, t = [], 1.0
    for i, x in enumerate(meta):
        for k in range(int(np.ceil(x["len"]))):
            bt.append((x["start"] + k, t + k * real.get(i, 4) / x["len"] * 0.5))
        t += real.get(i, 4) * 0.5
    bt.append((s, t))
    grid = align.build_grid(meta, align.Warp(*zip(*bt)), t, (4, 4))
    assert {sg for _, sg in grid["sigs"]} == {(2, 4), (4, 4)}  # lead-in 2/4 and the real 2/4
    bars, tick = [], 0
    for k, (t0, (num, den)) in enumerate(grid["sigs"]):
        end = grid["sigs"][k + 1][0] if k + 1 < len(grid["sigs"]) else grid["ticks"][-1]
        while tick < end:
            bars.append(tick)
            tick += num * 4 * 960 // den
    bt_ = align.tick_to_time(grid, bars)
    for want in (1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 14.0, 16.0):  # every downbeat
        assert np.min(np.abs(bt_ - want)) < 0.002, want


def test_realign_pipeline(case, tmp_path, monkeypatch):
    out = tmp_path / "song"
    work = out / "work"
    work.mkdir(parents=True)
    (work / "audio.m4a").write_bytes(b"")
    sn = {"schema": 1, "title": "Synthetic", "source": "test", "bpm": 110, "key_fifths": 0,
          "time": [4, 4], "split": 60, "notes": case["notes"], "measures": case["meta"],
          "anchors": case["anchors"], "timing": "performance"}
    (work / "score_notes.json").write_text(json.dumps(sn))
    monkeypatch.setattr(audio, "transcribe", lambda *a, **k: case["tr"])
    stages = []
    song = pipeline.realign(str(out), log=lambda *a: None,
                            progress=lambda s, f, d="": stages.append(s))
    assert song["aligned"] and song["notes"] == len(case["notes"])
    assert song["first_bar"] == 0  # MIDI bar 1 is the lead-in, bar 2 is sheet bar 1
    assert abs(song["audio_offset"] - case["res"]["offset"]) < 1e-3
    a = song["align"]
    assert a["matched"] == len(case["notes"]) - 1 and a["octave_shifts"] == 1
    assert a["onset_f1_50ms"] > 0.95 and a["median_abs_err_ms"] < 1
    assert song["audio"] == "work/audio.m4a" and song["files"]["midi"] == "synthesia.mid"
    for f in ("synthesia.mid", "synthesia_quantized.mid", "song.json",
              "work/transcription.mid", "work/align_report.json", "work/transcription.npz"):
        assert (out / f).exists(), f
    order = [s for i, s in enumerate(stages) if i == 0 or stages[i - 1] != s]
    assert order == ["transcribe", "align", "write", "done"]
    rep = json.loads((work / "align_report.json").read_text())
    assert sorted(r["measure"] for r in rep["score_only"]) == [7]  # the unplayed note
    assert [r["measure"] for r in rep["misreads_fixed"]] == [10]
    assert {r["reason"] for r in rep["audio_only"]} >= {"before the sheet appears",
                                                         "no sheet note there"}
    # realign again from the cached transcription: same result
    song2 = pipeline.realign(str(out), log=lambda *a: None)
    assert song2["align"]["matched"] == a["matched"] and song2["created"] == song["created"]


def test_cancel(tmp_path):
    import threading
    ev = threading.Event()
    ev.set()
    args = pipeline.build_parser().parse_args(["nothing.mp4", "-o", str(tmp_path / "x")])
    with pytest.raises(pipeline.Cancelled):
        pipeline.run(args, log=lambda *a: None, cancel=ev)


def _song_dir(case, out):
    work = out / "work"
    work.mkdir(parents=True)
    (work / "audio.m4a").write_bytes(b"")
    sn = {"schema": 1, "title": "Synthetic", "source": "test", "bpm": 110, "key_fifths": 0,
          "time": [4, 4], "split": 60, "notes": case["notes"], "measures": case["meta"],
          "anchors": case["anchors"], "timing": "performance"}
    (work / "score_notes.json").write_text(json.dumps(sn))
    return out


def test_realign_folder_with_brackets(case, tmp_path, monkeypatch):
    """Regression: song folders are named after the video title and titles like
    "Nocturne [Score]" are common; glob read "[Score]" as a character class, so
    realign() found no audio ("no audio in ...")."""
    out = _song_dir(case, tmp_path / "Nocturne Op. 9 [Score]")
    monkeypatch.setattr(audio, "transcribe", lambda *a, **k: case["tr"])
    song = pipeline.realign(str(out), log=lambda *a: None)
    assert song["aligned"] and song["audio"] == "work/audio.m4a"


def test_cancel_during_write_finishes_the_outputs(case, tmp_path, monkeypatch):
    """Regression: a cancel that arrived while the outputs were being written
    left synthesia.mid new but song.json (audio_offset) old, or raised after
    everything was written (the app then kept an unlisted folder)."""
    import threading
    out = _song_dir(case, tmp_path / "song")
    monkeypatch.setattr(audio, "transcribe", lambda *a, **k: case["tr"])
    ev = threading.Event()

    def progress(stage, frac, detail=""):
        if stage == "write":
            ev.set()
    song = pipeline.realign(str(out), log=lambda *a: None, progress=progress, cancel=ev)
    on_disk = json.loads((out / "song.json").read_text(encoding="utf-8"))
    assert on_disk["audio_offset"] == song["audio_offset"] and (out / "player.html").exists()


def test_realign_needs_a_song_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a Sheet2Synth song folder"):
        pipeline.realign(str(tmp_path))


def _bar_lines(grid):
    bars, tick = [], 0
    for k, (t0, (num, den)) in enumerate(grid["sigs"]):
        end = grid["sigs"][k + 1][0] if k + 1 < len(grid["sigs"]) else grid["ticks"][-1]
        while tick < end - 1:
            bars.append(tick)
            tick += num * 4 * 960 // den
    return align.tick_to_time(grid, bars)


def test_grid_one_midi_bar_per_sheet_bar_and_no_spikes():
    """Regression (Sunny "Bar 1 / 131" for 116 sheet bars; 3000 BPM beats in
    Hugo/Sunny): a 35-beat cadenza bar stays one bar, only a bar the OMR read
    as exactly two (missed barline) that also lasts two bars becomes two, a
    4 1/6-beat bar can't drift the bar lines, a final chord held past the
    last barline doesn't add bars, and a degenerate beat in the warp (two
    beats at one time) is evened out without moving any downbeat."""
    lens = [4.0] * 6 + [35.0] + [4.0] * 4 + [8.0] + [4.0] * 3 + [25 / 6] + [4.0] * 2
    secs = {6: 6.9, 11: 4.0}            # audio length of the odd bars (s); others 2 s
    meta, bt, s, t = [], [], 0.0, 1.0
    for i, ln in enumerate(lens):
        meta.append({"start": s, "len": ln})
        d = secs.get(i, 2.0)
        n = int(np.ceil(ln))
        for k in range(n):
            bt.append((s + k, t + d * k / ln))
        s, t = s + ln, t + d
    bt.append((s, t))
    bt = [(b, x) for b, x in bt]
    b2 = meta[2]["start"]               # bar 3: beat 2 squeezed onto beat 3
    bt = [(b, x if b != b2 + 1 else x + 0.49) for b, x in bt]
    warp = align.Warp(*zip(*bt))
    grid = align.build_grid(meta, warp, t + 1.5, (4, 4))
    lines = _bar_lines(grid)
    assert len(lines) == 1 + len(meta) + 1   # lead-in + sheet bars + the missed barline
    assert grid["lead_bars"] == 1
    for i, m in enumerate(meta):
        assert np.min(np.abs(lines - warp(m["start"]))) < 0.002, i
    spq = np.diff(grid["times"]) / (np.diff(grid["ticks"]) / 960)
    med = np.array([np.median(spq[max(0, k - 8):k + 9]) for k in range(len(spq))])
    assert (spq > 0.45 * med).all()          # no beat > ~2x faster than its neighbours
    assert grid["times"][-1] >= t + 1.5 - 0.02   # the held chord is inside the last bar


def test_grid_midi_first_bar_is_sheet_bar_1(case, tmp_path):
    """song.json "first_bar" (sheet number of MIDI bar 1) is 1 for the grid MIDI."""
    out = _song_dir(case, tmp_path / "grid")
    sn = json.loads((out / "work" / "score_notes.json").read_text())
    prog, check = pipeline._hooks(None, None)
    song = pipeline._align_and_write(str(out), sn, None, None, lambda *a: None, prog, check,
                                     created=None, info={}, t_start=0)
    assert not song["aligned"] and song["first_bar"] == 1


def test_note_misplaced_in_its_bar_takes_its_played_time():
    """Regression (Gymnopedie: Audiveris read the bass and the chord of a 3/4 bar
    one after the other, so every chord sat 2 beats late in a 5-beat bar; 16% of
    the notes were then timed by the warp where nothing was played, 77% of
    onsets within 20 ms vs 91% for the model itself). A sheet note not heard
    where the sheet puts it, while its exact pitch is played unexplained inside
    the same bar, takes that played time."""
    meta, notes, s = [], [], 0.0
    lens = [3.0] * 4 + [5.0] + [3.0] * 4
    for i, L in enumerate(lens):
        meta.append({"start": s, "len": L})
        bass, chord = 43 + (i % 2) * 7, [62, 66, 69] if i % 2 else [61, 64, 67]
        notes.append({"start": s, "dur": 3.0, "pitch": bass, "hand": "L", "measure": i})
        at = 3.0 if L == 5.0 else 1.0               # the slip: chord read 2 beats late
        notes += [{"start": s + at, "dur": 2.0, "pitch": p, "hand": "L", "measure": i} for p in chord]
        notes.append({"start": s + 2.0, "dur": 1.0, "pitch": 74 + (i % 3), "hand": "R", "measure": i})
        s += L
    tn, t = [], 2.0
    for i, L in enumerate(lens):                    # performed: always beat 1, 0.7 s/beat
        bass, chord = 43 + (i % 2) * 7, [62, 66, 69] if i % 2 else [61, 64, 67]
        tn.append((t, t + 2.0, bass, 60))
        tn += [(t + 0.7, t + 2.0, p, 55) for p in chord]
        tn.append((t + 1.4, t + 2.0, 74 + (i % 3), 70))
        t += 2.1
    tr = {"notes": sorted(tn), "pedal": [], "rolls": None}
    res = align.align(notes, meta, tr, [(0.0, 1.8)], log=lambda *a: None, timing="performance")
    off = res["offset"]
    slipped = [x for x in res["notes"] if 12.0 <= x["beat"] < 17.0 and x["pitch"] in (61, 64, 67)]
    assert len(slipped) == 3 and all(x["src"] in ("match", "moved") for x in slipped)
    want = 2.0 + 4 * 2.1 + 0.7
    assert all(abs(x["on"] + off - want) < 0.005 for x in slipped)
    assert res["stats"]["moved_in_bar"] >= 1 and res["stats"]["score_only"] == 0


def test_chord_heard_in_place_keeps_its_unheard_note():
    """Regression (Sunny, Ballade, Anomalie: 9-10 % of chord notes sounded
    0.12-0.9 s away from the rest of their chord). The performer adds the same
    pitch elsewhere in the bar; a chord note the model didn't hear must stay with
    its chord, not jump onto that extra note. A whole slipped chord still moves."""
    meta, notes, tn, t = [], [], [], 2.0
    for i in range(8):
        s = 4.0 * i
        meta.append({"start": s, "len": 4.0})
        for k in range(4):
            notes.append({"start": s + k, "dur": 1.0, "pitch": 72 + (k + i) % 5, "hand": "R", "measure": i})
            tn.append((t + 0.5 * k, t + 0.5 * k + 0.4, 72 + (k + i) % 5, 70))
        notes += [{"start": s, "dur": 2.0, "pitch": p, "hand": "L", "measure": i} for p in (48, 52, 55)]
        tn += [(t, t + 0.9, p, 60) for p in (48, 55)]       # 52 (E3) not heard ...
        tn.append((t + 1.25, t + 1.4, 52, 64))               # ... but added later in the bar
        t += 2.0
    tr = {"notes": sorted(tn), "pedal": [], "rolls": None}
    res = align.align(notes, meta, tr, [(0.0, 1.8)], log=lambda *a: None)
    for i in range(8):
        chord = [x for x in res["notes"] if x["beat"] == 4.0 * i and x["hand"] == "L"]
        assert len(chord) == 3
        assert np.ptp([x["on"] for x in chord]) < 0.01, i     # sounds as one chord
        assert [x["src"] for x in chord if x["pitch"] == 52] == ["chord"]
    assert res["stats"]["moved_in_bar"] == 0


def test_tempo_change_beyond_2x_follows_the_video_pace():
    """Regression (Ballade No. 1: Largo intro ~3x slower than the rest; 63% of
    the sheet notes matched, the intro 3%): the frame DTW keeps the local tempo
    within 0.5-2x of one nominal tempo, so it skipped the slow intro. The score
    is now also rendered at the pace the video shows the systems."""
    rng = np.random.default_rng(3)
    meta, notes, tn = [], [], []
    t = 1.0
    for m in range(20):
        meta.append({"start": 4.0 * m, "len": 4.0})
        spb = 1.6 if m < 4 else 0.4
        for k in range(4):
            p = int(rng.integers(60, 80))
            notes.append({"start": 4.0 * m + k, "dur": 1.0, "pitch": p, "hand": "R", "measure": m})
            notes.append({"start": 4.0 * m + k, "dur": 1.0, "pitch": p - 24, "hand": "L", "measure": m})
            tn += [(t, t + 0.8 * spb, p, 70), (t, t + 0.8 * spb, p - 24, 60)]
            t += spb
    starts = {0: 1.0, 4: 1.0 + 16 * 1.6}
    for s in range(8, 20, 4):
        starts[s] = starts[4] + (s - 4) * 4 * 0.4
    anchors = [(4.0 * s, ts - 1.0) for s, ts in sorted(starts.items())]
    tr = {"notes": sorted(tn), "pedal": [], "rolls": None}
    res = align.align(notes, meta, tr, anchors, log=lambda *a: None)
    assert res["stats"]["matched_pct"] >= 95
    intro = [x for x in res["notes"] if x["beat"] < 16]
    assert sum(x["src"] == "match" for x in intro) >= 0.95 * len(intro)


def test_grid_follows_section_meters_and_spreads_a_collapsed_warp():
    """6/4 bars of a section (meta "nominal" 6) are regular 6/4 MIDI bars, not
    split; a stretch where the warp collapsed (4 bars in 30 ms: Ballade coda,
    2467 BPM) is spread so no beat is faster than ~2.2x the piece's tempo."""
    meta, s = [], 0.0
    for i in range(32):
        L = 6.0 if 4 <= i < 16 else 4.0
        meta.append({"start": s, "len": L, "nominal": L})
        s += L
    beats = np.arange(0, s + 1e-9, 1.0)
    times = 1.0 + 0.5 * beats
    c = int(np.searchsorted(beats, meta[18]["start"]))
    t0, t1 = times[c], times[c + 32]                       # 8 bars, 16 s of audio:
    times[c:c + 16] = t0 + np.linspace(0, 0.03, 16)        # the warp puts 4 bars in 30 ms
    times[c + 16:c + 32] = np.linspace(t0 + 0.05, t1, 17)[:-1]   # and stretches the next 4
    times = np.maximum.accumulate(times + np.arange(len(times)) * 1e-6)
    grid = align.build_grid(meta, align.Warp(beats, times), times[-1], (4, 4))
    lines = _bar_lines(grid)
    assert grid["lead_bars"] == 1 and len(lines) == 1 + len(meta)
    for i, m in enumerate(meta):                 # every sheet downbeat is a MIDI bar line
        assert np.min(np.abs(lines - align.Warp(beats, times)(m["start"]))) < 0.002 or 18 <= i <= 25
    sig_at = dict((t / 960, sg) for t, sg in grid["sigs"])
    lead_q = grid["sigs"][1][0] / 960                  # sheet bar 1 starts after the lead-in bar
    assert sig_at.get(lead_q + meta[4]["start"]) == (6, 4)  # the 6/4 section: its signature
    spq = np.diff(grid["times"]) / (np.diff(grid["ticks"]) / 960)
    assert spq.min() > 0.4 * np.median(spq)


def test_missed_tie_is_one_held_note(tmp_path):
    """User's rule: an unheard sheet note of the same pitch and hand that starts
    exactly where the previous such note ends is a tie the OMR missed: merged
    into that note (one held note, its played release), not struck again.
    A same-pitch note that IS played, or that doesn't start exactly at the
    previous one's end, stays a separate note."""
    notes, meta = make_score()
    played_repeat = {"start": 30.0, "dur": 2.0, "pitch": 55 + 16, "hand": "L", "measure": 7}
    tr, truth = perform(notes + [played_repeat], skip=-1, octave=[])
    tie = {"start": 14.0, "dur": 2.0, "pitch": 50 + 16, "hand": "L", "measure": 3}     # F#4 (66) continues
    gap = {"start": 22.5, "dur": 1.0, "pitch": 52 + 16, "hand": "L", "measure": 5}     # 68 ends at 22
    sheet = notes + [played_repeat, tie, gap]
    anchors = [(4.0 * m, float(beat_time(4 * m)) - 0.4) for m in range(0, BARS, 4)]
    anchors[0] = (0.0, SHEET_AT)
    res = align.align(sheet, meta, tr, anchors, log=lambda *a: None, timing="performance")
    assert res["stats"]["ties_merged"] == 1
    assert res["report"]["ties_merged"] == [{"measure": 4, "beat": 3.0, "pitch": "F#4", "hand": "L"}]
    path = str(tmp_path / "t.mid")
    align.write_midi(res, path, meta, (4, 4))
    back = align.midi_notes(path)
    off = res["offset"]
    assert len(back) == len(sheet) - 1
    held = [b for b in back if b[2] == 66 and abs(b[0] + off - beat_time(12)) < 0.05]
    assert len(held) == 1
    assert abs(held[0][1] + off - (beat_time(14) - 0.03)) < 0.06      # its played release
    assert not [b for b in back if b[2] == 66 and abs(b[0] + off - beat_time(14)) < 0.2]
    assert [b for b in back if b[2] == 68 and abs(b[0] + off - beat_time(22.5)) < 0.3]   # kept
    rep = [b for b in back if b[2] == 71 and b[4] == 1
           and beat_time(27.5) < b[0] + off < beat_time(31.5)]           # bar 8, left hand
    assert len(rep) == 2                                                # played twice: two notes


# ------------------------------------------------------------- sheet timing (default)
def test_sheet_timing_plays_the_written_rhythm(case):
    """Default timing: every note at its written beat on one smooth tempo curve
    from the recording. Chords sound together, the rhythm is the sheet's, and the
    curve follows the performer's rubato (beat_time) within ~15 ms even though
    each played note is up to 25 ms early/late."""
    res = align.align(case["notes"], case["meta"], case["tr"], case["anchors"], log=lambda *a: None,
                      time_sig=(4, 4))
    st = res["stats"]
    assert st["timing"] == "sheet" and st["split_chord_pct"] == 0.0 and st["tempo_dev_ms"] < 15
    off = res["offset"]
    by_beat = {}
    for x in res["notes"]:
        by_beat.setdefault((round(x["beat"], 4), x["hand"]), set()).add(round(x["on"], 9))
        assert abs(x["on"] + off - beat_time(x["beat"])) < 0.015, x
    assert all(len(v) == 1 for v in by_beat.values())          # chords exactly together
    assert len(res["notes"]) == len(case["notes"])               # every sheet note, once


def _swing_case(ratio, bars=12, spb=0.5):
    meta, notes, tn = [], [], []
    for m in range(bars):
        meta.append({"start": 4.0 * m, "len": 4.0})
        for k in range(8):
            b = 4.0 * m + 0.5 * k
            p = 72 + (k * 5 + m) % 9
            notes.append({"start": b, "dur": 0.5, "pitch": p, "hand": "R", "measure": m})
            t = 1.0 + spb * (np.floor(b) + (ratio if k % 2 else 0.0))
            tn.append((t, t + 0.2, p, 70))
        notes.append({"start": 4.0 * m, "dur": 4.0, "pitch": 48 + m % 5, "hand": "L", "measure": m})
        tn.append((1.0 + spb * 4 * m, 1.0 + spb * (4 * m + 3.8), 48 + m % 5, 60))
    return notes, meta, {"notes": sorted(tn), "pedal": [], "rolls": None}


def test_swing_is_found_and_played():
    notes, meta, tr = _swing_case(0.66)
    res = align.align(notes, meta, tr, [(0.0, 0.8)], log=lambda *a: None, time_sig=(4, 4))
    assert abs(res["stats"]["swing"] - 0.66) < 0.02
    off = [x for x in res["notes"] if abs(x["beat"] % 1 - 0.5) < 1e-6]
    on = {round(x["beat"]): x["on"] for x in res["notes"] if x["beat"] % 1 == 0 and x["hand"] == "R"}
    for x in off:   # an off-beat eighth sounds 2/3 into its beat, as played
        b = np.floor(x["beat"])
        if b + 1 in on and b in on:
            assert abs((x["on"] - on[b]) / (on[b + 1] - on[b]) - 0.66) < 0.03
    straight = align.align(*_swing_case(0.5)[:2], _swing_case(0.5)[2], [(0.0, 0.8)],
                           log=lambda *a: None, time_sig=(4, 4))
    assert straight["stats"]["swing"] is None


def test_bars_past_the_last_heard_note_keep_the_pieces_tempo():
    """Regression (Skating's ending: the tempo of the last few beats ran on and
    crammed the final bars): written bars nobody is heard playing continue at
    the piece's usual tempo."""
    notes, meta, tr = _swing_case(0.5, bars=12)
    heard_until = 1.0 + 0.5 * 36          # the recording stops after bar 9
    tr["notes"] = [n for n in tr["notes"] if n[0] < heard_until - 0.01]
    res = align.align(notes, meta, tr, [(0.0, 0.8)], log=lambda *a: None, time_sig=(4, 4))
    down = sorted({round(x["on"], 4) for x in res["notes"] if x["beat"] % 4 == 0})
    gaps = np.diff(down)
    assert np.allclose(gaps, 2.0, atol=0.03), gaps                # 4 beats x 0.5 s, to the end


def _misread_case():
    """8 bars of 4/4 at 0.5 s/beat: two 16th chords on beats 1 and 2, then a run
    of 16ths on beats 3-4. Bar 4 is read like Anomalie's bar 22: its grace note
    as a quarter, which pushed the run 3 beats late (a 7-beat bar)."""
    meta, notes, tn, s = [], [], [], 0.0
    for m in range(8):
        L = 7.0 if m == 3 else 4.0
        meta.append({"start": s, "len": L, "nominal": 4.0})
        t0 = 1.0 + 2.0 * m
        for p_written, p_played in ((0, 0), (0.25, 0.25), (1.0, 1.0), (1.25, 1.25)):
            for pc in (60, 64, 67):
                notes.append({"start": s + p_written, "dur": 0.25, "pitch": pc + m % 3, "hand": "R", "measure": m})
                tn.append((t0 + 0.5 * p_played, t0 + 0.5 * p_played + 0.1, pc + m % 3, 70))
        run = [72, 74, 76, 77, 79, 77, 76, 74]
        for k, pc in enumerate(run):
            pw = (5.0 if m == 3 else 2.0) + 0.25 * k
            notes.append({"start": s + pw, "dur": 0.25, "pitch": pc, "hand": "R", "measure": m})
            tn.append((t0 + 0.5 * (2.0 + 0.25 * k), t0 + 0.5 * (2.0 + 0.25 * k) + 0.1, pc, 70))
        notes.append({"start": s, "dur": 4.0 if m != 3 else 7.0, "pitch": 48 + m % 3, "hand": "L", "measure": m})
        tn.append((t0, t0 + 1.8, 48 + m % 3, 60))
        s += L
    return notes, meta, {"notes": sorted(tn), "pedal": [], "rolls": None}


def test_bar_read_with_the_wrong_length_gets_its_rhythm_back():
    """Regression (Anomalie bar 22): a bar the OMR read 3 beats too long played
    as a normal bar: its run moves back by those 3 beats with its written 16ths
    intact, the bar is 4 beats again, later bars follow."""
    notes, meta, tr = _misread_case()
    res = align.align(notes, meta, tr, [(0.0, 0.8)], log=lambda *a: None, time_sig=(4, 4))
    assert res["stats"]["bars_repaired"] == 1
    assert [m["len"] for m in res["meta"]] == [4.0] * 8
    off = res["offset"]
    bar4 = sorted({round(x["beat"] - 12.0, 4) for x in res["notes"] if 12.0 <= x["beat"] < 16.0 and x["hand"] == "R"})
    assert bar4 == [0.0, 0.25, 1.0, 1.25] + [2.0 + 0.25 * k for k in range(8)]
    for x in res["notes"]:                        # everything where it was played
        assert abs(x["on"] + off - (1.0 + 0.5 * x["beat"])) < 0.02, x
    assert all(abs(x["bend"] - x["beat"] - 0.25) < 1e-6 for x in res["notes"] if x["hand"] == "R")


def test_repeated_chord_is_not_a_missed_tie():
    """Regression (Anomalie bar 22): a chord struck twice where the model missed
    some notes of the second one: those notes are struck again, not merged into
    held notes (a tie keeps sounding while the other voices move)."""
    notes, meta, tr = _misread_case()
    tr["notes"] = [n for n in tr["notes"] if not (n[2] == 64 and abs((n[0] - 1.0) % 2.0 - 0.125) < 1e-6)]
    res = align.align(notes, meta, tr, [(0.0, 0.8)], log=lambda *a: None, time_sig=(4, 4))
    assert res["stats"]["ties_merged"] == 0
    second = [x for x in res["notes"] if x["pitch"] == 64 and abs(x["beat"] - 0.25) < 1e-6]
    assert len(second) == 1


def test_three_bars_read_as_one_squeeze_back_without_piling_up():
    """Regression (Skating bar 117): three 3/4 bars read as one 9-beat bar, played
    as one bar of eighths with the key's accidentals missed. The chords found in
    the recording (a semitone off counts) go where they were played; the half
    notes nobody played go between them on the bar's eighth grid (no 16th the
    bar never had), not all onto the bar's last 32nd."""
    s0, xs = 100.0, []
    written = {0: [74], 2: [63, 66, 73, 78], 2.5: [71, 76], 5: [76], 7: [78, 74],
               7.5: [71, 76], 8: [78, 74], 8.5: [71, 76]}
    for p, pcs in written.items():
        for pc in pcs:
            xs.append({"_b0": s0 + p, "beat": s0 + p, "bend": s0 + p + 0.5, "pitch": pc, "hand": "R"})
    played = {2: [63, 66, 73, 78], 2.5: [70, 75], 7: [78, 73], 7.5: [70, 75], 8: [78, 73], 8.5: [70, 75]}
    at = {2: 0.0, 2.5: 0.5, 7: 1.0, 7.5: 1.5, 8: 2.0, 8.5: 2.5}  # beats, at 0.3 s/beat
    ton, tp = [], []
    for p, pcs in played.items():
        for pc in pcs:
            ton.append(10.0 + 0.3 * at[p])
            tp.append(pc)
    newpos, times, offgrid = align._reposition_bar(xs, s0, 9.0, 3.0, 10.0, 10.9, np.array(ton), np.array(tp))
    for p, q in at.items():
        assert newpos[p] == q, (p, newpos)
    assert newpos[0] == 0.0                       # the unplayed downbeat stays the downbeat
    assert newpos[5] == 0.5                       # no room on the eighth grid: with the chord before
    assert offgrid == 0 and max(newpos.values()) <= 2.5


def test_a_note_matched_far_across_its_bar_keeps_its_written_place():
    """Regression (Anomalie bar 13, season bar 1): a sheet note not heard on its
    beat, matched to the same pitch played 2 1/2 beats later in the bar (another
    voice's note), stays on its written beat: a misread voice is a beat off at
    most."""
    notes, meta, tr = _misread_case()
    t_bar1 = 1.0 + 2.0                            # bar 2 (index 1) starts here
    tr["notes"] = [n for n in tr["notes"] if not (n[2] == 49 and abs(n[0] - t_bar1) < 1e-6)]
    tr["notes"] = sorted(tr["notes"] + [(t_bar1 + 0.5 * 2.5, t_bar1 + 0.5 * 2.5 + 0.3, 49, 60)])
    res = align.align(notes, meta, tr, [(0.0, 0.8)], log=lambda *a: None, time_sig=(4, 4))
    bass = [x for x in res["notes"] if x["pitch"] == 49 and x["hand"] == "L" and 4.0 <= x["_b0"] < 8.0]
    assert len(bass) == 1 and abs(bass[0]["beat"] - 4.0) < 1e-6, bass


def test_a_closing_vamp_matched_to_its_first_bars_does_not_cram_the_bars_before():
    """Regression (Skating bars 137-140): the last page played as a vamp, its
    bars matched to the first vamp bars heard, so the unplayed bars before them
    had a few tenths of a second. Those last matches are dropped (they are near
    the end: the last 6% of the piece), and the bars keep the piece's tempo."""
    pb = list(np.arange(0.0, 200.0, 0.5))                 # 0.5 s a beat
    pt = [0.5 * b for b in pb]
    pb += [203.0, 206.0]                                   # 9 beats in 0.5 s
    pt += [100.2, 100.35]
    tail = list(np.arange(209.0, 221.0, 0.5))
    pb += tail
    pt += [100.5 + 0.5 * (b - 209.0) for b in tail]
    pb, pt = np.array(pb), np.array(pt)
    pw = np.ones(len(pb))
    kb, kt = align.fit_tempo(pb, pt, pw, -1.0, 222.0)
    keep = align._drop_sparse_rushes(pb, pt, pw, kb, kt)
    assert keep is not None
    assert not keep[pb > 200.0].any() and keep[pb < 199.0].all()


def test_a_note_the_reader_is_sure_of_keeps_its_pitch(case):
    """The same slip, but the homemade reader read that note's pitch with high
    confidence: the note heard a semitone away (another instrument, an
    overtone) does not change it; an unsure reading still takes the played
    pitch."""
    for conf, fixed in ((0.97, 0), (0.6, 1)):
        sheet = [dict(n) for n in case["notes"]]
        sheet[case["slip"]]["pconf"] = conf
        res = align.align(sheet, case["meta"], case["tr"], case["anchors"], log=lambda *a: None,
                          timing="performance")
        assert res["stats"]["misreads_fixed"] == fixed
        assert res["stats"]["misreads_refused"] == 1 - fixed
        assert [x["pconf"] for x in res["report"]["misreads_refused"]] == [conf] * (1 - fixed)
        slip = case["notes"][case["slip"]]
        x = next(x for x in res["notes"] if abs(x["beat"] - slip["start"]) < 1e-6
                 and x["pitch"] in (slip["pitch"], slip["pitch"] + 1) and x["hand"] == slip["hand"])
        assert x["pitch"] == slip["pitch"] + fixed
