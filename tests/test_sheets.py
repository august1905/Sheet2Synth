"""Sheet-music files as input: PDF / images (OMR), MusicXML and MIDI (read
directly), with an optional performance recording (--recording).

Fast by default: Audiveris and the transcription model are replaced by stubs.
The tests that run the real ones (and use the local _dev/qa2 material) need
SHEET2SYNTH_SLOW_TESTS=1."""
import json
import os
import threading
import wave
import zipfile

import cv2
import mido
import numpy as np
import pytest

from sheet2synth import pipeline, score, sheets, video

SLOW = pytest.mark.skipif(not os.environ.get("SHEET2SYNTH_SLOW_TESTS"),
                          reason="runs Audiveris / the transcription model (SHEET2SYNTH_SLOW_TESTS=1)")
QA = os.path.join(os.path.dirname(__file__), "..", "_dev", "qa2", "runs")


# ---------------------------------------------------------------- helpers
def draw_page(n_systems=4, S=20, width=1700, staff_gap=7, system_gap=9, seed=0):
    """A white page with grand-staff systems, barlines and note heads."""
    rng = np.random.default_rng(seed)
    H = int((6 + n_systems * (8 + staff_gap + system_gap)) * S)
    img = np.full((H, width), 255, np.uint8)
    x0, x1 = 3 * S, width - 2 * S
    y = 5 * S
    for _ in range(n_systems):
        tops = [y, y + (4 + staff_gap) * S]
        for t in tops:
            for k in range(5):
                cv2.line(img, (x0, t + k * S), (x1, t + k * S), 0, 2)
            for x in range(x0 + 6 * S, x1 - 2 * S, 4 * S):
                cy = int(t + S * rng.integers(0, 9) / 2)
                cv2.ellipse(img, (x, cy), (int(0.62 * S), int(0.42 * S)), -20, 0, 360, 0, -1)
                cv2.line(img, (x + int(0.58 * S), cy), (x + int(0.58 * S), cy - int(3.3 * S)), 0, 2)
        for x in (x0, x0 + (x1 - x0) // 2, x1):
            cv2.line(img, (x, tops[0]), (x, tops[1] + 4 * S), 0, 2)
        y = tops[1] + (4 + system_gap) * S
    return img


def write_xml(path, measures=2, staves=2, fifths=1, beats=4, notes_per_bar=4, pitch0=67):
    """A minimal Audiveris-like MusicXML: one piano part with `staves` staves."""
    div = 1
    body = []
    for m in range(measures):
        attrs = ""
        if m == 0:
            clefs = "".join(f'<clef number="{s + 1}"><sign>{"G" if s == 0 else "F"}</sign>'
                            f'<line>{2 if s == 0 else 4}</line></clef>' for s in range(staves))
            attrs = (f"<attributes><divisions>{div}</divisions><key><fifths>{fifths}</fifths></key>"
                     f"<time><beats>{beats}</beats><beat-type>4</beat-type></time>"
                     f"<staves>{staves}</staves>{clefs}</attributes>")
        notes = []
        for s in range(staves):
            if s:
                notes.append(f"<backup><duration>{beats}</duration></backup>")
            for k in range(notes_per_bar):
                p = pitch0 + k - 24 * s
                step, alter, octv = _spell(p)
                notes.append(f"<note><pitch><step>{step}</step>{alter}<octave>{octv}</octave></pitch>"
                             f"<duration>{beats // notes_per_bar}</duration><voice>{1 + 4 * s}</voice>"
                             f"<type>quarter</type><staff>{s + 1}</staff></note>")
        body.append(f'<measure number="{m + 1}">{attrs}{"".join(notes)}</measure>')
    xml = ('<?xml version="1.0" encoding="UTF-8"?><score-partwise version="3.1"><part-list>'
           '<score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
           f'<part id="P1">{"".join(body)}</part></score-partwise>')
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml)
    return path


def _spell(p):
    names = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
    alter = "<alter>1</alter>" if p % 12 in (1, 3, 6, 8, 10) else ""
    return names[p % 12], alter, p // 12 - 1


TINY = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Tiny Test</work-title></work>
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes><divisions>2</divisions><key><fifths>-1</fifths></key>
        <time><beats>3</beats><beat-type>4</beat-type></time><staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef></attributes>
      <direction placement="above"><direction-type><words>Allegro</words></direction-type><sound tempo="72"/></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
      <backup><duration>2</duration></backup>
      <note><rest/><duration>2</duration><voice>5</voice><staff>2</staff></note>
    </measure>
    <measure number="1">
      <harmony><root><root-step>F</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><tie type="start"/><voice>1</voice><type>half</type><staff>1</staff><notations><tied type="start"/></notations></note>
      <note><chord/><pitch><step>A</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>half</type><staff>1</staff></note>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>2</duration><tie type="stop"/><voice>1</voice><type>quarter</type><staff>1</staff><notations><tied type="stop"/></notations></note>
      <backup><duration>6</duration></backup>
      <note><pitch><step>F</step><octave>3</octave></pitch><duration>6</duration><voice>5</voice><type>half</type><dot/><staff>2</staff></note>
    </measure>
    <measure number="2">
      <direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit><beat-unit-dot/><per-minute>60</per-minute></metronome></direction-type><sound tempo="90"/></direction>
      <note><grace/><pitch><step>G</step><octave>5</octave></pitch><voice>1</voice><type>eighth</type><staff>1</staff></note>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>6</duration><voice>1</voice><type>half</type><dot/><staff>1</staff></note>
      <backup><duration>6</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>6</duration><voice>5</voice><type>half</type><dot/><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"""


def make_midi(path, bars=24, tpb=384, names=("Piano", "Piano"), tempo_change=True, one_track=False):
    """A two-hand 3/4 piece: RH quarter notes high, LH dotted halves low, a
    tempo change at bar 9, sustain pedal per bar. Slightly off-grid (played)."""
    mf = mido.MidiFile(ticks_per_beat=tpb)
    t0 = [(0, mido.MetaMessage("time_signature", numerator=3, denominator=4)),
          (0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120)))]
    if tempo_change:
        t0.append((8 * 3 * tpb, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(90))))
    rh, lh = [], []
    rng = np.random.default_rng(1)
    for b in range(bars):
        for k in range(3):
            a = (b * 3 + k) * tpb + int(rng.integers(-6, 7)) + 6
            p = 72 + (b * 3 + k) % 8
            rh += [(a, mido.Message("note_on", note=p, velocity=60 + k * 10, channel=0)),
                   (a + int(0.8 * tpb), mido.Message("note_off", note=p, velocity=0, channel=0))]
        a = b * 3 * tpb
        p = 43 + b % 5
        ch = 0 if one_track else 1
        lh += [(a, mido.Message("note_on", note=p, velocity=55, channel=ch)),
               (a + 3 * tpb - 10, mido.Message("note_off", note=p, velocity=0, channel=ch)),
               (a + 2, mido.Message("control_change", control=64, value=127, channel=ch)),
               (a + 3 * tpb - 20, mido.Message("control_change", control=64, value=0, channel=ch))]
    groups = [t0, rh + lh] if one_track else [t0, rh, lh]
    for i, ev in enumerate(groups):
        tr = mido.MidiTrack()
        if i and not one_track:
            tr.append(mido.MetaMessage("track_name", name=names[i - 1], time=0))
        last = 0
        for t, m in sorted(ev, key=lambda e: (e[0], e[1].type != "note_off")):
            tr.append(m.copy(time=t - last))
            last = t
        mf.tracks.append(tr)
    mf.save(path)
    return path


def midi_notes(path):
    """[(on_s, off_s, pitch, vel)] of a MIDI file in seconds (its tempo map)."""
    t, on, out = 0.0, {}, []
    for msg in mido.MidiFile(path):
        t += msg.time
        if msg.type == "note_on" and msg.velocity:
            on.setdefault(msg.note, []).append((t, msg.velocity))
        elif msg.type in ("note_on", "note_off") and on.get(msg.note):
            a, v = on[msg.note].pop(0)
            out.append((round(a, 6), round(t, 6), msg.note, v))
    return sorted(out)


def write_wav(path, seconds=1.0, sr=16000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        y = (0.1 * np.sin(np.arange(int(sr * seconds)) * 2 * np.pi * 440 / sr) * 32767).astype("<i2")
        w.writeframes(y.tobytes())
    return str(path)


def args_for(argv):
    return pipeline.build_parser().parse_intermixed_args(argv)


# ---------------------------------------------------------------- kinds / CLI
@pytest.mark.parametrize("src, kind", [
    ("https://www.youtube.com/watch?v=abc", "youtube"), ("youtu.be/abc", "youtube"),
    ("C:\\x\\Gymnopédie.mp4", "video"), ("a.webm", "video"), ("score.PDF", "pdf"),
    ("p1.png", "image"), ("p.JPEG", "image"), ("scan.tif", "image"), ("p.webp", "image"),
    ("s.musicxml", "musicxml"), ("s.xml", "musicxml"), ("s.mxl", "musicxml"),
    ("s.mid", "midi"), ("s.MIDI", "midi"), ("r.mp3", "audio"), ("r.m4a", "audio"),
    ("r.opus", "audio"), ("r.flac", "audio"), ("whatever", "unknown"), ("", "unknown")])
def test_source_kind(src, kind):
    assert pipeline.source_kind(src) == kind


def test_extension_constants():
    assert ".pdf" in pipeline.SHEET_EXTS and ".mxl" in pipeline.MUSICXML_EXTS
    assert set(pipeline.IMAGE_EXTS) >= {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    assert set(pipeline.AUDIO_EXTS) >= {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac"}
    assert ".mid" in pipeline.MIDI_EXTS and not set(pipeline.SHEET_EXTS) & set(pipeline.AUDIO_EXTS)


def test_pages_and_recording_parse():
    a = args_for(["p1.png", "-o", "o", "p2.png", "p3.pdf", "--recording", "r.mp3"])
    assert a.source == "p1.png" and a.more == ["p2.png", "p3.pdf"] and a.recording == "r.mp3"
    a = pipeline.build_parser().parse_args(["p1.png", "p2.png", "-o", "o"])  # the app's form
    assert a.source == "p1.png" and a.more == ["p2.png"] and a.recording is None


def _exit(argv):
    with pytest.raises(SystemExit) as e:
        pipeline.main(argv)
    return e.value.code


@pytest.mark.parametrize("argv, msg", [
    (["{d}/take.mp3"], "error: an audio file needs sheet music: use it as --recording"),
    (["{d}/v.mp4", "{d}/p.png"], "error: more files after the source are only for sheet pages"),
    (["{d}/s.mid", "{d}/p.png"], "error: more files after the source are only for sheet pages"),
    (["{d}/p.png", "{d}/s.mid"], "error: not a PDF or an image page"),
    (["{d}/v.mp4", "--recording", "{d}/take.mp3"], "error: --recording goes with sheet-music files"),
    (["{d}/s.mid", "--recording", "{d}/p.pdf"], "error: --recording must be a YouTube link"),
    (["{d}/missing.pdf"], "error: sheet file not found"),
])
def test_bad_inputs_one_line_and_no_folder(tmp_path, argv, msg):
    for n in ("take.mp3", "v.mp4", "p.png", "s.mid", "p.pdf"):
        (tmp_path / n).write_bytes(b"x")
    out = tmp_path / "out"
    code = _exit([a.format(d=tmp_path) for a in argv] + ["-o", str(out)])
    assert code.startswith(msg) and "\n" not in code
    assert not out.exists()


# ---------------------------------------------------------------- pages
def test_skew_angle_and_rotate():
    page = draw_page(3)
    tilted = sheets.rotate(page, 2.0)
    a = sheets.skew_angle(video.binarize(tilted))
    assert abs(a + 2.0) < 0.15
    assert sheets.skew_angle(video.binarize(page)) == 0.0


def test_flatten_light():
    page = draw_page(2)
    assert sheets.flatten_light(page) is page          # evenly lit: untouched
    h, w = page.shape
    shade = (0.55 + 0.45 * np.linspace(0, 1, w))[None, :] * np.ones((h, 1))
    dim = (page * shade).astype(np.uint8)
    flat = sheets.flatten_light(dim)
    paper = flat[page == 255]
    assert np.percentile(paper, 5) > 225                 # the dark side is paper again
    assert flat[page == 0].mean() < 80                   # ink stays ink


def test_whiten_grainy_paper():
    """Regression (photographed Gymnopédie page 3): grey paper with heavy grain
    made Audiveris find no staff lines at all; the paper must come out white."""
    page = draw_page(2)
    rng = np.random.default_rng(0)
    photo = np.clip(page * (226 / 255) + rng.normal(0, 20, page.shape), 0, 255).astype(np.uint8)
    w = sheets.whiten(photo)
    assert np.mean(w[page == 255] == 255) > 0.95 and w[page == 0].mean() < 60
    clean = sheets.whiten(page)
    assert clean[page == 255].min() == 255 and clean[page == 0].max() == 0


def test_photo_page_is_straightened_scaled_and_split(tmp_path):
    """A skewed, small (interline 12 px), unevenly lit page -> 4 systems at
    ~20 px interline."""
    page = draw_page(4, S=20)
    photo = sheets.rotate(page, 1.8)
    photo = cv2.resize(photo, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    h, w = photo.shape
    photo = (photo * (0.6 + 0.4 * np.linspace(0, 1, w))[None, :]).astype(np.uint8)
    p = tmp_path / "Gymnopédie 🎹 page.jpg"
    from PIL import Image
    Image.fromarray(photo).save(str(p), quality=90)
    srcs = list(sheets.iter_pages([str(p)]))
    assert len(srcs) == 1 and sheets.count_pages([str(p)]) == 1
    pg = sheets.prepare_page(srcs[0], 2)
    assert abs(pg.angle + 1.8) < 0.2
    assert 11 < pg.interline < 13 and 1.5 < pg.scale < 1.8
    assert len(pg.boxes) == 4
    S = [s["S"] for s in pg.staves]
    assert 18.5 < np.median(S) < 21.5
    for c in pg.crops():
        assert c.shape[0] > 15 * 20 and c.shape[1] > 60 * 20


def test_pdf_pages_render_at_20px(tmp_path):
    pytest.importorskip("pypdfium2")
    from PIL import Image
    pages = [Image.fromarray(draw_page(n, seed=n)) for n in (3, 2)]
    pdf = tmp_path / "Satie é.pdf"
    pages[0].save(str(pdf), save_all=True, append_images=pages[1:], resolution=300)
    assert sheets.count_pages([str(pdf)]) == 2
    got = [sheets.prepare_page(s, 2) for s in sheets.iter_pages([str(pdf)])]
    assert [len(p.boxes) for p in got] == [3, 2]
    for p in got:
        assert abs(np.median([s["S"] for s in p.staves]) - 20) < 1.0
        assert 1.8 < p.scale < 2.2          # probe at 150 dpi, page drawn at 300


def test_rgba_and_16bit_images_load_on_white(tmp_path):
    from PIL import Image
    a = np.zeros((40, 60, 4), np.uint8)
    a[10:20, 10:50] = (0, 0, 0, 255)          # black ink, the rest transparent
    Image.fromarray(a, "RGBA").save(tmp_path / "t.png")
    g = sheets._image_frames(str(tmp_path / "t.png"))[0]
    assert g[0, 0] == 255 and g[15, 20] == 0
    Image.fromarray((np.arange(40 * 60).reshape(40, 60) * 20).astype(np.uint16)).save(tmp_path / "d.tif")
    g = sheets._image_frames(str(tmp_path / "d.tif"))[0]
    assert g.dtype == np.uint8 and g.max() == 255


# ---------------------------------------------------------------- pipeline: pages (OMR stubbed)
@pytest.fixture
def fake_omr(tmp_path, monkeypatch):
    """omr.run / omr.read stub (whichever engine runs): every system image
    'reads' as two bars of a small piece."""
    xml = write_xml(str(tmp_path / "omr_stub.musicxml"))
    seen = []

    def run(images, out_dir, log=print, check=None, progress=None, **k):
        os.makedirs(out_dir, exist_ok=True)
        for p in images:
            assert os.path.isfile(p)
            seen.append(p)
        if progress:
            progress(len(images), len(images))
        return {p: [xml] for p in images}
    monkeypatch.setattr(pipeline.omr, "run", run)
    monkeypatch.setattr(pipeline.omr, "read", run)
    monkeypatch.setattr(pipeline.omr, "reader_available", lambda: True)
    return seen


def test_pages_pipeline(tmp_path, fake_omr):
    from PIL import Image
    d = tmp_path / "Satie é 🎹"
    d.mkdir()
    p1, p2 = d / "page 1.png", d / "page 2.jpg"
    Image.fromarray(draw_page(3)).save(str(p1))
    Image.fromarray(sheets.rotate(draw_page(2, seed=3), -1.2)).save(str(p2), quality=92)
    out = d / "out"
    stages = []
    song = pipeline.run(args_for([str(p1), str(p2), "-o", str(out)]),
                        log=lambda s: None, progress=lambda st, f, det="": stages.append(st))
    assert len(fake_omr) == 5                               # 3 + 2 systems, one image each
    assert song["source_kind"] == "image" and song["pages"] == 2
    assert song["more"] == [os.path.abspath(str(p2))] and song["source"] == str(p1)
    assert song["measures"] == 10 and song["notes"] == 5 * 2 * 8
    assert song["thumbnail"] == "work/thumb.jpg" and (out / "work" / "thumb.jpg").stat().st_size
    assert song["bpm"] == pipeline.DEFAULT_BPM and song["time"] == [4, 4] and song["key_fifths"] == 1
    assert song["aligned"] is False and song["audio"] is None and "recording" not in song
    assert (out / "synthesia.mid").exists() and (out / "score.musicxml").exists()
    sn = json.loads((out / "work" / "score_notes.json").read_text())
    assert sn["anchors"] == [] and sn["source_kind"] == "image" and sn["pages"] == 2
    order = [s for i, s in enumerate(stages) if i == 0 or stages[i - 1] != s]
    assert order[:3] == ["download", "frames", "omr"] and order[-1] == "done"
    assert set(order) <= set(pipeline.STAGES)
    assert len(sorted((out / "work" / "chunks").glob("chunk_*.png"))) == 5


def test_pages_bpm_option_and_cancel(tmp_path, fake_omr):
    from PIL import Image
    p = tmp_path / "p.png"
    Image.fromarray(draw_page(2)).save(str(p))
    song = pipeline.run(args_for([str(p), "-o", str(tmp_path / "a"), "--bpm", "72", "--no-guitar"]),
                        log=lambda s: None)
    assert song["bpm"] == 72
    cancel = threading.Event()

    def prog(stage, f, d=""):
        if stage == "frames":
            cancel.set()
    with pytest.raises(pipeline.Cancelled):
        pipeline.run(args_for([str(p), "-o", str(tmp_path / "b")]), log=lambda s: None,
                     progress=prog, cancel=cancel)


def test_failed_sheet_run_leaves_no_folder(tmp_path, monkeypatch):
    from PIL import Image
    p = tmp_path / "p.png"
    Image.fromarray(draw_page(2)).save(str(p))

    def boom(*a, **k):
        raise RuntimeError("OMR crashed")
    monkeypatch.setattr(pipeline.omr, "run", boom)
    monkeypatch.setattr(pipeline.omr, "read", boom)
    out = tmp_path / "out é"
    assert _exit([str(p), "-o", str(out)]) == "error: OMR crashed"
    assert not out.exists()


def _reader_stubs(tmp_path, monkeypatch, fail=(), audiveris=True):
    """omr.read / omr.run stubs: what each was asked to read, in order."""
    xml = write_xml(str(tmp_path / "omr_stub.musicxml"))
    calls = []

    def read(images, out_dir, log=print, progress=None, check=None, state=None):
        assert isinstance(state, dict) and len(images) == 1   # one system at a time, state carried
        state["seen"] = state.get("seen", 0) + 1
        calls.append(("reader", os.path.basename(images[0]), state["seen"]))
        return {p: [] if os.path.basename(p) in fail else [xml] for p in images}

    def run(images, out_dir, log=print, check=None, progress=None, **k):
        calls.extend(("audiveris", os.path.basename(p), None) for p in images)
        return {p: [xml] for p in images}
    monkeypatch.setattr(pipeline.omr, "read", read)
    monkeypatch.setattr(pipeline.omr, "run", run)
    monkeypatch.setattr(pipeline.omr, "find_audiveris", lambda: "Audiveris.exe" if audiveris else None)
    monkeypatch.setattr(pipeline.omr, "reader_available", lambda: True)
    return calls


def test_engine_reader_reads_every_system_in_order_with_its_state(tmp_path, monkeypatch):
    from PIL import Image
    calls = _reader_stubs(tmp_path, monkeypatch)
    p = tmp_path / "p.png"
    Image.fromarray(draw_page(3)).save(str(p))
    song = pipeline.run(args_for([str(p), "-o", str(tmp_path / "out"), "--engine", "reader", "--no-guitar"]),
                        log=lambda s: None)
    assert calls == [("reader", f"chunk_000{i}.png", i) for i in (1, 2, 3)]
    assert song["measures"] == 6


def test_engine_both_has_audiveris_read_the_systems_the_reader_could_not(tmp_path, monkeypatch):
    from PIL import Image
    calls = _reader_stubs(tmp_path, monkeypatch, fail={"chunk_0002.png"})
    p = tmp_path / "p.png"
    Image.fromarray(draw_page(3)).save(str(p))
    song = pipeline.run(args_for([str(p), "-o", str(tmp_path / "out"), "--engine", "both", "--no-guitar"]),
                        log=lambda s: None)
    assert [c[:2] for c in calls] == [("reader", "chunk_0001.png"), ("reader", "chunk_0002.png"),
                                      ("audiveris", "chunk_0002.png"), ("reader", "chunk_0003.png")]
    assert song["measures"] == 6
    # engine reader: nothing is read again; the system is reported failed
    calls = _reader_stubs(tmp_path, monkeypatch, fail={"chunk_0002.png"})
    song = pipeline.run(args_for([str(p), "-o", str(tmp_path / "out2"), "--engine", "reader", "--no-guitar"]),
                        log=lambda s: None)
    assert [c[0] for c in calls] == ["reader"] * 3 and song["measures"] == 4


def test_engine_reader_leaves_a_whole_page_to_audiveris(tmp_path, monkeypatch):
    calls = _reader_stubs(tmp_path, monkeypatch)
    blank = np.full((1100, 850), 255, np.uint8)     # no staves found: the whole page is one chunk
    from PIL import Image
    p = tmp_path / "p.png"
    Image.fromarray(blank).save(str(p))
    pipeline.run(args_for([str(p), "-o", str(tmp_path / "out"), "--engine", "reader", "--no-guitar"]),
                 log=lambda s: None)
    assert calls == [("audiveris", "chunk_0001.png", None)]


# ---------------------------------------------------------------- MusicXML
def test_read_musicxml_details(tmp_path):
    p = tmp_path / "tiny.musicxml"
    p.write_text(TINY, encoding="utf-8")
    d = sheets.read_musicxml(str(p), split=60)
    assert d["title"] == "Tiny Test" and d["key_fifths"] == -1 and d["time"] == (3, 4)
    assert d["tempos"] == [(2.0, 72.0), (6.0, 90.0)]    # <sound tempo>; dotted quarter = 60
    ms = d["measures"]
    assert [(m["start"], m["len"]) for m in ms] == [(0.0, 3.0), (3.0, 3.0), (6.0, 3.0)]  # pickup padded
    notes = [(n["start"], n["dur"], n["pitch"], n["hand"], n["measure"]) for n in d["notes"]]
    assert (2.0, 1.0, 72, "R", 0) in notes                # the pickup, right-aligned
    assert (3.0, 3.0, 77, "R", 1) in notes                # F5 tied half + quarter = one note
    assert (3.0, 2.0, 81, "R", 1) in notes
    assert (3.0, 3.0, 53, "L", 1) in notes and (6.0, 3.0, 48, "L", 2) in notes
    assert (5.875, 0.125, 79, "R", 1) in notes            # grace note just before its main note
    assert len(notes) == 7
    assert ms[1]["chords"] == [(0.0, "F")]


def test_musicxml_hands_single_and_named_parts(tmp_path):
    one = tmp_path / "one.musicxml"
    one.write_text(TINY.replace("<staves>2</staves>", "<staves>1</staves>")
                   .replace('<clef number="2"><sign>F</sign><line>4</line></clef>', "")
                   .replace("<staff>2</staff>", "<staff>1</staff>"), encoding="utf-8")
    d = sheets.read_musicxml(str(one), split=60)
    assert {n["pitch"]: n["hand"] for n in d["notes"]}[53] == "L"   # one staff: split at C4
    assert {n["pitch"]: n["hand"] for n in d["notes"]}[72] == "R"
    assert sheets._name_hand("Piano RH") == "R" and sheets._name_hand("Left Hand") == "L"
    assert sheets._name_hand("Piano") is None


def test_musicxml_round_trip_of_an_omr_score(tmp_path):
    """score.musicxml written by score.write_musicxml reads back with the same notes."""
    xml = write_xml(str(tmp_path / "chunk.musicxml"), measures=3)
    data = score.read_chunk([xml], 2)
    chunks = [{"data": data, "t": 0.0}]
    notes, meta, _ = score.stitch(chunks, (4, 4))
    out = str(tmp_path / "score.musicxml")
    score.write_musicxml(chunks, out, 2, 1, (4, 4), ["treble", "bass"])
    d = sheets.read_musicxml(out)
    key = lambda ns: sorted((n["start"], n["pitch"], n["hand"]) for n in ns)  # noqa: E731
    assert key(d["notes"]) == key(notes) and len(d["measures"]) == len(meta)


def test_musicxml_pipeline_and_mxl(tmp_path):
    p = tmp_path / "Tiny é.musicxml"
    p.write_text(TINY, encoding="utf-8")
    mxl = tmp_path / "tiny.mxl"
    with zipfile.ZipFile(mxl, "w") as z:
        z.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="x/s.xml"/>'
                                             '</rootfiles></container>')
        z.writestr("x/s.xml", TINY)
    for src in (p, mxl):
        out = tmp_path / ("out_" + src.suffix[1:])
        stages = []
        song = pipeline.run(args_for([str(src), "-o", str(out)]), log=lambda s: None,
                            progress=lambda st, f, d="": stages.append(st))
        assert song["source_kind"] == "musicxml" and song["title"] == "Tiny Test"
        assert song["bpm"] == 72 and song["time"] == [3, 4] and song["key_fifths"] == -1
        assert song["notes"] == 7 and song["measures"] == 3 and song["thumbnail"] is None
        assert (out / "score.musicxml").read_text(encoding="utf-8") == TINY
        mf = mido.MidiFile(str(out / "synthesia_quantized.mid"))
        assert [round(mido.tempo2bpm(m.tempo)) for m in mf.tracks[0] if m.type == "set_tempo"] == [72, 90]
        assert "frames" in stages and "omr" in stages and stages[-1] == "done"
        assert not (out / "work" / "chunks").exists()


# ---------------------------------------------------------------- MIDI
def test_read_midi_hands_bars_and_tempo(tmp_path):
    p = make_midi(str(tmp_path / "x.mid"))
    d = sheets.read_midi(p, split=60)
    assert d["time"] == (3, 4) and len(d["measures"]) == 24
    assert {n["hand"] for n in d["notes"] if n["pitch"] >= 72} == {"R"}   # higher track = RH
    assert {n["hand"] for n in d["notes"] if n["pitch"] < 50} == {"L"}
    assert d["tempos"] == [(0.0, 120.0), (24.0, 90.0)] and d["bpm"] == 90.0
    assert all(abs(n["start"] * 24 - round(n["start"] * 24)) < 1e-9 for n in d["notes"])
    named = sheets.read_midi(make_midi(str(tmp_path / "n.mid"), names=("Left Hand", "RH")))
    assert {n["hand"] for n in named["notes"] if n["pitch"] >= 72} == {"L"}   # names win
    one = sheets.read_midi(make_midi(str(tmp_path / "o.mid"), one_track=True), split=60)
    assert {n["hand"] for n in one["notes"] if n["pitch"] < 60} == {"L"}


def test_midi_pipeline_keeps_the_input_timing(tmp_path):
    p = make_midi(str(tmp_path / "Valse é.mid"))
    out = tmp_path / "out"
    song = pipeline.run(args_for([p, "-o", str(out)]), log=lambda s: None)
    assert song["source_kind"] == "midi" and song["thumbnail"] is None and song["aligned"] is False
    assert midi_notes(str(out / "synthesia.mid")) == midi_notes(p)          # exact timing
    mf = mido.MidiFile(str(out / "synthesia.mid"))
    assert [t.name for t in mf.tracks] == ["Tempo", "Right Hand", "Left Hand"]
    assert sum(m.type == "control_change" for m in mf.tracks[1]) == 48       # pedal on both hands
    assert song["time"] == [3, 4] and song["bpm"] == 90 and song["notes"] == 24 * 4
    q = midi_notes(str(out / "synthesia_quantized.mid"))
    assert len(q) == 24 * 4 and abs(q[-1][0] - midi_notes(p)[-1][0]) < 0.05   # tempo map kept


# ---------------------------------------------------------------- recording
def test_fetch_recording_audio_file(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    wav = write_wav(tmp_path / "take é.wav")
    a = pipeline.fetch_recording(wav, str(work), log=lambda s: None)
    assert os.path.basename(a) == "audio.wav" and os.path.getsize(a) == os.path.getsize(wav)
    (work / "transcription.npz").write_bytes(b"cache")
    assert pipeline.fetch_recording(wav, str(work), log=lambda s: None) == a     # reused
    assert (work / "transcription.npz").exists()
    other = write_wav(tmp_path / "other.wav", 0.5)
    pipeline.fetch_recording(other, str(work), log=lambda s: None)
    assert not (work / "transcription.npz").exists()                         # stale cache dropped
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio at all" * 10)
    with pytest.raises(ValueError, match="cannot read the recording"):
        pipeline.fetch_recording(str(bad), str(work), log=lambda s: None)
    with pytest.raises(FileNotFoundError):
        pipeline.fetch_recording(str(tmp_path / "nope.mp3"), str(work), log=lambda s: None)


def _fake_transcription(notes, sec_per_beat=0.55, lead=6.0, seed=0):
    """What the piano model would hear: the sheet notes played from `lead`
    seconds (tempo swaying +-20 %), after a noisy intro (speech / jingle)."""
    rng = np.random.default_rng(seed)
    out = [(float(t), float(t) + 0.3, int(rng.integers(40, 90)), 50)
           for t in np.sort(rng.uniform(0.3, lead - 1.5, 25))]
    for n in notes:
        b = n["start"]
        t = lead + sec_per_beat * (b + 0.2 * 9 * (1 - np.cos(b / 9))) + rng.normal(0, 0.01)
        out.append((t, t + max(0.1, n["dur"] * sec_per_beat * 0.9), n["pitch"], 70))
    return {"notes": sorted(out), "pedal": [(lead, lead + 3.0)], "rolls": None}


def test_midi_with_recording_is_aligned_and_realigns(tmp_path, monkeypatch):
    from sheet2synth import audio
    p = make_midi(str(tmp_path / "piece.mid"), bars=32, tempo_change=False)
    sn_notes = sheets.read_midi(p)["notes"]
    monkeypatch.setattr(audio, "transcribe", lambda *a, **k: _fake_transcription(sn_notes))
    wav = write_wav(tmp_path / "take.wav")
    out = tmp_path / "out"
    lines = []
    song = pipeline.run(args_for([p, "-o", str(out), "--recording", wav, "--no-guitar"]),
                        log=lines.append)
    assert song["aligned"] is True and song["recording"] == os.path.abspath(wav)
    assert song["audio"] == "work/audio.wav"
    assert song["align"]["matched_pct"] > 95
    assert 4.5 < song["audio_offset"] < 6.0          # the intro is skipped, not aligned
    assert any("no display times" in s for s in lines)
    sn = json.loads((out / "work" / "score_notes.json").read_text())
    assert sn["recording"] == os.path.abspath(wav) and sn["anchors"] == []
    # the aligned synthesia.mid is the score's notes at the recording's times
    assert len(midi_notes(str(out / "synthesia.mid"))) == len(sn_notes)
    again = pipeline.realign(str(out), log=lambda s: None)          # cached transcription
    assert again["aligned"] and again["recording"] == song["recording"]
    assert again["source_kind"] == "midi"


def test_align_free_picks_the_best_pass(monkeypatch):
    from sheet2synth import align
    calls = []

    class W:
        def __call__(self, b):
            return np.asarray(b, float) * 0.5 + 3.0

    def fake(notes, meta, tr, anchors, split, log, check, **kw):
        calls.append(anchors)
        matched = [80, 85, 90, 88, 86, 99][len(calls) - 1]
        return {"warp": W(), "offset": 1.0, "stats": {"matched": matched, "dtw_cost": 0.2,
                                                      "score_notes": 100}}
    monkeypatch.setattr(align, "align", fake)
    meta = [{"start": 4.0 * i, "len": 4.0} for i in range(10)]
    best = pipeline._align_free([], meta, {}, 60, lambda s: None, lambda: None, passes=5)
    assert calls[0] == [] and calls[1][0] == (0.0, 0.0)   # pseudo times start at 0: no intro cut
    assert best["stats"]["matched"] == 90 and len(calls) == 5   # stopped after two misses
    assert best["stats"]["pace_passes"] == 4


# ---------------------------------------------------------------- slow: real Audiveris / model
def _qa(song):
    return os.path.join(QA, song)


@SLOW
@pytest.mark.skipif(not os.path.isdir(_qa("hugo_nocturne")), reason="no _dev/qa2 material")
def test_pdf_of_hugo_systems_reads_like_the_video(tmp_path):
    from PIL import Image
    chunks = sorted(p for p in os.listdir(os.path.join(_qa("hugo_nocturne"), "work", "chunks"))
                    if p.endswith(".png") and "_p" not in p)
    imgs = [Image.open(os.path.join(_qa("hugo_nocturne"), "work", "chunks", c)).convert("L") for c in chunks]
    W = max(i.width for i in imgs) + 200
    pages, cur, y = [], None, 0
    for im in imgs:
        if cur is None or y + im.height > int(W * 1.414) - 100:
            cur, y = Image.new("L", (W, int(W * 1.414)), 255), 100
            pages.append(cur)
        cur.paste(im, (100, y))
        y += im.height + 40
    pdf = tmp_path / "hugo.pdf"
    pages[0].save(str(pdf), save_all=True, append_images=pages[1:], resolution=290)
    song = pipeline.run(args_for([str(pdf), "-o", str(tmp_path / "out"), "--no-align"]))
    with open(os.path.join(_qa("hugo_nocturne"), "work", "score_notes.json")) as f:
        ref = json.load(f)
    assert abs(song["measures"] - len(ref["measures"])) <= 3
    assert abs(song["notes"] - len(ref["notes"])) <= 0.05 * len(ref["notes"])
