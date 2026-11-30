"""Guitar outputs when the OMR read no time signature."""
import time

from music21 import converter

from sheet2synth import guitar


def test_no_time_signature_is_fast(tmp_path):
    """Regression (Hugo nocturne, "C" not recognised): with no time signature
    music21 guessed one per bar for guitar.musicxml, minutes for odd OMR bar
    lengths (1/3-beat triplets, 35-beat cadenza bars)."""
    lens = [4.0] * 20 + [4.25, 13 / 3, 35.0, 7.5, 19.0, 4 + 2 / 3] * 6
    meta, notes, pos = [], [], 0.0
    for i, L in enumerate(lens):
        meta.append({"start": pos, "len": L, "chords": [], "chunk": i // 4})
        k, t = 0, 0.0
        while t < L - 1e-6:
            notes.append({"start": pos + t, "dur": 1 / 3, "pitch": 64 + (k * 5) % 12, "hand": "R",
                          "measure": i})
            notes.append({"start": pos + t, "dur": 1.0, "pitch": 40 + (k * 7) % 12, "hand": "L",
                          "measure": i})
            t += 1 / 3 if i % 2 else 0.75
            k += 1
        pos += L
    t0 = time.time()
    guitar.write_guitar(notes, meta, str(tmp_path / "guitar"), 80, None)
    assert time.time() - t0 < 20
    sc = converter.parse(str(tmp_path / "guitar.musicxml"))
    ts = sc.recurse().getElementsByClass("TimeSignature")
    assert ts and ts[0].ratioString == "4/4"
    assert guitar._bar_sig(3.5) == (7, 8) and guitar._bar_sig(4.0, (6, 8)) == (8, 8)
    assert guitar._bar_sig(13 / 3, (4, 4)) == (18, 16)   # rounded up: never overfull


def test_odd_bars_get_their_own_signature_and_no_warnings(tmp_path):
    """Odd OMR bar lengths used to come out overfull in guitar.musicxml."""
    import warnings
    lens = [4.0, 4.0, 6.5, 4.0, 13 / 3, 4.0]
    meta, notes, pos = [], [], 0.0
    for i, L in enumerate(lens):
        meta.append({"start": pos, "len": L, "chords": [], "chunk": 0})
        t = 0.0
        while t < L - 1e-6:
            notes.append({"start": pos + t, "dur": 0.5, "pitch": 67, "hand": "R", "measure": i})
            t += 0.5
        pos += L
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        guitar.write_guitar(notes, meta, str(tmp_path / "g"), 90, (4, 4))
    assert not [x for x in w if "overfull" in str(x.message)]
    sc = converter.parse(str(tmp_path / "g.musicxml"))
    sigs = [t.ratioString for t in sc.recurse().getElementsByClass("TimeSignature")]
    assert sigs == ["4/4", "13/8", "4/4", "18/16", "4/4"]
