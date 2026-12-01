"""Command line: bad input gives one clear line and exit code 1 (2 for bad
options), never a traceback, and leaves no half-made output folder."""
import pytest

from sheet2synth import pipeline


def _exit(argv):
    with pytest.raises(SystemExit) as e:
        pipeline.main(argv)
    return e.value.code


def test_missing_video_file(tmp_path):
    out = tmp_path / "out"
    code = _exit([str(tmp_path / "no such video.mp4"), "-o", str(out)])
    assert code == f"error: video file not found: {tmp_path / 'no such video.mp4'}"
    assert not out.exists()


@pytest.mark.parametrize("flag", [["--time", "4-4"], ["--time", "7/5"], ["--key", "H"],
                                  ["--key", "9"]])
def test_bad_options_rejected_up_front(tmp_path, flag):
    assert _exit(["x.mp4", "-o", str(tmp_path / "o")] + flag) == 2


def test_good_options_still_parse():
    a = pipeline.build_parser().parse_args(["x", "--key", "F#m", "--time", "6/8"])
    assert a.key == "F#m" and pipeline.parse_time_sig(a.time) == (6, 8)


def test_realign_bad_folder(tmp_path):
    code = _exit(["realign", str(tmp_path)])
    assert code.startswith("error: not a Sheet2Synth song folder")


def test_failure_message_is_one_line(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("Audiveris not found. Install it")
    monkeypatch.setattr(pipeline, "run", boom)
    out = tmp_path / "o"
    assert _exit(["x.mp4", "-o", str(out)]) == "error: Audiveris not found. Install it"


def _chunk(t, bars, shift=0):
    """A captured system: its display time and OMR bars (3 beats each)."""
    ms = [{"len": 3.0, "staves": [{"events": [(0.0, 1.0, [60 + (b + shift) % 12], False),
                                               (1.0, 2.0, [64 + b % 7], False)]}, None]}
          for b in bars]
    return {"t": t, "data": {"measures": ms}}


def test_page_captured_twice_is_dropped_but_repeats_are_kept():
    """Regression (Skating: a page captured at 90 s and again at 94 s became 12
    extra bars the performer never plays; the alignment rushed them at 446 BPM).
    The same systems again sooner than their music takes are one capture; the
    same systems shown together on one page, or again after their music was
    played (a repeat), are music."""
    from sheet2synth import pipeline
    # ~0.3 s per beat; systems of 6 bars = 18 beats = ~5.4 s each
    page = [_chunk(0, range(0, 6)), _chunk(0, range(6, 12)), _chunk(10.8, range(12, 18)),
            _chunk(10.8, range(18, 24))]
    again = [_chunk(14.0, range(12, 18)), _chunk(14.5, range(18, 24))]   # re-captured 3 s later
    tail = [_chunk(21.6, range(24, 30)), _chunk(21.6, range(30, 36)), _chunk(32.4, range(36, 42))]
    got = pipeline.drop_recaptures(page + again + tail, log=lambda *a: None)
    assert len(got) == len(page) + len(tail)
    # shown again after it was played: a performed repeat, kept
    rep = [_chunk(21.6, range(12, 18)), _chunk(21.6, range(18, 24))]
    tail2 = [_chunk(32.4, range(24, 30)), _chunk(32.4, range(30, 36)), _chunk(43.2, range(36, 42))]
    assert len(pipeline.drop_recaptures(page + rep + tail2, log=lambda *a: None)) == 9
    # identical systems on one page (written out twice), shown together: kept
    same = [_chunk(0, range(0, 6)), _chunk(0, range(0, 6)), _chunk(10.8, range(6, 12))]
    assert len(pipeline.drop_recaptures(same + tail, log=lambda *a: None)) == 6
    # sheet files have no display times: untouched
    files = [dict(c, t=None) for c in page + again]
    assert len(pipeline.drop_recaptures(files, log=lambda *a: None)) == 6
