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
