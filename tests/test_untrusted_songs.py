"""A song folder may come from someone else: nothing in its JSON may run a program,
reach outside the folder or put markup in the app's page."""
import hashlib
import json
import os

import pytest

from sheet2synth import audio, library as L
from sheet2synth.app import api as A


def song_folder(root, **song):
    import mido
    d = os.path.join(str(root), "Shared")
    os.makedirs(os.path.join(d, "work"))
    mf = mido.MidiFile()
    mf.tracks.append(mido.MidiTrack())
    mf.save(os.path.join(d, "synthesia.mid"))
    with open(os.path.join(d, "song.json"), "w", encoding="utf-8") as f:
        json.dump(dict({"schema": 1, "title": "Shared"}, **song), f)
    return d


@pytest.fixture
def opened(monkeypatch):
    calls = []
    monkeypatch.setattr(A, "open_path", calls.append)
    return calls


def test_song_json_cannot_name_a_program_to_open(tmp_path, opened):
    outside = tmp_path / "evil.exe"
    outside.write_bytes(b"MZ")
    (tmp_path / "other.mid").write_bytes(b"x")
    for n, bad in enumerate((str(outside), "../../evil.exe", "inside.exe", "../../other.mid", str(tmp_path / "other.mid"))):
        root = tmp_path / f"r{n}"
        d = song_folder(root, files={"midi": bad, "score": bad, "player": bad})
        with open(os.path.join(d, "inside.exe"), "wb") as f:
            f.write(b"MZ")
        lib = L.Library(str(root / "library.json"), str(root))
        sid = lib.add(d)["id"]
        api = A.Api(lib)
        # an index written before this check still holds the bad paths
        for e in lib.entries.values():
            e.setdefault("meta", {})["files"] = {"midi": bad, "score": bad, "player": bad}
        for call in (api.open_midi, api.open_score, api.open_player_html):
            call(sid)
        assert opened == [], bad
        assert bad not in L.read_meta(d)["files"].values()


def test_the_normal_files_still_open(tmp_path, opened):
    d = song_folder(tmp_path / "r", files={"midi": "synthesia.mid"})
    lib = L.Library(str(tmp_path / "library.json"), str(tmp_path / "r"))
    api = A.Api(lib)
    assert api.open_midi(lib.add(d)["id"])["ok"]
    assert [os.path.normpath(p) for p in opened] == [os.path.join(d, "synthesia.mid")]


def test_song_json_numbers_are_numbers(tmp_path):
    x = "<img src=x onerror=alert(1)>"
    m = L.read_meta(song_folder(tmp_path, bpm=x, measures=x, notes=x, pages=x, duration=x, time=[x, 4],
                                key_fifths=x, audio_offset=x, first_bar=x, title={"a": x}, created=[x], source=[x]))
    assert x not in json.dumps(m)
    ok = L.read_meta(song_folder(tmp_path / "ok", bpm=92.5, measures=10, notes=99, time=[3, 4], key_fifths=-2, first_bar=0))
    assert (ok["bpm"], ok["measures"], ok["notes"], ok["time"], ok["key_fifths"], ok["first_bar"]) == (92.5, 10, 99, [3, 4], -2, 0)


def test_listing_a_song_never_contacts_a_network_share(tmp_path, monkeypatch):
    d = song_folder(tmp_path, source="\\\\attacker\\share\\v.mp4", files={"midi": "\\\\attacker\\share\\a.mid"})
    real = os.path.isfile

    def isfile(p):
        assert "attacker" not in str(p)
        return real(p)
    monkeypatch.setattr(os.path, "isfile", isfile)
    L.read_meta(d)
    assert A.reconvert_options(d) is None


def test_a_tampered_model_download_is_refused(tmp_path, monkeypatch):
    ck = tmp_path / "m.pth"
    monkeypatch.setattr(audio, "CKPT", str(ck))

    def fetch(url, dst):
        with open(dst, "wb") as f:
            f.write(b"payload")
    monkeypatch.setattr(audio.urllib.request, "urlretrieve", fetch)
    with pytest.raises(RuntimeError, match="checksum"):
        audio._checkpoint(lambda m: None)
    assert os.listdir(tmp_path) == []
    monkeypatch.setattr(audio, "CKPT_SHA256", hashlib.sha256(b"payload").hexdigest())
    assert audio._checkpoint(lambda m: None) == str(ck)
