"""Video export backend: the stream the app's WebCodecs encoder sends (AVCC
access units + avcC) is muxed into a correct MP4 with the right audio."""
from __future__ import annotations

import base64
import json
import os
import struct
import urllib.request
from fractions import Fraction

import numpy as np
import pytest

av = pytest.importorskip("av")

from sheet2synth import export as exp  # noqa: E402

W, H, FPS = 320, 180, 30


def _nals(annexb: bytes):
    out, i, n = [], 0, len(annexb)
    starts = []
    while i < n - 3:
        if annexb[i:i + 3] == b"\x00\x00\x01":
            starts.append(i + 3)
            i += 3
        else:
            i += 1
    for k, s in enumerate(starts):
        e = starts[k + 1] - 3 if k + 1 < len(starts) else n
        nal = annexb[s:e].rstrip(b"\x00") if k + 1 < len(starts) else annexb[s:e]
        out.append(nal)
    return out


def webcodecs_like_stream(frames=45):
    """(avcC, [(key, index, AVCC bytes)]) like Chromium's VideoEncoder output."""
    cc = av.CodecContext.create("libx264", "w")
    cc.width, cc.height, cc.pix_fmt = W, H, "yuv420p"
    cc.time_base = Fraction(1, FPS)
    cc.options = {"bf": "0", "g": str(FPS), "preset": "ultrafast"}
    sps = pps = None
    chunks = []
    for i in range(frames + 1):
        fr = None
        if i < frames:
            img = np.zeros((H, W, 3), np.uint8)
            img[:, : (i * 7) % W] = (40, 180, 220)
            fr = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")
            fr.pts = i
        for pkt in cc.encode(fr):
            data, key, body = bytes(pkt), pkt.is_keyframe, b""
            for nal in _nals(data):
                t = nal[0] & 31
                if t == 7:
                    sps = nal
                elif t == 8:
                    pps = nal
                elif t != 6:   # drop SEI, keep slices
                    body += struct.pack(">I", len(nal)) + nal
            chunks.append((key, int(pkt.pts), body))
    avcc = bytes([1, sps[1], sps[2], sps[3], 0xFF, 0xE1]) + struct.pack(">H", len(sps)) + sps \
        + bytes([1]) + struct.pack(">H", len(pps)) + pps
    return avcc, chunks


def pack(chunks):
    return b"".join(struct.pack("<IBI", len(d), 1 if k else 0, i) + d for k, i, d in chunks)


def probe(path):
    with av.open(path) as c:
        v = c.streams.video[0]
        a = c.streams.audio[0] if c.streams.audio else None
        info = {"w": v.width, "h": v.height, "fps": float(v.average_rate),
                "dur": float(c.duration) / 1e6 if c.duration else None,
                "audio": a.codec_context.name if a else None}
        info["frames"] = sum(1 for _ in c.decode(video=0))
    return info


def test_avcc_parsing_and_annexb():
    avcc, chunks = webcodecs_like_stream(3)
    n, sps, pps = exp.parse_avcc(avcc)
    assert n == 4 and len(sps) == 1 and len(pps) == 1
    ab = exp.avcc_to_annexb(chunks[0][2], n)
    assert ab.startswith(b"\x00\x00\x00\x01") and (ab[4] & 31) == 5   # IDR slice
    with pytest.raises(ValueError):
        exp.avcc_to_annexb(b"\x00\x00\x00\x09ab", 4)


def test_mux_piano_audio(tmp_path):
    avcc, chunks = webcodecs_like_stream(45)
    out = tmp_path / "videos" / "x.mp4"
    s = exp.ExportSession({"width": W, "height": H, "fps": FPS, "frames": 45, "description": avcc,
                           "preroll": 1.0}, str(out), tmp_root=str(tmp_path))
    data = pack(chunks)
    for i in range(0, len(data), 997):          # arbitrary request boundaries
        s.add_video(data[i:i + 997])
    sr = 48000
    t = np.arange(int(1.5 * sr)) / sr
    tone = (np.sin(2 * np.pi * 440 * t) * 9000).astype("<i2")
    s.add_audio(np.stack([tone, tone], 1).tobytes(), sr)
    s.finish("piano")
    p = probe(str(out))
    assert (p["w"], p["h"], p["frames"]) == (W, H, 45) and abs(p["fps"] - FPS) < 1e-6
    assert p["audio"] == "aac" and abs(p["dur"] - 1.5) < 0.1
    assert s.state == "done" and not os.path.exists(s.dir)


def test_original_audio_lines_up(tmp_path):
    """Original audio = the recording from audio_offset - preroll; before 0 it is silence."""
    song = tmp_path / "song"
    (song / "work").mkdir(parents=True)
    sr = 48000
    rec = np.zeros(int(3 * sr), np.float32)
    rec[int(1.0 * sr):int(1.0 * sr) + 480] = 0.8          # a click at 1.0 s of the recording
    with av.open(str(song / "work" / "audio.wav"), "w") as c:
        st = c.add_stream("pcm_s16le", rate=sr)
        st.layout = "mono"
        fr = av.AudioFrame.from_ndarray((rec * 32767).astype("<i2")[None, :], format="s16", layout="mono")
        fr.sample_rate = sr
        for p in st.encode(fr):
            c.mux(p)
        for p in st.encode(None):
            c.mux(p)
    pcm, rate = exp.original_audio(str(song), -0.5, 2.0)     # starts 0.5 s before the recording
    assert rate == sr and pcm.shape == (2 * sr, 2)
    loud = np.where(np.abs(pcm[:, 0]) > 10000)[0]
    assert abs(loud[0] / sr - 1.5) < 0.005                  # click at 1.0 + 0.5 s of lead
    assert np.abs(pcm[: int(0.45 * sr)]).max() == 0


def test_bad_stream_is_rejected(tmp_path):
    avcc, chunks = webcodecs_like_stream(4)
    s = exp.ExportSession({"width": W, "height": H, "fps": FPS, "description": avcc}, str(tmp_path / "a.mp4"),
                          tmp_root=str(tmp_path))
    with pytest.raises(ValueError):
        s.add_video(pack(chunks[1:2]))     # must start with a key frame
    s.cancel()
    assert not os.path.exists(s.dir)


def test_api_export_flow_over_http(tmp_path):
    """export_begin -> POST video/audio to the local server -> export_finish -> done."""
    from sheet2synth import library as libmod
    from sheet2synth.app.api import Api
    from sheet2synth.app.server import FileServer
    folder = tmp_path / "Song"
    (folder / "work").mkdir(parents=True)
    (folder / "song.json").write_text(json.dumps({"schema": 1, "title": "My Song: Live", "aligned": False}),
                                      encoding="utf-8")
    (folder / "synthesia.mid").write_bytes(b"MThd\x00\x00\x00\x06\x00\x01\x00\x01\x01\xe0MTrk\x00\x00\x00\x04\x00\xff\x2f\x00")
    lib = libmod.Library(index_path=str(tmp_path / "lib.json"), root=str(tmp_path)).startup()
    sid = lib.add(str(folder))["id"]
    server = FileServer(lambda i: lib.ids_to_paths().get(i)).start()
    try:
        api = Api(lib, server)
        avcc, chunks = webcodecs_like_stream(30)
        r = api.export_begin(sid, {"width": W, "height": H, "fps": FPS, "frames": 30, "preroll": 1,
                                   "description": base64.b64encode(avcc).decode(), "title": "My Song: Live",
                                   "design": "Aurora"})
        assert r["ok"] and r["url"].startswith(server.base) and r["path"].endswith("My Song Live - Aurora 180p30.mp4")
        req = urllib.request.Request(r["url"] + "video", data=pack(chunks), method="POST")
        assert urllib.request.urlopen(req).status == 200
        bad = urllib.request.Request(r["url"].replace(server.token, "nope") + "video", data=b"x", method="POST")
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(bad)
        assert api.export_finish(r["id"], "none")["ok"]
        for _ in range(100):
            st = api.export_status(r["id"])
            if st["state"] in ("done", "error"):
                break
            import time
            time.sleep(0.05)
        assert st["state"] == "done", st
        assert probe(st["path"])["frames"] == 30
        assert os.path.dirname(st["path"]) == str(folder / "videos")
        assert api.reveal_file(str(tmp_path / "elsewhere.mp4"))["ok"] is False   # only files it wrote
    finally:
        server.stop()


def test_unprintable_title_does_not_fail_a_finished_video(tmp_path):
    """Regression: an emoji in the song title made the final log line raise on a
    cp1252 console after the MP4 was written, and the export showed 'failed'."""
    avcc, chunks = webcodecs_like_stream(10)
    out = tmp_path / "videos" / "season the music \U0001f9c2 - Aurora 180p30.mp4"
    s = exp.ExportSession({"width": W, "height": H, "fps": FPS, "description": avcc}, str(out),
                          tmp_root=str(tmp_path))
    s.add_video(pack(chunks))

    def cp1252_console(msg):
        msg.encode("cp1252")

    s.finish("none", log=cp1252_console)
    assert s.state == "done" and out.exists()
