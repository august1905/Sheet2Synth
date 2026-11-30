"""Falling-notes video export: the app renders and encodes the frames (WebCodecs
H.264, same renderer as the player) and streams them here; this module stores
them and muxes the final MP4 with the audio (PyAV, no ffmpeg binary needed).

Audio is one of
- ``"piano"``: PCM the app rendered offline with the player's own engine
  (the video sounds exactly like Play),
- ``"original"``: the song's recording (``work/audio.*``), cut to line up with the
  MIDI (``song.json`` ``audio_offset``),
- ``"none"``.

Wire format of the video stream (little endian), frames in decode order::

    [u32 size][u8 key][u32 frame index] + size bytes of AVCC (length-prefixed NALs)

``description`` is the avcC record (SPS/PPS) the encoder reported.
"""
from __future__ import annotations

import os
import re
import shutil
import struct
import tempfile
import threading
from fractions import Fraction

import numpy as np

SR = 48000
_SC = b"\x00\x00\x00\x01"


def parse_avcc(desc: bytes):
    """(NAL length size, [SPS], [PPS]) from an avcC record."""
    b = bytes(desc)
    if len(b) < 7 or b[0] != 1:
        raise ValueError("not an avcC record")
    nal_len = (b[4] & 3) + 1
    k, sps, pps = 6, [], []
    for _ in range(b[5] & 31):
        n = int.from_bytes(b[k:k + 2], "big")
        sps.append(b[k + 2:k + 2 + n])
        k += 2 + n
    npps = b[k]
    k += 1
    for _ in range(npps):
        n = int.from_bytes(b[k:k + 2], "big")
        pps.append(b[k + 2:k + 2 + n])
        k += 2 + n
    if not sps or not pps:
        raise ValueError("avcC without SPS/PPS")
    return nal_len, sps, pps


def avcc_to_annexb(data: bytes, nal_len: int) -> bytes:
    out, i, n = bytearray(), 0, len(data)
    while i + nal_len <= n:
        size = int.from_bytes(data[i:i + nal_len], "big")
        i += nal_len
        if size <= 0 or i + size > n:
            raise ValueError("corrupt H.264 access unit")
        out += _SC + data[i:i + size]
        i += size
    return bytes(out)


class ExportSession:
    """One export: receives the stream, then ``finish()`` writes the MP4."""

    def __init__(self, info: dict, out_path: str, tmp_root: str | None = None):
        self.info = dict(info)
        self.out_path = out_path
        self.fps = int(info["fps"])
        self.width, self.height = int(info["width"]), int(info["height"])
        self.frames_expected = int(info.get("frames") or 0)
        self.nal_len, sps, pps = parse_avcc(info["description"])
        self.header = b"".join(_SC + x for x in sps + pps)
        self.dir = tempfile.mkdtemp(prefix="s2s-export-", dir=tmp_root)
        self.h264_path = os.path.join(self.dir, "video.h264")
        self.pcm_path = os.path.join(self.dir, "audio.s16")
        self._h264 = open(self.h264_path, "wb")
        self.index: list[int] = []
        self.keys = 0
        self.audio_rate = None
        self._buf = b""
        self.lock = threading.Lock()
        self.state = "receiving"     # receiving -> muxing -> done | error | cancelled
        self.error = None
        self.progress = 0.0

    # ---------------------------------------------------------------- receive
    def add_video(self, data: bytes):
        with self.lock:
            if self.state != "receiving":
                raise RuntimeError(f"export is {self.state}")
            buf = self._buf + bytes(data)
            i = 0
            while len(buf) - i >= 9:
                size, key, idx = struct.unpack_from("<IBI", buf, i)
                if len(buf) - i - 9 < size:
                    break
                au = buf[i + 9:i + 9 + size]
                self._h264.write((self.header if key else b"") + avcc_to_annexb(au, self.nal_len))
                if not self.index and not key:
                    raise ValueError("the video must start with a key frame")
                self.index.append(idx)
                self.keys += bool(key)
                i += 9 + size
            self._buf = buf[i:]

    def add_audio(self, data: bytes, rate: int = SR):
        with self.lock:
            if self.state != "receiving":
                raise RuntimeError(f"export is {self.state}")
            self.audio_rate = int(rate)
            with open(self.pcm_path, "ab") as f:
                f.write(bytes(data))

    # ---------------------------------------------------------------- mux
    def finish(self, audio: str = "piano", song_dir: str | None = None,
               audio_offset: float = 0.0, log=print):
        """Write the MP4. audio: "piano" | "original" | "none"."""
        import av
        with self.lock:
            if self.state != "receiving":
                raise RuntimeError(f"export is {self.state}")
            self.state = "muxing"
            self._h264.close()
        try:
            if self._buf:
                raise ValueError("the video stream ended in the middle of a frame")
            n = len(self.index)
            if not n:
                raise ValueError("no video frames were received")
            if any(b <= a for a, b in zip(self.index, self.index[1:])):
                raise ValueError("frames out of order (the encoder used B-frames)")
            dur = (self.index[-1] + 1) / self.fps
            os.makedirs(os.path.dirname(self.out_path) or ".", exist_ok=True)
            part = self.out_path + ".part"
            tb = Fraction(1, self.fps)
            src = av.open(self.h264_path, format="h264", options={"framerate": str(self.fps)})
            out = av.open(part, "w", format="mp4", options={"movflags": "+faststart"})
            try:
                ist = src.streams.video[0]
                vs = out.add_stream_from_template(ist)
                vs.time_base = tb
                astream = None
                pcm = None
                if audio == "piano" and os.path.exists(self.pcm_path):
                    pcm = np.fromfile(self.pcm_path, dtype="<i2").reshape(-1, 2)
                    rate = self.audio_rate or SR
                elif audio == "original" and song_dir:
                    pcm, rate = original_audio(song_dir, audio_offset - float(self.info.get("preroll") or 0), dur)
                if pcm is not None and len(pcm):
                    astream = out.add_stream("aac", rate=rate)
                    astream.layout = "stereo"
                    astream.bit_rate = 256000
                k = 0
                for pkt in src.demux(ist):
                    if pkt.size == 0:
                        continue
                    if k >= n:
                        break
                    pkt.stream = vs
                    pkt.time_base = tb
                    pkt.pts = pkt.dts = self.index[k]
                    pkt.duration = 1
                    out.mux(pkt)
                    k += 1
                    if k % 240 == 0:
                        self.progress = 0.7 * k / n
                if k != n:
                    raise ValueError(f"video: {k} of {n} frames could be read back")
                if astream is not None:
                    want = int(round(dur * rate))
                    pcm = pcm[:want]
                    if len(pcm) < want:
                        pcm = np.vstack([pcm, np.zeros((want - len(pcm), 2), pcm.dtype)])
                    fl = (pcm.astype(np.float32) / 32768.0) if pcm.dtype != np.float32 else pcm
                    fl = np.ascontiguousarray(fl.T)
                    step = 1024
                    for s0 in range(0, fl.shape[1], step):
                        fr = av.AudioFrame.from_ndarray(np.ascontiguousarray(fl[:, s0:s0 + step]),
                                                        format="fltp", layout="stereo")
                        fr.sample_rate = rate
                        fr.pts = s0
                        for p in astream.encode(fr):
                            out.mux(p)
                        if s0 % (step * 400) == 0:
                            self.progress = 0.7 + 0.3 * s0 / max(1, fl.shape[1])
                    for p in astream.encode(None):
                        out.mux(p)
            finally:
                out.close()
                src.close()
            os.replace(part, self.out_path)
            self.state, self.progress = "done", 1.0
            try:   # a console that can't print the title must not fail a finished video
                log(f"video: {self.out_path} ({n} frames, {dur:.1f} s, "
                    f"{os.path.getsize(self.out_path) / 1e6:.1f} MB)")
            except Exception:  # noqa: BLE001
                pass
            return self.out_path
        except BaseException as e:
            self.state, self.error = "error", f"{type(e).__name__}: {e}"
            try:
                os.remove(self.out_path + ".part")
            except OSError:
                pass
            raise
        finally:
            self.cleanup()

    def cancel(self):
        with self.lock:
            if self.state == "receiving":
                self.state = "cancelled"
                try:
                    self._h264.close()
                except OSError:
                    pass
        self.cleanup()

    def cleanup(self):
        try:
            self._h264.close()
        except OSError:
            pass
        shutil.rmtree(self.dir, ignore_errors=True)


def original_audio(song_dir: str, start: float, dur: float, rate: int = SR):
    """The song's recording from `start` seconds (may be negative: silence first)
    for `dur` seconds, stereo int16 at `rate`, or (None, rate) without one."""
    import glob
    import av
    work = os.path.join(song_dir, "work")
    paths = [p for p in glob.glob(os.path.join(glob.escape(work), "audio.*"))
             if not p.endswith((".part", ".ytdl"))]
    if not paths:
        return None, rate
    total = int(round(dur * rate))
    out = np.zeros((total, 2), np.float32)
    lead = int(round(max(0.0, -start) * rate))
    t0 = max(0.0, start)
    got = []
    with av.open(paths[0]) as c:
        st = c.streams.audio[0]
        rs = av.AudioResampler(format="fltp", layout="stereo", rate=rate)
        if t0 > 1:
            c.seek(int((t0 - 1) / st.time_base), stream=st, backward=True)
        pos = None
        for fr in c.decode(st):
            ft = float(fr.pts * st.time_base) if fr.pts is not None else None
            for r in rs.resample(fr):
                a = r.to_ndarray()
                if pos is None:
                    pos = ft if ft is not None else 0.0
                got.append((pos, a))
                pos += a.shape[1] / rate
            if pos is not None and pos > t0 + dur + 1:
                break
    for p0, a in got:
        i0 = int(round((p0 - t0) * rate)) + lead
        j0 = max(0, -i0)
        i0 = max(0, i0)
        k = min(a.shape[1] - j0, total - i0)
        if k > 0:
            out[i0:i0 + k] = a[:, j0:j0 + k].T
    return (np.clip(out, -1, 1) * 32767).astype("<i2"), rate


def video_name(title: str, design: str, height: int, fps: int, portrait: bool) -> str:
    t = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", title or "song").strip().rstrip(".") or "song"
    t = re.sub(r"\s+", " ", t)[:80]
    return f"{t} - {design} {height}p{fps}{' vertical' if portrait else ''}.mp4"
