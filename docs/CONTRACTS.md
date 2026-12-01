# Sheet2Synth interface contracts

Three workstreams are built in parallel against these contracts. If you must
deviate, keep the deviation backward compatible and say so in your report.

Goal of the whole project: the MIDI, and the player playing it, must sound
EXACTLY like the video's performance (timing of every note, note lengths,
loudness, sustain pedal) apart from the piano timbre and background noise.

## File ownership (edit only your own files)

| Owner | Files |
|---|---|
| A – alignment | `sheet2synth/pipeline.py`, `score.py`, `audio.py`, `video.py`, `omr.py`, `prefix.py`, `guitar.py`, new `sheet2synth/align.py` (+ any new `sheet2synth/align_*.py`), `tests/test_align*.py` |
| B – player | new `sheet2synth/player.py`, new `sheet2synth/web/player/**`, `tests/test_player*.py`, `tests/player/**` |
| C – app | `sheet2synth/gui.py`, new `sheet2synth/library.py`, new `sheet2synth/app/**`, `tests/test_library*.py`, `tests/test_app*.py` |
| lead | `requirements.txt`, `README.md`, `.gitignore`, `docs/**` |

Do not edit `requirements.txt` / `README.md`; list needed packages in your report.
Do not run `git commit`, `git checkout`, `git stash`, or anything that touches
other owners' files. Other agents are editing the same working tree right now.

## 1. Song output folder (written by A, read by B and C)

```
<out>/
  synthesia.mid            expressive MIDI aligned to the video audio (the deliverable)
  synthesia_quantized.mid  notation-grid MIDI (old behaviour), kept for reference
  score.musicxml           notation (unchanged)
  guitar_tab.txt guitar_chords.txt guitar.musicxml guitar_melody.mid
  player.html              standalone player (written by B's player.write_player)
  song.json                library metadata (schema below)
  work/
    audio.<ext>            the video's audio (m4a/webm/opus/wav), kept for the player
    thumb.jpg              a representative sheet frame, ~640 px wide
    score_notes.json       stitched quantized notes + measures (lets realign() skip OMR)
    transcription.mid      raw audio transcription (notes + CC64 pedal)
    align_report.json      per-note discrepancies (score-only / audio-only / big shifts)
    info.json              pipeline diagnostics (as before)
    chunks/ omr/ video.*   as before
```

### song.json

```json
{
  "schema": 1,
  "title": "Sunny (Piano Transcription)",
  "source": "https://www.youtube.com/watch?v=...",   // or local file path
  "created": "2026-11-12T14:03:00",                    // ISO local time
  "duration": 212.4,                                   // seconds of the MIDI
  "bpm": 88,                                           // representative tempo
  "key_fifths": 1, "time": [4, 4],
  "measures": 147, "notes": 3267,
  "aligned": true,
  "align": {                                           // null when not aligned
    "score_notes": 3267, "matched": 3190, "score_only": 77, "audio_only": 41,
    "onset_f1_50ms": 0.97, "median_abs_err_ms": 6.1, "p95_abs_err_ms": 21.0,
    "timing": "sheet",            // "sheet" (default) | "performance" (--timing)
    "tempo_dev_ms": 15.0,         // heard notes vs the tempo curve: median / p90
    "tempo_dev_p90_ms": 60.0,
    "swing": 0.64,                // played position of swung off-beat eighths, or null
    "split_chord_pct": 0.0        // chord notes > 80 ms apart in the MIDI
  },                              // matched counts are diagnostics: don't show them as a score
  "audio": "work/audio.m4a",                           // relative, or null
  "thumbnail": "work/thumb.jpg",                       // relative, or null
  "files": {"midi": "synthesia.mid", "player": "player.html",
            "score": "score.musicxml", "tab": "guitar_tab.txt"}
}
```

Folders made by older versions have no song.json: readers must fall back to
`work/info.json` + folder name for the title, and treat `aligned` as false.

## 2. Pipeline API (A implements, C calls)

```python
from sheet2synth import pipeline
args = pipeline.build_parser().parse_args([source, "-o", out_dir, ...])
info = pipeline.run(args, log=print, progress=None, cancel=None)   # -> song.json dict
info = pipeline.realign(out_dir, log=print, progress=None, cancel=None)  # re-run alignment only
```

- `progress(stage: str, frac: float, detail: str = "")` - stages in order:
  `"download"`, `"frames"`, `"omr"`, `"transcribe"`, `"align"`, `"write"`, `"done"`.
  `frac` is 0..1 within the stage. Called from the worker thread.
- `cancel`: a `threading.Event`; when set, `run` raises `pipeline.Cancelled` at
  the next checkpoint.
- New CLI flags: `--no-align` (old behaviour), `--title`, `--timing sheet|performance`.
  Sheet timing (default): every note at its written beat (MIDI ticks = the sheet's
  rhythm), one smooth tempo curve from the recording; `align.align(..., timing=,
  time_sig=, progress=)`.
- `run` always downloads the audio as well as the video (the audio is the timing truth).
- At the end `run` calls `player.write_player(out_dir)` inside try/except (B's module
  may not exist yet).

## 3. Player (B implements, A and C use)

### Python

```python
from sheet2synth import player
player.write_player(out_dir)            # writes <out>/player.html from <out>/synthesia.mid
player.asset_dir()                      # absolute path of sheet2synth/web/player/
```

`player.html` must be fully self-contained and work from `file://` with no network
(inline JS/CSS, inline MIDI as base64, inline piano samples). It references the
song audio relatively (`work/audio.*`) if present.

### JavaScript (`sheet2synth/web/player/player.js`, classic script, global `S2SPlayer`)

```js
const p = S2SPlayer.create(containerElement, {
  midi: ArrayBuffer | Uint8Array,   // the exact synthesia.mid bytes
  audioUrl: "…/work/audio.m4a",     // optional: original recording for A/B
  title: "Sunny",                   // optional
  samplesBaseUrl: "…/piano/",       // optional: where samples live when not inlined
  theme: "dark",                    // optional
  onState: s => {},                 // {playing, time, duration, mode, rate}
});
p.play(); p.pause(); p.seek(sec); p.setRate(0.5..2); p.setMode("midi"|"original"|"both");
p.destroy();
```

The component renders its own UI (piano roll / falling notes, keyboard, transport)
into `containerElement` and must size itself to the container (C embeds it full-bleed).
Assets: `player.js`, `player.css`, `piano/` samples (+ license file).

Also: `audioOffset` (recording seconds at MIDI time 0), `firstBar`, `keyboard()` (host
says whether keys may act), `view` (initial design/view options), `onView(view)`.
`p.setView({theme, fall, labels, range, particles, bars, clean})`, `p.getView()`,
`p.renderer` (the Renderer drawing the stage), `S2SPlayer.themes` (`[{id, name, ...}]`).

### Renderer and video export

`new S2SPlayer.core.Renderer(canvas, song, opts)` draws song time `t` with
`draw(t, dt, {videoTime, spawn})`; `setSize(cssW, cssH, pixelRatio)`, `set(opts)`.
Deterministic for a given (t, dt) sequence (seeded particles). The live player and the
exporter use the same renderer.

`S2SPlayer.exportVideo(opts, sink) -> Promise<{frames, duration, width, height, fps, codec}>`
renders every frame (video time v shows song time v - preroll), encodes H.264 with
WebCodecs, renders the piano offline (`audio: "piano"`) with the same Engine, and hands
the bytes to `sink.begin(info)`, `sink.audio(Int16Array stereo, sampleRate)`,
`sink.video(Uint8Array)` (frames packed `[u32 size][u8 key][u32 index] + AVCC`, little
endian). `opts.signal.aborted = true` cancels.

## 4. Video export (app)

`Api.export_begin(song_id, {width, height, fps, frames, preroll, codec, description
(avcC, base64), title, design}) -> {ok, id, url, path}`; the front end POSTs the stream to
`<url>video` and `<url>audio?sr=48000` (the local server's only writable route, per
export id and token); `Api.export_finish(id, "piano"|"original"|"none")` muxes in a
thread (`sheet2synth/export.py`); `Api.export_status(id) -> {state: receiving | muxing |
done | error | cancelled, progress, path, size, error}`; `Api.export_cancel(id)`;
`Api.open_file(path)` / `Api.reveal_file(path)` only for files the exporter wrote. The
MP4 goes to `<song folder>/videos/<title> - <design> <height>p<fps>.mp4`.
