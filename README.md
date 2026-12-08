# Sheet2Synth

Turns piano sheet music into a Synthesia-ready MIDI that plays exactly like a real
performance, a smooth falling-notes video for YouTube, an editable MusicXML score and
guitar tab with chord names. The sheet music can be a YouTube video of scrolling or
page-turning sheet music (its own audio is the performance), or a file: **PDF**, **page
images** (scans or photos), **MusicXML** or **MIDI**, optionally with a **recording** to
follow (a YouTube link, video or audio file). See [docs/INPUTS.md](docs/INPUTS.md).

**The sheet music is played as written**: every note of the sheet, at exactly its written
rhythm (chords together, eighths even, ties held). The performance (the video's audio, or
a recording you add) only sets **the tempo**, as one smooth curve through the notes it
plays (rubato, ritardandi, fermatas and pauses included), plus **how loud** each note is
and **the pedal** (put on the notes it belongs to). Swung eighths are detected and played
swung. Notes that are only in the audio (a channel intro, a backing track, extra notes the
performer adds) never go into the MIDI; written bars past the end of the recording keep
the piece's tempo. Heard notes end up a median of 4–19 ms from where they were played on
the test songs. `--timing performance` instead puts each heard note exactly where it was
played (the old behaviour).

What's played also corrects the sheet *reading* (misreads), never adds to it:

- a single note heard 1–2 semitones or an octave from where it was read takes the
  played pitch, unless the reader is sure of that pitch (`pconf` ≥ 0.95: then the heard
  note is another instrument, an overtone or the room, and is listed as refused); a run
  of notes heard an octave off is a missed 8va;
- a chord read in the wrong place inside its bar moves, as a whole, to the written
  position where it is played (a chord heard where the sheet puts it keeps all its notes);
- an unheard note that continues the same pitch exactly where it ends is a tie the
  reader missed, and is merged into one held note;
- a page a video shows twice in a row (captured again during a page turn, sooner than
  its music can be played) is read once; a page shown again *after* it was played is a
  repeat and is kept.

Every correction is listed in `work/align_report.json`; song.json `align` has
`tempo_dev_ms` (how close the heard notes are to the curve) and `swing`.

## Setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The sheet is read by the built-in reader (`sheet2synth/reader/`, its model ships in
`reader/models/reader.pt`; CPU, about a second per system). Audiveris (free OMR,
https://github.com/Audiveris/audiveris/releases) is optional: `--engine audiveris` reads
with it instead, `--engine both` has it re-read the systems whose bars don't add up (also
`$S2S_OMR_ENGINE`). It is found in the usual install locations, on PATH, or via the
`AUDIVERIS` env var.
No system ffmpeg is needed (audio is decoded with PyAV). The piano transcription
checkpoint (~165 MB) downloads on first use to `~/piano_transcription_inference_data/`.

## Run

```bash
python -m sheet2synth                      # fullscreen desktop app (Convert / Library / Player), classical design, light/dark
python -m sheet2synth "<url or video>" -o "<out dir>" [options]
python -m sheet2synth "Nocturne.pdf" -o "<out dir>" [--recording "<link, video or audio>"]
python -m sheet2synth "page 1.jpg" "page 2.jpg" -o "<out dir>"   # pages in playing order
python -m sheet2synth "Song.mxl" -o "<out dir>"                   # MusicXML / .mid: no OMR
python -m sheet2synth realign "<song dir>" # redo only the audio alignment (seconds)
```

Options: `--key Eb` and `--time 4/4` (only when the video never shows them),
`--bpm`, `--swing 0.62`, `--start/--end` seconds, `--expand-repeats`, `--staves`,
`--clefs`, `--step`, `--keep-color`, `--no-guitar`, `--no-align` (old grid-timed MIDI), `--timing performance`,
`--title`, `--recording` (sheet files: the performance to follow; without one the MIDI is
on the score's grid at `--bpm`, the score's tempo mark, or 100 BPM).

In the app, **Browse** (or drag and drop) takes any of these; several page images become
the pages of one song, and a **Performance to follow** box appears for sheet files.

App: F11 toggles fullscreen, Esc leaves it, Ctrl+1/2/3 switch tabs, paste a link
anywhere. `SHEET2SYNTH_TK=1` forces the old Tk window, `SHEET2SYNTH_DEBUG=1` opens devtools.
The library index lives at `%APPDATA%\Sheet2Synth\library.json`; song folders under
`~/Sheet2Synth` are imported automatically. Deleting a song from the app moves its
folder to the Recycle Bin. Front-end errors and failed conversions (with the full
traceback) are printed in the terminal and appended to `%APPDATA%\Sheet2Synth\app.log`;
a cancelled or failed conversion removes the half-made song folder, and closing the app
mid-conversion stops Audiveris too (when it is reading).

Song menu in the Library: **Re-align to audio** redoes only the timing (seconds, from the
cached transcription); **Re-convert from video…** runs the whole pipeline again from the
song's source link or file with the options it was made with (kept in
`work/convert_options.json`), e.g. to pick up a fix in the sheet reading. The new version
replaces the old one in the same folder and library entry; the old one goes to the
Recycle Bin only once the new one is complete. Songs made before song.json existed have
no source to re-convert from.

Queue: while a song converts, **Queue another** (or Convert again) adds more links or
files; they convert one after another (never in parallel, to keep the PC responsive) and
can be removed from the "Up next" row before they start. Each finished song shows its
result before the next one begins; switching tabs doesn't interrupt the queue.

The basic Tk window (`SHEET2SYNTH_TK=1`) also saves each song in its own subfolder.

## Player and designs

The in-app player (and the standalone `player.html`) draws the falling notes at the
screen's full resolution and refresh rate (60/120/144 Hz) on a display clock that is
locked to the audio clock, so the motion is smooth and the notes hit the keys exactly when
they sound. **Original** and **Both** play the recording on the piano's own audio clock
(sample-exact at 1x; at other speeds a pitch-preserving fallback follows it).

The palette button (or `D`) opens the design panel: 10 designs (Recital, the default, plus
Aurora, Neon, Classic, Midnight, Sunset, Cyberpunk, Mono, Paper, Galaxy), note speed, note names on the notes and/or keys,
88 keys or the song's range, particles, bar lines, and **Clean view** (controls fade out
while playing). `F` toggles full screen, `N` cycles note names, `C` clean view. The choice
is remembered.

**Sunset** and **Cyberpunk** (a black-and-white, blue-tinted Sunset) are the high-end
designs: shaded notes with a soft glow, fine sparks with light trails, mist and light
shafts where the notes land, and a lit keyboard with glossy black keys. Their notes, glows
and keyboard are rendered once at the screen's (or the video's) full resolution, so they
stay crisp up to 4K and cost no more per frame than the other designs.

## Video export (YouTube)

**Export video** in the player renders the song to an MP4 in `<song>/videos/`:
720p, 1080p, 1440p or 4K, 16:9 or 9:16 (Shorts, keyboard fitted to the song), 30 or 60 fps, any design, an optional
title card, progress line and watermark. Sound: **Piano** (rendered offline with the
player's own piano, so the video sounds exactly like Play), **Original** (the recording,
lined up with the notes) or none. Every frame is drawn and encoded in full, never
dropped, unlike a screen recording; the GPU's H.264 encoder is used when there is one
(a 4-minute song takes about 2 minutes at 1080p60 and about 5 at 4K60).

## Outputs (in `<out dir>`)

- `synthesia.mid` – audio-aligned performance: Right Hand / Left Hand tracks, per-note
  timing and velocity, sustain pedal (CC64), a per-beat tempo map so bar lines line up
- `synthesia_quantized.mid` – the notation on a grid at one tempo (old behaviour)
- `player.html` – standalone offline player (sampled piano; MIDI / Original / Both)
- `score.musicxml` – fix stray notes in MuseScore
- `guitar_tab.txt`, `guitar_chords.txt`, `guitar.musicxml`, `guitar_melody.mid`
- `song.json` – library metadata incl. alignment stats
- `videos/` – exported falling-notes videos (from the app)
- `work/` – audio, transcription, chunk images, the sheet reading (`omr/`: MusicXML and
  `.reader.json` per system), `align_report.json`,
  `score_notes.json`, `info.json` (`failed_systems` > 0 means some images were not read)

## Pipeline

| Module | Job |
|---|---|
| `pipeline.py` | CLI/orchestration, download video + audio (yt-dlp), OMR passes, alignment, outputs, `run()` / `realign()` with progress + cancel; sheet files and `--recording` |
| `sheets.py` | PDF / image pages (render, light, deskew, curl, systems), MusicXML and MIDI import |
| `video.py` | sample frames, dewarp, find staves, remove cursors, normalize to 20 px staff spacing, page/scroll stitching, split at barlines |
| `prefix.py` | detect a leading clef; draw clef/key/time (Bravura font) in front of cropped systems for Audiveris (the built-in reader carries them from system to system) |
| `omr.py` | engine choice; the built-in reader, or Audiveris in batches (cancellable) |
| `reader/` | the built-in sheet reader: staff geometry, ReaderNet (symbols + line masks), assembly, per-bar rhythm solver, MusicXML + `.reader.json` (per-note `pconf`) |
| `omrfix.py` | the sheet check: bars that don't add up (voices, split bars, re-reads) |
| `score.py` | read MusicXML per chunk, stitch bars, OMR fix-ups, quantized MIDI + MusicXML writers |
| `audio.py` | decode audio (PyAV), piano transcription with pedal (ByteDance model), cache |
| `align.py` | score-to-audio alignment (DTW + note matching + pitch fixes), tempo map, expressive MIDI writer, metrics |
| `guitar.py` | chord naming, melody skyline, fret assignment (Viterbi), tab/chart/XML |
| `player.py`, `web/player/` | web player (exact MIDI timing on the Web Audio clock, renderer + designs, video exporter) and standalone `player.html` writer |
| `export.py` | muxes the exported H.264 stream + audio into the MP4 (PyAV) |
| `library.py` | persistent song library |
| `app/` | pywebview desktop app: API bridge, localhost file server, front end |
| `gui.py` | launches the app (falls back to the old Tk window) |

`docs/CONTRACTS.md` describes the interfaces between these parts.

## Tests

```bash
python -m pytest -q
```

This folder is also the default output folder, so `.gitignore` tracks only the
source (allowlist). Song folders created here are never committed.

Piano samples: Salamander Grand Piano by Alexander Holm, CC BY 3.0
(`sheet2synth/web/player/piano/LICENSE.txt`). Music font: Bravura (OFL).
The arrangements belong to their creators: personal practice use only.
