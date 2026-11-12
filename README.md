# Sheet2Synth

Turns a YouTube video of scrolling or page-turning piano sheet music into a
Synthesia-ready MIDI file, an editable MusicXML score, and guitar tab with chord names.

## Setup

```bash
pip install -r requirements.txt
```

Install Audiveris (free OMR) from https://github.com/Audiveris/audiveris/releases.
It is found in the usual install locations, on PATH, or via the `AUDIVERIS` env var.

## Run

```bash
python -m sheet2synth                      # desktop window
python -m sheet2synth "<url or video>" -o "<out dir>" [options]
```

Options: `--key Eb` and `--time 4/4` (only when the video never shows them),
`--bpm`, `--swing 0.62`, `--start/--end` seconds, `--expand-repeats`,
`--staves`, `--clefs`, `--step`, `--keep-color`, `--no-guitar`,
`--audio` (needs `piano_transcription_inference` + `torch`).

## Outputs (in `<out dir>`)

- `synthesia.mid` – Right Hand / Left Hand tracks
- `score.musicxml` – fix stray notes in MuseScore
- `guitar_tab.txt`, `guitar_chords.txt`, `guitar.musicxml`, `guitar_melody.mid`
- `work/` – chunk images, Audiveris output and logs, `info.json`
  (`failed_systems` > 0 means some images were not read)

## Pipeline

| Module | Job |
|---|---|
| `pipeline.py` | CLI/orchestration, download (yt-dlp), two OMR passes, outputs |
| `video.py` | sample frames, dewarp, find staves, remove cursors, normalize to 20 px staff spacing, page/scroll stitching, split at barlines |
| `prefix.py` | detect a leading clef; draw clef/key/time (Bravura font) where cropped |
| `omr.py` | run Audiveris in batches |
| `score.py` | read MusicXML per chunk, stitch bars, OMR fix-ups, tempo estimate, swing, MIDI + MusicXML writers |
| `guitar.py` | chord naming, melody skyline, fret assignment (Viterbi), tab/chart/XML |
| `audio.py` | optional audio transcription with a hand split |
| `gui.py` | Tkinter window (default output folder: `~/Sheet2Synth`) |

This folder is also the default output folder, so `.gitignore` tracks only the
source (allowlist). Song folders created here are never committed.

Originally copied from the `sheet-to-synthesia` Claude skill. That copy predates
the run that produced `player.html` and the `fixes` counters in `info.json`;
those features are not in this source.

The arrangements belong to their creators: personal practice use only.
