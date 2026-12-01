# Inputs: videos and sheet-music files

Besides a YouTube link or a video of scrolling / page-turning sheet music,
Sheet2Synth takes the sheet music itself as a file: a **PDF**, **page images**,
**MusicXML** or **MIDI**. Give it a **recording** of a performance too and the
MIDI plays like that performance, exactly as it does for a video.

```bash
# PDF (any number of pages)
python -m sheet2synth "Nocturne.pdf" -o "Nocturne"

# page images, in playing order (photos or scans; .png .jpg .jpeg .tif .tiff .bmp .webp)
python -m sheet2synth "page 1.jpg" "page 2.jpg" "page 3.jpg" -o "Gymnopédie"

# MusicXML (.musicxml .xml or compressed .mxl): read directly, no OMR
python -m sheet2synth "Sunny.mxl" -o "Sunny"

# MIDI (.mid .midi)
python -m sheet2synth "Valse.mid" -o "Valse"

# ... timed by a performance: a YouTube link, a video file or an audio file
python -m sheet2synth "Nocturne.pdf" -o "Nocturne" --recording "https://www.youtube.com/watch?v=..."
python -m sheet2synth "Sunny.mxl" -o "Sunny" --recording "Sunny live.mp3"
python -m sheet2synth "page 1.png" "page 2.png" -o "Etude" --recording "lesson.mp4"
```

Pages may come before or after the options (`a.png -o out b.png` works on the
command line). Mixing PDFs and images is fine: every page of every file, in the
order given.

## Supported sources

| Kind | Extensions | How it is read |
|---|---|---|
| YouTube / any link | `https://…` | video + audio downloaded (yt-dlp), as before |
| Video | .mp4 .mkv .webm .mov .avi .m4v .wmv .flv .mpg .mpeg | frames + its own audio, as before |
| PDF | .pdf | pages rendered, then OMR (Audiveris) |
| Images | .png .jpg .jpeg .tif .tiff .bmp .webp | one page per image (a multi-page TIFF gives several), then OMR |
| MusicXML | .musicxml .xml .mxl | read note for note, no OMR |
| MIDI | .mid .midi | read note for note, no OMR |
| Audio | .mp3 .wav .m4a .flac .ogg .opus .aac | only as `--recording`: an audio file alone has no sheet music |

`--recording` takes a YouTube link, a video file (its sound track is used) or an
audio file. It is for sheet-music files only; a video is always timed by its own
audio.

## PDF and images

Each page is prepared the way Audiveris reads best, then cut into systems:

- **Scale**: PDFs are rendered (pdfium) at the resolution that puts the staff
  lines 20 px apart; images are scaled to the same 20 px. Small or low-resolution
  pages are scaled up, huge scans down.
- **Photos and scans**: uneven lighting (shadows, a dark table around the page) is
  evened out, a tilted page is turned straight (up to about 6 degrees) and wavy
  staff lines from a curved book page are straightened. Transparent PNGs are put
  on white; phone photos are turned the way their EXIF orientation says.
- **Systems**: every grand staff (two staves; `--staves 3` for voice + piano,
  `--staves 1` for a single staff) becomes one image in `work/chunks/`, in reading
  order. A page where no such systems are found goes to Audiveris whole, which
  looks for them itself.
- **OMR**: Audiveris reads the systems (in batches; cancelling stops it). The bars
  are stitched into one piece as for videos: key and time signature from the sheet
  (`--key` / `--time` override), `--expand-repeats` plays repeats out.

`work/thumb.jpg` is the top of the first page.

## MusicXML

Read with music21, no recognition step, so nothing is misread:

- notes, chords, ties (merged into held notes), grace notes, pickup bar (placed at
  the end of a whole bar so the bar lines fall where the sheet's do), chord symbols
  (used for the guitar chart), key and time signature, every bar's length;
- **hands**: the upper staff of a piano part is the right hand, the lower staff the
  left. Separate one-staff parts named like "Right Hand" / "RH" / "Treble" or
  "Left Hand" / "LH" / "Bass" go to that hand; two unnamed one-staff parts are a
  grand staff (upper = right). Any other one-staff part is split at `--split`
  (default 60 = middle C: that note and above are the right hand);
- **tempo**: the score's metronome marks and `<sound tempo>` (all of them: tempo
  changes are kept in `synthesia_quantized.mid`).

`score.musicxml` is the input file itself (unzipped if it was .mxl). There is no
thumbnail.

## MIDI

- Notes and velocities are taken from the file; the score notes snap to the
  nearest 16th / 8th-triplet when they are within 1/16 beat of one (a played note
  a little early or late), else to 1/24 beat.
- **Hands**: tracks (or channels) named like "Right Hand" / "RH" / "Treble" /
  "Upper" or "Left Hand" / "LH" / "Bass" / "Lower"; else, with exactly two
  tracks with notes, the higher one is the right hand; else every note is split at
  `--split`. Drum notes (channel 10) are left out.
- Bars come from the file's time signatures (4/4, or `--time`, if it has none);
  the tempo map is the file's.
- **Without a recording, `synthesia.mid` is the input file itself** with a Right
  Hand and a Left Hand track: every note, velocity, pedal (CC64/66/67) and tempo
  change at exactly its original tick. A performance MIDI stays a performance.
- `score.musicxml` is notated from the quantized notes (music21). There is no
  thumbnail.

## The recording (`--recording`)

The rules are the same as for a video's audio: **the sheet decides which notes,
the recording decides when, how long and how loud** (and the sustain pedal).

1. The recording is fetched to `work/audio.<ext>`: an audio file is copied as is,
   a video's sound track is taken out without re-encoding, a YouTube link
   downloads the audio only.
2. The piano transcription model listens to it (on the CPU, a few minutes for a
   typical piece; cached in `work/transcription.npz`).
3. The score is aligned to what was played. A sheet file has no display times to
   anchor on (a video shows each system just before it is played), so the
   alignment finds the music on its own: a spoken or silent intro, a channel
   jingle or applause is skipped, and a few extra passes follow the performer's
   tempo changes. Notes heard but not in the sheet never go into the MIDI; sheet
   notes nobody plays keep their place.
4. `synthesia.mid` plays every sheet note at its written rhythm on the recording's
   tempo curve, with the recording's loudness and pedal (swing detected and kept);
   `--timing performance` puts each heard note where it was played instead.
   `player.html` can play the recording against it ("Original" / "Both").

Tips:

- If the performer plays the repeats, add `--expand-repeats` so the score has them.
- `--no-align` keeps the recording in the folder but writes the grid MIDI.
- `sheet2synth realign "<song dir>"` redoes only the alignment (seconds, from the
  cached transcription), as for videos.
- A performance that changes tempo extremely (a slow introduction four times
  slower than the rest) can be aligned less well than from a video, which shows
  where each system is played.

## Without a recording

`synthesia.mid` is on the score's grid (the MIDI file's own timing for a MIDI
source) at:

1. `--bpm` if given,
2. else the score's tempo mark (MusicXML metronome / `<sound tempo>`; for PDFs and
   images only if Audiveris read a metronome mark, which is rare),
3. else **100 bpm**.

The log says which one was used (`tempo: 72 bpm (the score's tempo mark)`).

## Outputs and song.json

The song folder is the same as for a video (see `docs/CONTRACTS.md`).
`song.json` keeps its schema and adds:

| Field | When | Value |
|---|---|---|
| `source_kind` | always | `"youtube"`, `"video"`, `"pdf"`, `"image"`, `"musicxml"`, `"midi"` (`"unknown"` for an old local video with an unusual extension) |
| `recording` | `--recording` was given | the link, or the absolute path of the file |
| `more` | several page files | absolute paths of the page files after `source`, in order |
| `pages` | PDF / images | number of pages read |

`source` stays the main source: the link, or the first file. `audio` is
`work/audio.<ext>` (the recording) or null; `thumbnail` is null for MusicXML and
MIDI. `work/score_notes.json` has `"anchors": []` for sheet files.

## Converting again

To reproduce a conversion, pass the same source and these arguments to
`pipeline.build_parser().parse_args(...)`:

```python
[source, *more, "-o", out_dir]                # page files right after the source
+ (["--recording", recording] if recording else [])
+ the usual options (--key, --time, --bpm, --swing, --staves, --split,
  --expand-repeats, --no-guitar, --no-align, --title)
```

`more` is a positional argument: with `parse_args` the extra pages must follow
the source directly (the command line itself also accepts them after options).
`source`, `more`, `recording` and `pages` are all in `song.json`.

## Errors

Bad input is reported in one line before anything is made, e.g.
`error: an audio file needs sheet music: use it as --recording`,
`error: sheet file not found: …`, `error: --recording goes with sheet-music files …`.
A failed or cancelled conversion removes the half-made song folder.
