# Sheet2Synth for a YouTube channel - plan (Nov 30)

Goal: take any sheet music, get a MIDI that plays like the reference performance,
and publish a smooth, high-resolution falling-notes video straight from the app.

## What the measurements showed (7 QA songs, current code)

- **Split chords.** The "note misplaced in its bar takes its played time" rule
  (align step 4a) moved single notes of a chord onto the same pitch the performer
  plays elsewhere in the bar. In Sunny, Ballade and Anomalie 9-10 % of chord notes
  sounded 120 ms - 0.9 s away from the rest of their chord (flams, stray notes):
  the "weird timing". Unheard notes timed "by chord" inherited the error.
- **Original / Both playback drifts.** The original recording plays in an
  `<audio>` element that is only nudged towards the MIDI clock; it may sit up to
  ~120 ms off before it is corrected, so A/B listening exaggerates differences.
- **The sheet is often a reduction.** Sunny's performer plays ~2,800 loud notes the
  transcription sheet doesn't show (octave doublings, fills). By the rule "the
  sheet decides which notes" those stay out; that part of "not like the video" is
  by design.
- **The library songs are old** (Nov 12/16), from before the timing fixes: they
  need Re-convert.
- **Renderer**: per-frame `shadowBlur` glows and per-note strokes are expensive at
  high DPI, the clock follows the audio output timestamp (steppy), and there is a
  single look.

## Work

1. **Timing** - a chord heard where the sheet puts it keeps its unheard notes; a
   slipped chord moves as one or not at all; chord timing for unheard notes only
   from notes heard together. Report `chord_spread` in the stats and guard it in
   tests.
2. **Exact A/B** - the original recording is decoded and played on the same Web
   Audio clock as the piano (sample-accurate at 1x; the media element remains
   for other speeds).
3. **Renderer** - a standalone, deterministic `Renderer` (draw(t)) shared by the
   live player and the exporter: jitter-free display clock locked to the audio
   clock, cached sprites instead of shadow blur, full device resolution, 120/144 Hz
   displays honoured. Several designs (themes), hand colours, fall speed, note
   names, keyboard range, particles, clean "recording" view.
4. **Video export** - 720p / 1080p / 1440p / 4K, 16:9 or 9:16 (Shorts), 30/60 fps,
   chosen design; audio = the same piano rendered offline (what Play sounds like),
   the original recording, or none. Frames are drawn by the same renderer and
   hardware-encoded (WebCodecs H.264) in the app, muxed with AAC audio into MP4 by
   PyAV. Progress + cancel; frame-exact (no dropped frames, unlike screen capture).
5. **Sheet-file inputs** - PDF, images (PNG/JPG/TIFF..., several pages),
   MusicXML/MXL (no OMR needed), MIDI; optional performance recording (YouTube link,
   video or audio file) to give the timing, otherwise the score's tempo.
6. **App, docs, tests, QA** - input picker for all sources, export dialog, design
   picker, README; full test suite and real-app QA.

## Status (done, Nov 30)

| Area | Result (measured) |
|---|---|
| Timing | chord notes > 120 ms from their chord: Sunny 10.4 % -> 0.7 %, Ballade 8.9 -> 1.1, Anomalie 9.9 -> 1.3, > 250 ms: 0 everywhere. New stat `split_chord_pct` in song.json `align`. |
| A/B | Original/Both play the recording on the piano's audio clock (sample-exact at 1x). Piano output +6 dB with a limiter (was ~10 dB quieter than a mastered recording; 0 clipped samples on Sunny). |
| Renderer | 8 designs; 0.17-0.3 ms per frame at 2x DPI; frames 16.7-17.0 ms (no drops) at 60 Hz, follows 120/144 Hz; display-clock step error p95 0.3 ms. |
| Export | 1080p60 of a 97 s song in 71 s (encoder ~150 fps); 4K60 and 9:16 verified frame-exact (H.264 High, AAC 48 kHz); piano rendered in parallel (256 s of audio in 4.4 s, identical to a single render at 120 dB SNR), loudness normalized; "Original" audio sample-aligned. |
| Inputs | PDF, images, MusicXML, MIDI, with an optional recording (see docs/INPUTS.md); e.g. Gymnopédie MusicXML + recording through the app: 94.4 % matched, 0 split chords. |
