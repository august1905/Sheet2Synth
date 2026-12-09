# Homemade sheet reader and piano listener

Goal: replace Audiveris (sheet reading) and the ByteDance piano model (listening)
with our own tools that are faster and more accurate *for this app's input*:
sheet-music video frames (mostly digital engraving, some scans) and the
recording that goes with them.

## Why we can beat the general tools here

1. **We know our input.** Chunks are single systems from video frames,
   usually MuseScore/Finale/Sibelius/Dorico engraving at 1080p, sometimes a
   scanned print (the Ballade). Audiveris is tuned for 300-dpi paper scans.
2. **Unlimited exact training data.** We render scores ourselves (Verovio,
   five SMuFL fonts, randomized engraving settings) so every pixel has a known
   meaning, then degrade them the way YouTube does (downscale, H.264/JPEG,
   upscale, cursors, highlight boxes, paper texture, scan noise).
3. **Notation is a constraint system.** Every voice in a bar sums to the time
   signature, and notes that sound together line up horizontally across both
   staves. A solver that uses this picks the right reading where a detector
   is unsure (a missed dot, a beam count, a quintuplet without its "5").
4. **The recording is a second witness.** The listener tells us which pitches
   sound when. Where the image allows two readings, the one the recording
   confirms wins (never inventing notes the image doesn't show).
5. **GPU.** The laptop has an RTX 4070 (8 GB). Training runs in a separate
   CUDA environment; the app runs the small trained models on CPU.

## Architecture

```
chunk image ──► staff finder (classical, exact) ──► normalize to 16 px/interline
            ──► ReaderNet (U-Net, multi-head)
                  heatmaps: noteheads (black/half/whole, normal/small), rests,
                  accidentals, clefs, time-sig digits, dots (augmentation vs
                  staccato), flags, tuplet digits, ottava, fermata ...
                  masks: staff lines, ledger lines, stems, beams, barlines,
                  ties, slurs, tuplet brackets, text (ignored)
            ──► assembly: heads→stems→beams/flags→chords; clef+key+accidentals
                  (+ ottava) → pitch; ties; graces; tuplets; repeats/endings
            ──► rhythm solver: per bar, choose durations/voices that sum to
                  the bar and keep x-columns consistent (beam search over
                  alternatives with detector costs)
            ──► MusicXML (same shape Audiveris writes: 1 part, N staves,
                  voices, default-x) ──► score.read_chunk / omrfix unchanged
```

Engine switch (`--engine`, `$S2S_OMR_ENGINE`, else `omr.DEFAULT_ENGINE`;
`omr.resolve_engine` falls back to whichever engine can run here):

- `reader`: ours reads every system, in order, with one shared state (clefs,
  key, time, ties and ottava lines running on); the sheet check fixes voices
  and split bars but reads nothing again.
- `audiveris`: as before (two passes, the sheet check re-reads systems with
  bad bars at other settings).
- `both`: ours reads every system; Audiveris reads only a chunk ours fails
  on, and the systems whose bars don't add up (the sheet check's re-read
  variants), whose bars are taken where Audiveris's add up.

Each reader note carries `pconf`, how likely its pitch is right (a logistic
on the bar's reading confidence, the clef score and printed accidentals,
fitted on 13k notes of degraded bench images). `pipeline.attach_confidence`
passes it to the stitched notes; in `align.py` the recording may change a
single note's pitch (step 4b) only where `pconf < PITCH_SURE` (0.95). Octave
runs (step 4: 4+ notes heard exactly an octave away, the reader's main
confident error) are not gated.

Listener: our own transcription network with the same output as
`audio.transcribe` (notes, pedal, 100-fps onset/frame/velocity rolls), so
`align.py` keeps working, trained on real piano recordings (MAESTRO) with
YouTube-style augmentation (codec, EQ, reverb, noise, other instruments).

## Code layout

- `sheet2synth/reader/` runtime: `staff.py` (staff geometry), `net.py`
  (ReaderNet), `detections.py` (network output -> glyphs and masks),
  `assemble.py` (all notation rules, `pitch_conf`), `rhythm.py` (per-bar
  solver), `musicxml.py`, `model.py` (data classes), `toy.py` (synthetic
  engraver for tests), `__init__.py` (`read_images(images, out_dir, ...,
  state) -> {image: [musicxml]}` plus `<stem>.reader.json`),
  `models/reader.pt`.
- `sheet2synth/listener/` runtime: `net.py`, `__init__.py`
  (`transcribe(audio) -> same dict as audio.transcribe`), `models/listener.pt`.
- `train/` (tracked, not shipped; see `train/README.md`): data generation
  (`scoregen.py`, `corpus.py`, `meisem.py`, `render.py`, `degrade.py`,
  `make_data.py`, `checks.py`, `repair.py`), `reader_data.py` +
  `train_reader.py` (ReaderNet training), `eval_reader.py` (network),
  `eval_assembly.py` (assembly + solver, bench vs Audiveris, pitch
  calibration), `bench_audiveris.py`, `bench_e2e.py` (whole conversions of
  the real songs per engine). Listener files come with phase 6.
- Data outside the repo: `C:\Users\augus\s2s_data\`.
- Training env: `C:\Users\augus\s2s_data\venv` (CUDA torch, verovio, pymupdf).

## Phases

1. **Renderer + ground truth.** Procedural generator covering piano notation
   (chords, 2 voices/staff, beams incl. cross-staff, tuplets 3/5/6/7, dots,
   ties, graces, ledger lines, accidentals incl. doubles, clef changes, key
   and time changes, 8va/8vb, repeats/endings, rests incl. voice rests) plus
   distractors (chord symbols, lyrics, dynamics, fingering, slurs, pedal,
   articulations, arpeggios, fermatas, text). Also music21's bundled corpus.
   Verovio `getMEI()` gives semantic truth by id; color-coded renders give
   pixel truth by id.
2. **Benchmark first.** Held-out synthetic set (video-like and scan-like),
   scored per note (pitch, onset in bar, duration, staff) and per bar (exact).
   Audiveris runs on the same images for the baseline.
3. **ReaderNet** training (GPU), checked against ground-truth detections.
4. **Assembly + rhythm solver**, developed on ground-truth detections first
   (so it is right independent of the network), then on network output.
5. **Integration** behind `engine=`, tests, the eight real songs: bars that
   pass the sheet check, notes the recording confirms (matched %), unheard
   sheet notes, pitch fixes needed. Visual spot checks of every bar where the
   two engines disagree.
6. **Listener**: data, training, benchmark on held-out MAESTRO (onset F1,
   offset F1) and on the real songs (alignment stats), integration.
7. **Default switch** only when the measurements say ours is better.

Status: phases 1-5 and 7 done for the reader (results below); phase 6 (the
listener) is on hold until it is decided whether the reader's gains leave
enough to win there.

## App issue fixed during integration: each system keeps its staff gap

`video.canonicalize` pasted each staff band at the song's median staff gap
and cut between staves at the midpoint. In a system whose own gap differs
(MuseScore widens systems with big leaps), notes past the midpoint moved with
the other staff and ledger ladders broke, so their pitch changed for any
reader; notes past the band's outer edge were cut off. Measured on the real
videos: Hugo had 75% of its systems more than 1 space off the song's gap
(30% more than 2), the Ballade 38%.

Now a system whose gap differs from the song layout by more than
`video.GAP_TOL` (0.75 spaces) gets its own layout (shared by systems within
tolerance), a scroll continuation keeps its segment's layout, and each chunk
carries its staff tops (`chunk["tops"]`) for the clef prefix and the bar
columns. Measured with the reader (same frames, fix off vs on): Hugo, 19 of
24 systems get their own gap but only 2 of 65 bars read differently; the
Ballade, bars that don't add up 87 -> 86, unheard sheet notes 352 -> 349,
pitch fixes the recording had to make 80 -> 66. A small gain: notes crossing
the midpoint were rarer than the gap mismatch suggested.

## Results (2026-12-03): the reader is the default engine

**Network** (run r1, 60k steps, 6.0M parameters, val score 0.9216): on the
300 held-out bench systems (video, scan, clean) symbol detection F1 0.996,
0.46 s per system on the CPU. Weak classes: treble clef with an 8 below (0
of 6 found: the whole staff reads an octave high; the recording's octave-run
fix catches it), arpeggios, rare tuplet digits.

**Assembly + rhythm solver** on network output, bench, against Audiveris on
the same images:

| Set | Note F1 ours / Audiveris | Exact bars ours / Audiveris | Bar length right ours / Audiveris |
|---|---|---|---|
| Clean | 0.970 / 0.710 | 0.916 / 0.456 | 0.987 / 0.693 |
| Scan | 0.927 / 0.643 | 0.815 / 0.337 | 0.956 / 0.630 |
| Video | 0.931 / 0.638 | 0.806 / 0.322 | 0.963 / 0.572 |

With perfect detections (val, 1,110 systems) 99.5% of bars are exact where
the truth is sound; the rest are crop-band damage and truth bugs.

**Pitch confidence** (`pconf`, degraded bench, 13,185 notes): 81.5% of notes
have `pconf` >= 0.95 and 99.1% of those have the right pitch; the 18.5%
below hold 64% of the pitch errors and 85% of the wrong-or-spurious notes.
The old `conf` (detection x rhythm) says nothing about pitch (1-3% wrong in
every bin).

**The 8 real songs**, whole conversions (`train/bench_e2e.py`: same frames,
cached audio and transcription, only the reading differs). "Heard as
written" = sheet notes the recording plays at the pitch the reading gives,
without pitch fixes (a fix counts as heard in matched %, so a reading the
recording had to correct more looked better there).

| Song | Bars that don't add up (Audiveris / reader / both) | Heard as written | Never heard | Pitch fixes made (refused) | Reading, s |
|---|---|---|---|---|---|
| Gymnopédie | 16 / 5 / 5 | 88.8 / 97.6 / 97.6% | 32 / 10 / 10 | 19 / 1 / 1 | 235 / 14 / 46 |
| Anomalie | 10 / 5 / 5 | 80.9 / 81.4 / 81.4% | 171 / 201 / 201 | 42 / 8 (37) / 8 | 172 / 21 / 66 |
| Ballade | 156 / 88 / 78 | 73.4 / 91.0 / 90.5% | 829 / 358 / 384 | 254 / 55 (57) / 57 | 1206 / 67 / 1443 |
| Cute | 13 / 1 / 0 | 81.8 / 92.4 / 91.9% | 111 / 48 / 54 | 41 / 1 (25) / 1 | 252 / 25 / 96 |
| Hugo | 17 / 8 / 8 | 90.9 / 96.0 / 96.0% | 46 / 19 / 19 | 4 / 1 (2) / 1 | 234 / 21 / 2132 |
| Season | 6 / 1 / 1 | 89.4 / 93.4 / 93.4% | 43 / 41 / 41 | 23 / 0 (15) / 0 | 120 / 11 / 30 |
| Sunny | 72 / 8 / 8 | 77.0 / 79.9 / 79.9% | 411 / 564 / 564 | 241 / 34 (220) / 34 | 520 / 39 / 92 |
| Skating | 24 / 0 / 0 | 84.2 / 87.2 / 87.2% | 175 / 181 / 181 | 50 / 1 (27) / 1 | 177 / 23 / 25 |
| **All** | **314 / 116 / 105** | **79.3 / 88.0 / 87.7%** | 1818 / 1422 / 1454 | 674 / 101 (383) / 103 | 2916 / 221 / 3930 |

- The reader wins on every song; `both` is no better than the reader alone
  and costs Audiveris's time, so `DEFAULT_ENGINE = "reader"`.
- Audiveris's pitch fixes were mostly wrong: of the 354 with a clear
  verdict, 260 (73%) changed a note the reader had read the same way as
  Audiveris (two independent readings agree; the "heard" pitch was another
  instrument, an overtone or the room).
- The refused fixes check out the same way: in Sunny, Audiveris read the
  reader's pitch at 150 of the 220 refused notes and the heard pitch at 9
  (bar 48); in Anomalie 33 of 37 vs 1. More "never heard" notes in those two
  songs are notes the gate kept at the right pitch.
- Left: the Ballade (a scan) still has 88 bars that don't add up of 261;
  runs of small notes that take real time (cadenzas) are read as graces;
  a bar the frame edge cuts where the video never shows the rest (Ballade
  bar 54: its first chord is read, the recording confirms it) stays partial.

## A font the net does not know: Hiromi's Delusion (2026-12-07)

"No One Can Keep Up With This 7/8… (Hiromi Transcription)": a jazz hand
(handwritten-style clefs, digits, flags) the net never saw, in 5 flats, then
4 sharps, then 5 flats, and a meter that changes almost bar by bar: 7/8 with
3/8, 4/8, 6/8 and 8/8 bars, a 4/4 section, a 3/4 section. It came out
"cacophony at the start, timing errors on almost every note". What went
wrong, step by step, and the general rule each step got:

| Where | What went wrong | Rule now (test) |
|---|---|---|
| Key | The clefs are unread, so the key signature was looked for only right after a clef: no key at all; one missed sharp made 4 sharps read as 1 | Without a printed clef the key run may start further in; one accidental the net missed is bridged (`test_key_signature_read_when_the_clef_is_not`, `..._with_an_accidental_the_net_missed`) |
| Clef | The jazz F clef's two dots were read as a chord of small heads: grace notes on every system | Nothing before the opening key/time signature is a note (`test_heads_before_the_opening_key_signature_are_a_clefs_parts`) |
| Prefix | The pipeline drew a Bravura clef/key/time in front of every system for the reader too: the drawn 7/8 fought the printed 3/8 and 4/8 | The prefix is for Audiveris only; the reader carries clefs, key and meter from system to system |
| Time digits | 6 read as 9, 3 as 8, 7 not seen at all, every digit at low confidence | A time signature read without certainty (or seen and not read) leaves the meter to the notes: each bar takes the meter its notes read in, among the digits' readings, the meters the piece used before and the length its notes add up to; changing costs little where a time signature is seen, more where none is (`test_meter_left_to_the_notes_when_time_digits_go_unread`, `test_time_digit_misread_with_doubt_is_overruled_by_the_notes`) |
| Meter, bar 32 | A 7/8 bar (its 7 unseen) read in the 6/8 before it by dropping a dot and halving two eighths | A bar that fits the meter only by bending more than a short bar costs takes a meter it reads in flawlessly (`test_a_bar_bent_to_fit_the_meter_takes_one_it_reads_in_flawlessly`) |
| Meter, bar 33 | A printed 6/8 (its 6 read as 9) where the bar also read in 7/8 | A time signature inside a system marks a change (not at a system's start: that may restate a courtesy one) (`test_a_time_signature_inside_a_system_marks_a_change`) |
| Meter, bar 86 | A printed 6/8 read as 8/8 with a voice skipping time | Where a time signature stands, a gap says the meter is wrong (`test_a_voice_skipping_time_where_a_time_signature_stands_is_the_wrong_meter`) |
| Stitch | Every bar was padded to the piece's 7/8: each 3/8 and 4/8 bar got silent eighths, the 4/4 and 3/4 sections were judged against 7/8 | A bar that fills the meter in effect keeps it (`test_bars_that_fill_their_own_printed_meter_keep_it`) |
| Sheet check | One expected length per system: 35 bars "didn't add up", and a 3/8 + 4/8 pair could be joined into one 7/8 bar | One length per bar; only bars that should have the same length are joined (`test_bars_of_their_own_meter_are_checked_against_it`) |

The reader's meters now match the print on every bar except the 4/4
section, written 8/8 (a 4 read as an 8; same length, same timing), and bars
19-20, read as one overfull bar (the barline where the first-ending bracket
starts was missed). Keys: 5 flats, 4 sharps, 5 flats, all right.

Whole conversion (`train/bench_e2e.py`, song `delusion`): sheet notes
matched with the recording 59.4% -> 69.0%, onset F1 0.473 -> 0.546; 19 of 89
bars still don't add up. What is left is the font: flags and dots the net
misses (eighths read as quarters, dotted notes without their dot), a missed
barline. Those bars are left to the recording's timing; a good conversion
needs the net trained on this kind of jazz font. Not pursued, by the user's
call (2026-12-07): the song was not reconverted.

The other 8 songs, same bench before and after these rules: Gymnopédie,
Anomalie, Cute, Sunny and Skating identical; Ballade 88 -> 81 bars that don't
add up (onset F1 0.807 -> 0.810); Hugo 8 -> 5 (matched 97.5 -> 98.2%); Season
1 -> 0.

## Held notes played twice: Hisaishi's The Name of Life (2026-12-08)

"The Name of Life (Joe Hisaishi Transcription and Harmonic Analysis)": two
voices on most staves, notes tied from one voice's beat to the next, ties
chained over three notes and over system breaks. Held notes came out
struck again. The reader wrote the ties; reading them back lost them:

| Where | What went wrong | Rule now (test) |
|---|---|---|
| `score.read_chunk` | music21's `stripTies` flattens a staff's voices and joins by adjacency: of 236 tie stops, 25 in 11 systems were struck again (chunk 1 bar 1: the E-flat and B-flat tied over beat 3) | Ties join note to note: a note with a tie stop continues the open tie of its own pitch on its staff, in any voice; a chord stays one event unless a tie lengthened part of it (`score.staff_events`; `test_tied_notes_in_two_voices_are_held_not_struck_again`, `test_a_chain_of_ties_over_the_barline_is_one_note`, `test_a_tie_with_no_note_to_end_on_does_not_join_a_later_one`) |
| `score.stitch` | A tie from a system's last note into the next system (written as a tie stop on its first note) was never joined: 3 notes struck again on the downbeat | A tie stop with no tie open continues the same hand's note of that pitch tied out of the system before (`test_a_tie_over_the_system_break_is_one_note`) |
| Reader, ties | An eighth tied to a quarter tied to a half: the two arcs meet over the quarter with a 4-pixel gap right at its centre, so the chain was read eighth -> half and the quarter played again (2 bars) | A gap in the arc over a same-pitch head is where two ties meet (`test_two_ties_meeting_over_a_head_with_a_gap_tie_through_it`) |

The song converted again (old code vs new, same video): sheet notes 1666 ->
1645, matched with the recording 95.1% -> 95.9%, sheet notes unheard 82 ->
68, ties the aligner had to merge 18 -> 12, onset F1 0.654 -> 0.655. No tie
the reader writes is struck twice any more. What is left: ties the net
labels slur (an all-slur arc inside a bar stays a slur) or finds only in
part (its ends short of the heads), about 8 in this song; the aligner
merges them when the recording does not strike the note again. A rule for
partly found arcs was tried on paper and dropped: a chord's ties passing
over another voice's repeated notes look the same.

The other 9 songs, same bench before and after: sheet notes down by 0-18
(Sunny 3158 -> 3140), matched up on 7 (Ballade 92.6 -> 92.9%, Sunny 82.1 ->
82.4%), ties the aligner merges down on 6 (Sunny 47 -> 41), onset F1 up
or within 0.001 (Ballade 0.810 -> 0.812); Delusion 0.546 -> 0.538 (two
notes held longer, the aligner's pitch fixes 32 -> 28: the jazz font song,
not chased).

## Measures of "better"

- Synthetic: note F1 and exact-bar rate vs Audiveris, by degradation type.
- Real songs: bars passing the sheet check; matched % with the recording;
  sheet notes unheard; seconds per system.
- Listener: MAESTRO test onset F1 (ByteDance: 96.7), and on the real songs
  the same alignment stats as above.
