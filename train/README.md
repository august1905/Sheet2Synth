# Reader training data and benchmark (phases 1 and 2)

Everything here runs in the training env
`C:\Users\augus\s2s_data\venv\Scripts\python.exe`, except
`bench_audiveris.py`, which needs the app's own `python` (Audiveris, music21
reading of MusicXML). Data lives in `C:\Users\augus\s2s_data\reader\`.

| file | purpose |
|---|---|
| `scoregen.py` | seeded procedural piano scores as MEI (`generate(seed) -> (mei, meta)`) |
| `corpus.py` | music21 corpus excerpts as MEI (4-part music reduced to a grand staff) |
| `meisem.py` | semantic truth from MEI (measures, notes, rests, clefs, ottavas, exact durations), checked against Verovio's MIDI |
| `taxonomy.py` | object classes and mask bits (single source of truth) |
| `render.py` | Verovio layout -> page SVG -> raster + masks + geometry, cut into app-style system images |
| `checks.py` | per-sample consistency checks (geometry vs pixels, bar sums, pitch chain) |
| `degrade.py` | on-the-fly video / scan / clean degradations (geometry unchanged) |
| `make_data.py` | multiprocessing writer for train / val / bench |
| `repair.py` | re-render flagged (or given) samples with the current code |
| `scoring.py` | `truth_measures(gt)` (read_chunk-shaped truth) and `compare(pred, truth)` |
| `bench_audiveris.py` | Audiveris baseline on the bench (app env) |
| `reader_data.py`, `train_reader.py` | ReaderNet training (`--resume`, val every 3000 steps, `best.pt` by val score) |
| `eval_reader.py` | a checkpoint on the bench (symbol F1 per class, mask IoU, CPU time) + overlays of real chunks |
| `eval_assembly.py` | assembly + rhythm solver (app env): perfect / noisy / net detections, chained or isolated, vs Audiveris on the bench, pitch-confidence calibration |
| `bench_e2e.py` | whole conversions of the 8 real songs per engine (app env), summary table |

## Regenerating

```
cd C:\Users\augus\Sheet2Synth\train
set PY=C:\Users\augus\s2s_data\venv\Scripts\python.exe
%PY% corpus.py index                      # once: DATA\corpus_index.json
%PY% make_data.py train --count 40000     # DATA\train (one pass; or the two passes below)
%PY% make_data.py val --count 1000        # DATA\val
%PY% make_data.py bench                   # DATA\bench (300 degraded systems)
%PY% repair.py train --manifest           # re-render anything checks flagged
python bench_audiveris.py --parallel 2    # app env -> DATA\bench\audiveris_results.json
```

The train split on disk was written as
`make_data.py train --only gen --count 34500 --workers 12`, then
`make_data.py train --only corpus --count 40700 --workers 12` (the count is
the split total, so the second pass adds about 6,200 corpus systems), then
`repair.py train --manifest`.

`make_data.py` appends to `manifest.jsonl`; to add more samples to an
existing split pass `--start N` with N past the last score index used (the
score index decides the seed: train 0.., val 5,000,000.., bench 9,000,000..;
corpus pieces with index % 10 == 0 are kept out of train). Whether a score
index is procedural or corpus is decided by its seed, so `--only gen` and
`--only corpus` over the same index range cover every job exactly once (the
train split was written that way: procedural pass first, corpus pass after
the corpus index was built). Corpus systems whose voices do not add up to
the bar (music21/Humdrum import gaps, unmetered Renaissance bars) are
dropped, so every voice of every bar in the data sums exactly.

## How a sample is made

1. A score: `scoregen.generate(seed)` (85 %) or `corpus.excerpt(i, rng)` (15 %).
2. `render.random_options` picks the engraving: font (Leipzig, Bravura,
   Leland, Petaluma, Gootville, in rotation), page width 1300-3300 px at
   20 px/space, margins, staff and system spacing, linear/non-linear
   spacing, line widths (staff, stem, barline, thick barline, ledger,
   ledger extension), beam slope, French beams, grace size, tie/slur
   thickness, bracket/hairpin/ottava/ending line widths, lyric size,
   fingering size, multi-rest style, ottava symbols, vertical justification,
   and the text font (Times New Roman, Georgia, Palatino, Garamond, Bookman,
   Century, Cambria, Constantia, Arial, Calibri).
3. Verovio lays out the pages; each page SVG is walked once (`render.Page`):
   every drawn primitive gets a mask class, glyphs get exact boxes from the
   SMuFL metrics of the font (`verovio/data/<font>.xml`), lines are kept as
   geometry.
4. resvg rasterizes the page at exactly 20 px per staff space: the
   anti-aliased image, 5 mask passes (3 classes per pass in separate colour
   channels with multiply blending, so overlapping classes keep all their
   bits; a pixel gets a class when that class covers >= 35 % of it) and a
   flat-colour pass that gives every text its own colour (text boxes).
5. Each system is cut out with the app's own `video.canonicalize` math
   (staff bands at the song layout's fixed positions; the layout's staff gap
   is the page's median gap clamped to 4..13 spaces, 15 % of pages jittered
   by up to 1.5 spaces; the band reaches 8.5 spaces above / 6.5 below or the
   midpoint to the neighbouring system, so neighbours intrude exactly as in
   the app). `render.bands` replicates the band geometry and every sample is
   asserted pixel-identical to `sheet2synth.video.canonicalize` run on the
   same page (staff positions are analytic: S = 20, f = 1, so every band is
   an integer translation and the ground truth moves exactly with it).
6. `checks.check` runs on every sample (results in the json and manifest).

Degradation is NOT baked into train/val: `degrade.degrade(img, rng, kind,
mask)` runs in the data loader. Every kind returns an image on the same
pixel grid, so all geometry and masks stay valid:

- `video`: paper tint/texture, 0-2 app overlays (cursor line with or
  without arrowhead, a cursor the app erased (white strip with grey edges),
  translucent or colour-removed highlight box), resampled through the
  video's native staff spacing (9-24 px, mostly 9-17) with blur, noise and
  JPEG (quality 18-92, sometimes double-compressed on a shifted grid), gamma,
  then the app's own level normalization (85 %).
- `scan`: ink spread or thinning, bleed, broken staff lines, paper and
  uneven light, speckle, holes, sub-pixel warp (<= 0.3 px), resampling,
  optional binarization (threshold 140-200), gamma, app levels.
- `clean`: unchanged.

These were tuned side by side against real chunks from `_dev\qa2\runs`. Bench images are degraded once with fixed
seeds.

## Files per sample

- `NNNNNN.png` - uint8 grayscale, 0 = ink, 255 = paper, 20 px per staff space,
  height = the layout height (`8.5 + 4 + gap + 4 + 6.5` spaces for two staves).
- `NNNNNN.mask.png` - uint16 PNG, pixel = OR of `1 << bit` (bits below).
- `NNNNNN.json` - ground truth (below).
- bench only: `NNNN.png` is the degraded image, `NNNN.clean.png` the clean one,
  `NNNN.mask.png` includes bit 15 for synthetic cursor/highlight pixels.

## Mask bits (`taxonomy.MASK_BITS`)

| bit | class | painted by |
|---|---|---|
| 0 | staff_line | staff lines |
| 1 | ledger_line | ledger lines (notes and rests) |
| 2 | stem | stems |
| 3 | beam | beam polygons |
| 4 | barline_thin | thin barlines, system start line |
| 5 | barline_thick | thick barlines |
| 6 | tie | ties |
| 7 | slur | slurs |
| 8 | tuplet_bracket | tuplet brackets |
| 9 | ending_bracket | volta brackets |
| 10 | ottava_line | 8va/8vb/15ma dashed lines and hooks |
| 11 | text | chord symbols, lyrics (+ hyphens), tempo, fingering, measure numbers, ending labels, words, text dynamics |
| 12 | notehead_any | all noteheads (normal and grace) |
| 13 | other_symbol | every other glyph or line: clefs, accidentals, key/time signatures, rests, flags, dots, articulations, dynamics glyphs, hairpins, pedal marks, brace/bracket, arpeggio, ornaments, tremolo, grace slash, tuplet numbers, ottava numbers, repeat dots |
| 14 | grace | any pixel of a grace-note element (head, stem, flag, slash, accidental, dot, grace-only beams), on top of its own class bit |
| 15 | cursor_or_noise | pixels changed by synthetic cursors / highlight boxes / erasures (only set by `degrade.py`, never in clean train/val masks) |

## Object classes (`taxonomy.CLASSES`, ids are stable, append only)

```
 0 notehead_black   1 notehead_half    2 notehead_whole   3 notehead_breve   4 notehead_x
 5 notehead_small_black  6 notehead_small_half  7 notehead_small_whole
 8 rest_whole   9 rest_half  10 rest_quarter  11 rest_8th  12 rest_16th  13 rest_32nd  14 rest_64th  15 rest_multi
16 acc_sharp   17 acc_flat   18 acc_natural   19 acc_double_sharp   20 acc_double_flat
21 clef_G  22 clef_F  23 clef_C  24 clef_G8vb  25 clef_G8va  26 clef_F8vb  27 clef_perc
28-37 ts_0..ts_9   38 ts_common   39 ts_cut
40 dot_augmentation   41 dot_staccato
42 flag_8th_up  43 flag_8th_down  44 flag_16th_up  45 flag_16th_down  46 flag_32nd_up  47 flag_32nd_down
48 flag_64th_up  49 flag_64th_down   50 grace_slash
51 tuplet_2  52 tuplet_3  53 tuplet_4  54 tuplet_5  55 tuplet_6  56 tuplet_7  57 tuplet_9  58 tuplet_other
59 ottava_8va  60 ottava_8vb  61 ottava_15ma  62 ottava_15mb
63 fermata  64 arpeggio  65 trill  66 ornament_other  67 accent  68 tenuto  69 marcato  70 artic_other
71 repeat_dots  72 segno  73 coda  74 ending_number  75 tremolo  76 measure_number
77 dynamic  78 pedal_mark  79 fingering  80 brace  81 breath_caesura
82 chord_symbol  83 lyric  84 tempo_text  85 text_other  86 hairpin
87 parenthesis  88 bracket
```

Object flags: `keysig` (accidental of a key signature), `cautionary`,
`small` (grace accidental/flag), `change` (mid-system clef), `mrest`
(whole-bar rest), `ratio` (tuplet written n:m), `num` (tuplet number),
`foreign` (belongs to a neighbouring system that intrudes into the band),
`clipped` (the visible fraction of the glyph, present only when < 0.98), `split` (box crosses the band boundary
between two staves).

## Ground-truth json

All coordinates are continuous pixel coordinates of the image: pixel
(row r, column c) covers `[c, c+1) x [r, r+1)`. Durations and onsets are exact
fractions of a quarter note written as strings (`"3/2"`), onsets relative to
the start of the bar; graces have `dur "0"` and the onset of the note they
precede. Staff indices are 0-based (0 = top staff of the system).

```
version, size [H, W]
source     {kind gen|corpus, seed, style | path, group, layout, bars, page, system, n_systems_page, n_pages}
render     {font, text_font, all Verovio options used}
layout     {n_staves, gaps (spaces), tops (px of each staff's top line), S: 20,
            cut: {x0 (page px of column 0), bands [[up, lo, y_dst] per staff]}}
staves     [{index, n, lines [5 y, top->bottom], x0, x1, line_width}]
objects    [{cls, name, bbox [x0,y0,x1,y1], c [cx,cy], owner (MEI/SVG id), staff?, flags...,
             text (texts only)}]
stems      [{x, y0, y1, w, owner (note or chord id), grace?, foreign?}]
beams      [{poly [[x,y]x4], beam (id), level (0 = outermost), covers [note/chord ids whose stems it spans]}]
barlines   [{x, y0, y1, w, kind thin|thick, measure}]
ledgers    [{x0, x1, y, w, staff}]
ties/slurs [{id, start, end (note ids), p0, p1 (end points or null if cut), bbox}]
tuplet_brackets / ottava_lines / ending_brackets  [{pts [[x,y]...], owner, w}]
measures   [{index (bar index in the score), id, n (printed number), bars (multi-rest count), meter [count, unit, sym],
             key (fifths), len_expected, len (actual content length), pickup (metcon false),
             rep_start, rep_end, ending (volta number or 0), left, right (MEI barline types), x0, x1}]
notes      [{id, measure, staff (head staff), stem_staff, layer_staff, layer, pname, oct (written), oct_ges,
             accid (shown), accid_ges, accid_caut, midi (sounding, = Verovio's MIDI), onset, dur, dots,
             wdur (written MEI dur), grace (null|acc|unacc), slash, chord (id or null), beam, tie_start, tie_stop,
             tuplet (id), tuplet_ratio [num, numbase], tuplet_scale, ottava (+-1/+-2 octaves),
             head (bbox or null when cut away), head_cls, visible, stem_dir up|down|null,
             pos (staff position of the head in the image, half spaces above the bottom line),
             pos_written (from clef + written pitch), band_shift (px the cut moved the head relative to its staff)}]
rests      [{id, kind rest|space|mRest|multiRest, measure, staff, layer, onset, dur, dots, wdur, bars?, bbox, ...}]
clefs      [{staff, bbox, name, change, measure}]    clefs_sem [{staff, measure, onset, shape, line, dis, dis_place}]
keysigs    [{staff, x0, x1, n, type, fifths, measure}]
timesigs   [{staff, x0, x1, glyphs, meter, measure}]
ottavas    [{id, staff, dis, place, x0, x1, startid, endid}]
endings    [{x0, x1, owner}]
checks     {verovio_mismatch [...], unknown_svg {...}, problems [...]}
bench only: degradation {kind, seed}
```

`pos` vs `pos_written`: the app's cut pastes every staff band at the
layout's fixed position, split at the midpoint between staves. A head that
lies past that midpoint (low notes of the upper staff, high notes of the
lower one) moves with the other staff's band whenever the system's own staff
gap differs from the layout gap; `band_shift` records that move, and
`pos == pos_written - band_shift / 10` holds for every note (checked).

## Checks (`checks.py`, run on every sample)

- staff lines and stems: centroid of their mask pixels vs the geometry
  (sub-pixel error), noteheads: mask pixels inside the box
- every note has a notehead box inside the image (or is reported as cut)
- every voice of every bar sums to the bar length (pickups: their own length)
- pitch chain: clef + written pitch gives the staff position measured in the
  image; sounding pitch = written pitch + 12 x ottava shift
- every staff starts with a drawn clef
- `meisem.verify`: our pitches equal Verovio's MIDI pitches, our onsets equal
  Verovio's timemap (except where grace notes / arpeggios move MIDI time)
- `render_score(..., check=True)` asserts every cut pixel-identical to
  `video.canonicalize` run on the same page (used in all test renders;
  make_data skips it for speed, the cut code is the same)

Problems are stored per sample (`checks.problems` in the json, `problems`
count in the manifest). `repair.py` re-renders flagged samples (or `--ids`)
with the current code after a fix and rewrites them: json always, image and
mask where they changed (bench: re-degraded with the recorded seed);
`--manifest` rebuilds their manifest lines. Rendering is deterministic, so
an unchanged score gives byte-identical pixels.

## Benchmark and scoring

`DATA\bench`: 300 held-out systems (seeds 9,000,000+, held-out corpus
pieces), one system per score, degraded once: 150 video, 75 scan, 75
clean. `NNNN.png` is what a reader gets, `.clean.png` / `.mask.png` / `.json`
are the truth. 263 procedural / 37 corpus, 61 one-staff / 214 two-staff /
25 three-staff, fonts 58-61 each, 1103 bars, 18,503 notes (272 grace).

`scoring.py`:

- `truth_measures(gt)` turns a sample's truth into exactly what
  `sheet2synth.score.read_chunk` returns for a chunk: per bar `len` and per
  staff `events` `(onset, quarterLength, [midi], grace)`, chord tones in one
  event, ties inside the system joined like music21 `stripTies` (a tie from
  the previous system stays a note of its own, as in the app), notes the
  cut removed are left out.
- `compare(pred, truth)` aligns the bars (Needleman-Wunsch on note overlap,
  so a missed or extra barline costs one bar, not the rest of the system)
  and counts notes matched on (pitch, onset) and (pitch, onset, duration),
  with and without the staff (onset tolerance 0.02 quarter), grace notes
  separately, plus exact bars (every note right incl. staff and duration),
  bars of the right length, bar-count difference and failed reads.
  `summarize(list)` gives P/R/F1 and rates. Sanity: truth vs itself = 1.0
  everywhere; deleting bar 2 of every system gives R 0.75 with the rest
  still aligned; all pitches +1 gives F1 0.008.
- `bench_audiveris.py` (app env) runs `omr.run` + `read_chunk` exactly like
  pass 1 of the app on the 300 degraded images and writes
  `DATA\bench\audiveris_results.json` (per image counts, summary per
  degradation, markdown table).

<!-- audiveris -->
### Audiveris baseline (all 300 bench systems)

| set | systems | notes | F1 pitch+onset | F1 +dur | F1 +dur+staff | grace F1 | exact bars | bar len ok | bar count ok | mean abs bar diff | failed reads |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 75 | 4854 | 0.710 | 0.674 | 0.672 | 0.000 | 0.456 | 0.693 | 0.840 | 0.41 | 8 |
| scan | 75 | 4827 | 0.643 | 0.608 | 0.603 | 0.000 | 0.337 | 0.630 | 0.800 | 0.47 | 10 |
| video | 150 | 8822 | 0.638 | 0.597 | 0.595 | 0.048 | 0.322 | 0.572 | 0.780 | 0.56 | 19 |
| overall | 300 | 18503 | 0.658 | 0.621 | 0.618 | 0.029 | 0.362 | 0.618 | 0.800 | 0.50 | 37 |

Precision / recall on pitch+onset: overall 0.710 / 0.614. OMR wall time 110 min for 300 images with 2 Audiveris processes (44 s per image per process, on a machine shared with data generation and a training run). Per-image counts are in `bench\audiveris_results.json`; the raw Audiveris output is in `bench\audiveris_omr\`.
<!-- /audiveris -->

What the numbers say (first 160 systems): Audiveris loses about a third of
the notes even on clean engraving, so most of its errors are reading
errors, not image quality (clean, scan and video score alike on notes;
video costs barlines: bar count right 80 % vs 93 %). It reads almost no grace notes (they come out
as missing or as full notes), and only a third to under half of the bars
are entirely right. One recurring failure: a measure number next to the
clef read as a G8vb clef, which drops the whole system an octave.

## Data written

| split | systems | from scores | procedural / corpus | 1 / 2 / 3 staves | problems |
|---|---|---|---|---|---|
| `train` | 40,700 (34,500 procedural pass + 6,200 corpus pass) | about 8,000 (6,100 + 1,900) | 85 / 15 % | about 23 / 70 / 7 % | repaired after writing |
| `val` | 1,110 | 218 | 933 / 177 | 287 / 735 / 88 | 0 |
| `bench` | 300 (150 video / 75 scan / 75 clean) | 300 | 263 / 37 | 61 / 214 / 25 | 0 |

Train composition above is from the first 13,700 procedural systems
(fonts 2,665-2,883 each, 792k notes, 40k bars, 0.5 % of notes cut by the
band edge, 0.2 % band-shifted); `train\throughput_gen.json`,
`train\throughput_corpus.json` and `logs\` hold the final run numbers. val
systems are 380-1045 px high (mean 568), 267-3243 px wide (mean 1876).

Throughput (16 GB, 12-thread laptop, shared with other jobs): a score gives
about 5.6 systems; rendering is dominated by resvg (7 raster passes per
page: image + mask groups, about 0.7 s each). The procedural train pass ran
at 5.8-6.0 systems/s with 12 workers on an otherwise quiet machine (about
2 s of CPU per system), dropping to 1-5 systems/s while a training run and
Audiveris shared the CPU; val ran at 1.9/s with 4 workers; bench at 0.4/s
(one system kept per score, then degradation quotas). 40k systems take
about 2 h with 12 workers on a quiet machine. Disk: about 115 KB per system (png + uint16
mask png + json), 4.6 GB for train.

## An app behaviour the ground truth exposes

`video.canonicalize` cuts each staff band at the midpoint between the staves
and pastes it at the layout's fixed staff position. When a system's own
staff gap differs from the layout gap (the layout uses the page median,
clamped to 4..13 spaces), notes written far below the upper staff or far
above the lower staff (past the midpoint) are moved with the *other*
staff's band: the head lands at the wrong distance from its own staff, i.e.
the pitch a reader sees changes, and stems/beams that cross the midpoint are
broken there. Notes beyond the band's outer edge (8.5 spaces above / 6.5
below) are cut off. In the generated data about 0.1 % of notes are moved
(`band_shift`) and 0.6 % cut away (`head: null`); real scores with wide
leaps between the hands will see more. The truth keeps the written pitch;
`pos`/`band_shift` let a reader learn (or a fix verify) the effect.

## Coverage and known gaps

Measured over the first 800 training systems (fraction of systems that
contain the class): noteheads black 100 %, half 39 %, whole 12 %, grace 19 %;
rests 8th 50 %, quarter 31 %, whole 23 %, 16th 39 %, 32nd 1 %; sharps/flats
54 %, naturals 38 %, double accidentals 4-5 %; clef G 96 %, F 79 %, G8vb 2 %;
time-signature digits 4-10 %, common/cut 1-2 %; augmentation dots 67 %,
staccato 29 %; flags 8th 50-63 %, 16th 6-9 %; grace slash 13 %; tuplets 3: 12 %,
6: 5 %, 5/7/2/4 under 1 %; ottava 8va 4 %, 8vb 1 %, 15ma/15mb 0.1 %; fermata
19 %, accents/tenuto 20 %, marcato 9 %, trill/arpeggio 2 %; repeats 6 %,
voltas 3 %; tremolo 1 %; measure numbers 62 %, dynamics 23 %, pedal 20 %,
fingering 12 %, chord symbols 55 %, lyrics 6 %, tempo 4 %, hairpins 17 %;
1/2/3 staves 20/74/6 %.

Gaps (classes exist in the taxonomy but are never or almost never drawn):

- never generated: breve and x noteheads, small half/whole (grace) heads,
  percussion clef, segno / coda, `ts_0`, tuplet 9 / other; 32nd and 64th
  notes only occur beamed (no 32nd/64th flags), 64th rests not seen;
  C clefs (alto/tenor) and G8va/F8vb clefs are rare (about 1 % of scores,
  absent from the first 800 systems); multi-bar rests rare (0.2 %).
- no nested tuplets; no cue-size (non-grace) notes; no glissandi.
- slurs and ties carry end points + bbox, not the full curve (the mask has
  the full curve).
- engraving comes from Verovio only (5 SMuFL fonts, text fonts installed on
  this machine): MuseScore's Leland/Bravura look is covered, Finale
  (Maestro), Sibelius (Opus/Helsinki) and Dorico house styles are not
  reproduced exactly.
- corpus: the `.abc` "books" (O'Neill's, Aird's) parse as multi-tune opuses
  and are skipped (Ryan's Mammoth single tunes are used); Roman-numeral
  analysis files (`.rntxt`) are excluded; corpus systems whose voices do not
  sum to the bar are dropped.
