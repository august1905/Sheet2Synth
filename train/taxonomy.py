"""Single source of truth for the reader's ground-truth vocabulary.

* CLASSES: glyph-like object classes (integer ids are STABLE: never renumber,
  only append). Every object record in a sample's json has "cls" (id) and
  "name" (string) from this table.
* MASK_BITS: bit index of each pixel class in the uint16 mask PNG
  (pixel value = OR of (1 << bit) for every class that paints the pixel).

See train/README.md for the full ground-truth schema.
"""

# ---------------------------------------------------------------- objects
_NAMES = [
    # noteheads (normal size)
    "notehead_black", "notehead_half", "notehead_whole", "notehead_breve", "notehead_x",      # 0-4
    # noteheads of grace / cue notes (small)
    "notehead_small_black", "notehead_small_half", "notehead_small_whole",                    # 5-7
    # rests
    "rest_whole", "rest_half", "rest_quarter", "rest_8th", "rest_16th", "rest_32nd",          # 8-13
    "rest_64th", "rest_multi",                                                                # 14-15
    # accidentals (record flag "keysig": true inside key signatures,
    # "cautionary": true for courtesy accidentals, "small": grace accidentals)
    "acc_sharp", "acc_flat", "acc_natural", "acc_double_sharp", "acc_double_flat",            # 16-20
    # clefs (record flag "change": true for a small mid-system clef change)
    "clef_G", "clef_F", "clef_C", "clef_G8vb", "clef_G8va", "clef_F8vb", "clef_perc",         # 21-27
    # time-signature glyphs
    "ts_0", "ts_1", "ts_2", "ts_3", "ts_4", "ts_5", "ts_6", "ts_7", "ts_8", "ts_9",           # 28-37
    "ts_common", "ts_cut",                                                                    # 38-39
    # dots
    "dot_augmentation", "dot_staccato",                                                       # 40-41
    # flags
    "flag_8th_up", "flag_8th_down", "flag_16th_up", "flag_16th_down",                         # 42-45
    "flag_32nd_up", "flag_32nd_down", "flag_64th_up", "flag_64th_down",                       # 46-49
    "grace_slash",                                                                            # 50
    # tuplet numbers (whole number as one object; "tuplet_other" for any other)
    "tuplet_2", "tuplet_3", "tuplet_4", "tuplet_5", "tuplet_6", "tuplet_7", "tuplet_9",       # 51-57
    "tuplet_other",                                                                           # 58
    # ottava marks (the "8"/"8va"/"15ma" text glyph of an ottava line)
    "ottava_8va", "ottava_8vb", "ottava_15ma", "ottava_15mb",                                 # 59-62
    # ornaments / articulations
    "fermata", "arpeggio", "trill", "ornament_other",                                         # 63-66
    "accent", "tenuto", "marcato", "artic_other",                                             # 67-70
    # repeats / navigation
    "repeat_dots", "segno", "coda", "ending_number",                                          # 71-74
    "tremolo",                                                                                # 75
    "measure_number",                                                                         # 76
    # distractors (detected so they can be ignored)
    "dynamic", "pedal_mark", "fingering", "brace", "breath_caesura",                          # 77-81
    "chord_symbol", "lyric", "tempo_text", "text_other",                                      # 82-85
    "hairpin",                                                                                # 86
    # appended after v1 freeze of 0-86
    "parenthesis",          # cautionary-accidental parentheses                              # 87
    "bracket",              # system bracket (straight, with hooks)                           # 88
]
CLASSES = {n: i for i, n in enumerate(_NAMES)}
NAMES = list(_NAMES)
N_CLASSES = len(NAMES)

NOTEHEADS = {CLASSES[n] for n in NAMES if n.startswith("notehead_")}
SMALL_NOTEHEADS = {CLASSES[n] for n in NAMES if n.startswith("notehead_small_")}
RESTS = {CLASSES[n] for n in NAMES if n.startswith("rest_")}
ACCIDENTALS = {CLASSES[n] for n in NAMES if n.startswith("acc_")}
CLEFS = {CLASSES[n] for n in NAMES if n.startswith("clef_")}
TIME_SIG = {CLASSES[n] for n in NAMES if n.startswith("ts_")}
FLAGS = {CLASSES[n] for n in NAMES if n.startswith("flag_")}
TUPLET_NUMS = {CLASSES[n] for n in NAMES if n.startswith("tuplet_")}
TEXTUAL = {CLASSES[n] for n in ("measure_number", "fingering", "chord_symbol", "lyric",
                                "tempo_text", "text_other", "ending_number")}

# ---------------------------------------------------------------- masks
MASK_BITS = {
    "staff_line": 0,
    "ledger_line": 1,
    "stem": 2,
    "beam": 3,
    "barline_thin": 4,
    "barline_thick": 5,
    "tie": 6,
    "slur": 7,
    "tuplet_bracket": 8,
    "ending_bracket": 9,
    "ottava_line": 10,
    "text": 11,             # chord symbols, lyrics, tempo, fingering, measure numbers, ending labels, words
    "notehead_any": 12,     # every notehead, normal or small
    "other_symbol": 13,     # every other glyph/line: clefs, accidentals, rests, flags, dots, dynamics,
                            # articulations, hairpins, pedal, brace, arpeggio, tuplet numbers, ...
    "grace": 14,            # any pixel of a grace-note element (head, stem, flag, beam, slash, accidental)
    "cursor_or_noise": 15,  # synthetic cursor / highlight pixels (set only by degrade.py, never in clean data)
}
MASK_NAMES = sorted(MASK_BITS, key=MASK_BITS.get)


def mask_bit(name):
    return 1 << MASK_BITS[name]


# glyph-object class -> mask bit its pixels are painted into
def mask_for_class(cid):
    n = NAMES[cid]
    if n.startswith("notehead_"):
        return "notehead_any"
    if cid in TEXTUAL:
        return "text"
    return "other_symbol"


# ---------------------------------------------------------------- helpers
REST_BY_DUR = {"1": "rest_whole", "2": "rest_half", "4": "rest_quarter", "8": "rest_8th",
               "16": "rest_16th", "32": "rest_32nd", "64": "rest_64th", "breve": "rest_whole",
               "long": "rest_whole"}
FLAG_BY_DUR = {"8": "8th", "16": "16th", "32": "32nd", "64": "64th"}


def tuplet_class(num):
    n = f"tuplet_{num}"
    return CLASSES.get(n, CLASSES["tuplet_other"])


if __name__ == "__main__":
    for i, n in enumerate(NAMES):
        print(f"{i:3d} {n}")
    print()
    for n in MASK_NAMES:
        print(f"bit {MASK_BITS[n]:2d} {n}")
