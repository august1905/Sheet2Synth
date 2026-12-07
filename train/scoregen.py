"""Procedural generator of realistic piano scores, written as MEI for Verovio.

    from scoregen import generate
    mei, meta = generate(seed)                  # one piece (MEI string + summary)
    mei, meta = generate(seed, knobs={...})     # override any knob (see Knobs)

The music is built in a small in-memory model (Piece > Measure > Staff >
Layer > items) with *sounding* pitches, then spelled (key signature,
accidentals carried through the bar, courtesy accidentals, ottava lines,
clef changes) and serialised as MEI. Everything a reader must decode is
encoded explicitly: displayed accidentals (@accid), gestural ones
(@accid.ges), sounding octave under ottava lines (@oct.ges), stem
directions per voice, beams/tuplets/graces as elements, ties as @tie.

The semantic ground truth is NOT taken from this model: render.py parses
the MEI Verovio returns (toolkit.getMEI()) with meisem.py, and this module's
own summary (`meta["notes"]`) is used only as a cross-check in tests.
"""
import random
from fractions import Fraction as F
from xml.sax.saxutils import escape

# ---------------------------------------------------------------- pitch basics
STEPS = "cdefgab"
SEMI = [0, 2, 4, 5, 7, 9, 11]
SHARP_ORDER = [3, 0, 4, 1, 5, 2, 6]    # F C G D A E B
FLAT_ORDER = [6, 2, 5, 1, 4, 0, 3]     # B E A D G C F
ACC_MEI = {-2: "ff", -1: "f", 0: "n", 1: "s", 2: "x"}          # written (displayed)
ACC_GES = {-2: "ff", -1: "f", 0: "n", 1: "s", 2: "ss"}         # gestural (sounding)
ACC_TXT = {-2: "♭♭", -1: "♭", 0: "", 1: "♯", 2: "x"}


def key_alters(fifths):
    a = [0] * 7
    if fifths > 0:
        for s in SHARP_ORDER[:fifths]:
            a[s] = 1
    elif fifths < 0:
        for s in FLAT_ORDER[:-fifths]:
            a[s] = -1
    return a


def midi_of(d, a):
    return 12 * (d // 7 + 1) + SEMI[d % 7] + a


def d_of_midi_near(m, step):
    """diatonic index with letter `step` closest to midi m"""
    best = None
    for o in range(-1, 10):
        d = o * 7 + step
        x = midi_of(d, 0)
        if best is None or abs(x - m) < abs(best[1] - m):
            best = (d, x)
    return best[0]


# durations (quarters, written) -> (MEI dur, dots)
DUR = {F(8): ("breve", 0), F(6): ("1", 1), F(7): ("1", 2), F(4): ("1", 0), F(3): ("2", 1),
       F(7, 2): ("2", 2), F(2): ("2", 0), F(3, 2): ("4", 1), F(7, 4): ("4", 2), F(1): ("4", 0),
       F(3, 4): ("8", 1), F(7, 8): ("8", 2), F(1, 2): ("8", 0), F(3, 8): ("16", 1),
       F(7, 16): ("16", 2), F(1, 4): ("16", 0), F(3, 16): ("32", 1), F(1, 8): ("32", 0),
       F(1, 16): ("64", 0)}
BEAMABLE = {"8", "16", "32", "64"}


def split_dur(x):
    """Notatable pieces (largest first) whose sum is x (quarters)."""
    out = []
    for v in sorted((k for k in DUR if DUR[k][1] == 0), reverse=True):
        while x >= v:
            out.append(v)
            x -= v
    assert x == 0, x
    return out


# ---------------------------------------------------------------- model
class Note:
    __slots__ = ("d", "a", "staff", "tie", "id", "acc_show", "acc_caut", "acc_paren", "wd")

    def __init__(self, d, a, staff=None):
        self.d, self.a, self.staff = d, a, staff
        self.tie = None
        self.id = None
        self.acc_show = False
        self.acc_caut = False
        self.acc_paren = False
        self.wd = d   # written diatonic index (after ottava)


class Ev:
    """A rhythmic event of one layer: note/chord (notes), rest, space, mRest."""
    __slots__ = ("kind", "w", "notes", "grace", "stem", "artic", "breaksec", "graces",
                 "gslash", "id", "trem", "lyric", "onset", "real", "staff", "tup_scale",
                 "fing", "mrest_bars")

    def __init__(self, kind, w, notes=None):
        self.kind = kind        # "n" note/chord, "r" rest, "s" space, "m" mRest, "M" multiRest
        self.w = F(w)           # written duration (quarters, dots included)
        self.notes = notes or []
        self.grace = None       # None | "unacc" (acciaccatura, slashed) | "acc" (appoggiatura)
        self.stem = None
        self.artic = []
        self.breaksec = None
        self.graces = []        # grace Evs placed before this event
        self.gslash = False
        self.id = None
        self.trem = 0
        self.lyric = None
        self.onset = F(0)
        self.real = F(0)
        self.staff = None       # whole event cross-staff
        self.tup_scale = F(1)
        self.fing = None
        self.mrest_bars = 1


class Tup:
    __slots__ = ("num", "numbase", "items", "bracket", "numvis", "fmt", "id")

    def __init__(self, num, numbase, items):
        self.num, self.numbase, self.items = num, numbase, items
        self.bracket = None     # None = Verovio decides, True/False forced
        self.numvis = True
        self.fmt = "count"
        self.id = None


class Beam:
    __slots__ = ("items", "id")

    def __init__(self, items):
        self.items = items
        self.id = None


class Clef:
    __slots__ = ("shape", "line", "dis", "place", "visible", "id")

    def __init__(self, shape, line, dis=None, place=None, visible=True):
        self.shape, self.line, self.dis, self.place, self.visible = shape, line, dis, place, visible
        self.id = None


CLEFS = {
    "treble": ("G", 2, None, None), "bass": ("F", 4, None, None), "alto": ("C", 3, None, None),
    "tenor": ("C", 4, None, None), "treble8vb": ("G", 2, 8, "below"), "treble8va": ("G", 2, 8, "above"),
    "bass8vb": ("F", 4, 8, "below"),
}
# diatonic index of the bottom staff line for each clef (written position) and
# the octave displacement of the clef (sounding = written position - 7*dis)
CLEF_BOTTOM = {"treble": 4 * 7 + 2, "bass": 2 * 7 + 4, "alto": 3 * 7 + 3, "tenor": 3 * 7 + 1,
               "treble8vb": 4 * 7 + 2, "treble8va": 4 * 7 + 2, "bass8vb": 2 * 7 + 4}
CLEF_SHIFT = {"treble8vb": -7, "treble8va": 7, "bass8vb": -7}   # sounding = drawn + shift


def iter_evs(items):
    for it in items:
        if isinstance(it, Ev):
            yield it
        elif isinstance(it, (Tup, Beam)):
            yield from iter_evs(it.items)


# ---------------------------------------------------------------- knobs
DEFAULT_KNOBS = {
    "p_staves": {1: 0.2, 2: 0.72, 3: 0.08},
    "p_pickup": 0.15,
    "p_repeat": 0.25,
    "p_volta": 0.45,
    "p_key_change": 0.05,
    "p_meter_change": 0.05,
    "p_chord_symbols": 0.4,
    "p_dynamics": 0.5,
    "p_hairpins": 0.3,
    "p_pedal": 0.3,
    "p_fingering": 0.15,
    "p_lyrics": 0.05,
    "p_tempo": 0.3,
    "p_dir_text": 0.15,
    "p_slurs": 0.45,
    "p_artic": 0.5,
    "p_graces": 0.3,
    "p_tuplets": 0.35,
    "p_ties": 0.55,
    "p_ottava": 0.18,
    "p_clef_change": 0.2,
    "p_cross_staff": 0.08,
    "p_two_voices": 0.35,
    "p_ornaments": 0.12,
    "p_arpeggio": 0.08,
    "p_tremolo": 0.03,
    "p_mnum": 0.75,
    "p_multirest": 0.03,
    "p_courtesy": 0.04,
    "p_double_acc": 0.08,
    "p_rare_clef": 0.04,
    "measures": (8, 26),
}

METERS = [  # (count, unit, sym, weight)
    (4, 4, None, 30), (4, 4, "common", 9), (3, 4, None, 17), (2, 4, None, 8), (2, 2, None, 3),
    (2, 2, "cut", 5), (6, 8, None, 9), (3, 8, None, 3), (9, 8, None, 3), (12, 8, None, 4),
    (5, 4, None, 2), (7, 8, None, 2), (5, 8, None, 1), (6, 4, None, 1), (3, 2, None, 1),
]


def wchoice(rng, pairs):
    """pairs: list of (value, weight)"""
    tot = sum(w for _, w in pairs)
    x = rng.random() * tot
    for v, w in pairs:
        x -= w
        if x <= 0:
            return v
    return pairs[-1][0]


# ---------------------------------------------------------------- harmony
MAJ_SCALE_Q = ["M", "m", "m", "M", "M", "m", "d"]      # triad qualities on degrees
MIN_SCALE_Q = ["m", "d", "M", "m", "M", "M", "M"]      # natural minor (V raised below)
TRANS_MAJ = {0: [(3, 3), (4, 3), (5, 2), (1, 2), (2, 1), (0, 1)],
             1: [(4, 5), (6, 1), (0, 1)], 2: [(5, 3), (3, 2)], 3: [(4, 4), (0, 3), (1, 2)],
             4: [(0, 6), (5, 2), (3, 1)], 5: [(1, 3), (3, 3), (4, 2)], 6: [(0, 4), (2, 1)]}


class Chord:
    """A spelled harmony: list of (step, alter) pitch classes, root first."""

    def __init__(self, tones, name, bass=None):
        self.tones = tones          # [(step, alter)] root, third, fifth, [7th, ...]
        self.name = name
        self.bass = bass or tones[0]

    def pcs(self):
        return {(SEMI[s] + a) % 12 for s, a in self.tones}


def note_name(step, alt, ascii_acc=False):
    acc = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "x"}[alt] if ascii_acc else ACC_TXT[alt]
    return STEPS[step].upper() + acc


def build_chord(rng, root_step, kalt, quality, seventh, ext, style, ascii_acc):
    """Spell a chord from a root step in the current key context."""
    r = (root_step, kalt[root_step])
    ivs = {"M": (4, 7), "m": (3, 7), "d": (3, 6), "A": (4, 8)}[quality]

    def tone(steps_up, semis):
        s = (root_step + steps_up) % 7
        want = (SEMI[root_step] + r[1] + semis) % 12
        a = (want - SEMI[s]) % 12
        if a > 6:
            a -= 12
        return (s, a)

    tones = [r, tone(2, ivs[0]), tone(4, ivs[1])]
    qname = {"M": "", "m": "m", "d": "dim", "A": "aug"}[quality]
    if seventh:
        if quality == "M":
            sev = rng.choice([10, 11]) if seventh == "any" else (11 if seventh == "maj" else 10)
        elif quality == "m":
            sev = 10
        elif quality == "d":
            sev = rng.choice([9, 10])
        else:
            sev = 10
        tones.append(tone(6, sev))
        if quality == "M":
            qname = "maj7" if sev == 11 else "7"
        elif quality == "m":
            qname = "m7"
        elif quality == "d":
            qname = "dim7" if sev == 9 else "m7♭5"
        else:
            qname = "aug7"
    if ext and style == "jazz":
        e = rng.choice(["9", "6", "add9", "sus4", "13", "11", "6/9", "b9", "b13", "#11"])
        if e in ("9", "add9"):
            tones.append(tone(1, 2))
            qname = (qname.replace("7", "9") if "7" in qname and qname != "dim7" else qname + "add9")
        elif e == "6":
            tones.append(tone(5, 9))
            qname = qname.replace("maj7", "6").replace("7", "6") if "7" in qname else qname + "6"
        elif e == "6/9":
            tones += [tone(5, 9), tone(1, 2)]
            qname = ("m" if quality == "m" else "") + "6/9"
        elif e == "sus4":
            tones[1] = tone(3, 5)
            qname = (qname.replace("m", "") if qname.startswith("m") and not qname.startswith("maj") else qname) + "sus4"
        elif e == "13":
            tones.append(tone(5, 9))
            qname = qname.replace("7", "13") if "7" in qname else qname + "13"
        elif e == "11":
            tones.append(tone(3, 5))
            qname = qname.replace("7", "11") if "7" in qname else qname + "add11"
        elif e == "b9":
            tones.append(tone(1, 1))
            qname = (qname if "7" in qname else qname + "7") + "♭9"
        elif e == "b13":
            tones.append(tone(5, 8))
            qname = (qname if "7" in qname else qname + "7") + "♭13"
        elif e == "#11":
            tones.append(tone(3, 6))
            qname = (qname if "7" in qname else qname + "7") + "♯11"
    if ascii_acc:
        qname = qname.replace("♭", "b").replace("♯", "#")
    name = note_name(*r, ascii_acc) + qname
    bass = None
    if rng.random() < 0.15:
        bass = tones[rng.choice([1, 2])]
        name += "/" + note_name(*bass, ascii_acc)
    return Chord(tones, name, bass)


class Harmony:
    def __init__(self, rng, fifths, minor, style, ascii_acc):
        self.rng, self.fifths, self.minor, self.style = rng, fifths, minor, style
        self.ascii = ascii_acc
        self.kalt = key_alters(fifths)
        tonic = (fifths * 4) % 7 if not minor else ((fifths * 4) % 7 + 5) % 7
        self.tonic = tonic
        self.deg = 0

    def set_key(self, fifths):
        self.fifths = fifths
        self.kalt = key_alters(fifths)
        self.tonic = (fifths * 4) % 7 if not self.minor else ((fifths * 4) % 7 + 5) % 7

    def scale_alter(self, step):
        return self.kalt[step]

    def next(self):
        rng = self.rng
        self.deg = wchoice(rng, TRANS_MAJ[self.deg])
        deg = self.deg
        root = (self.tonic + deg) % 7
        kalt = list(self.kalt)
        if self.minor:
            q = MIN_SCALE_Q[deg]
            if deg == 4:  # V: raised leading tone
                q = "M"
                lt = (self.tonic + 6) % 7
                kalt[lt] += 1
            if deg == 6 and rng.random() < 0.5:
                q = "d"
                kalt[root] += 1
        else:
            q = MAJ_SCALE_Q[deg]
        # secondary dominant / borrowed chord now and then (chromatic notes)
        if rng.random() < 0.12 and deg in (1, 2, 5):
            q = "M"   # V/x: raise the third
        seventh = None
        p7 = 0.6 if self.style == "jazz" else (0.25 if deg == 4 else 0.1)
        if rng.random() < p7:
            seventh = "maj" if (self.style == "jazz" and deg in (0, 3) and not self.minor) else "min"
            if deg == 4 or q == "M" and deg in (1, 2, 5):
                seventh = "min"
        ext = self.style == "jazz" and rng.random() < 0.5
        return build_chord(rng, root, kalt, q, seventh, ext, self.style, self.ascii)


# ---------------------------------------------------------------- rhythm cells
def _p(s):
    """Parse a cell spec like 'r8 16 16 | t3:8 8 8' into tokens."""
    toks = []
    for part in s.split("|"):
        part = part.strip()
        if not part:
            continue
        if part.startswith("t"):
            head, body = part.split(":")
            if "(" in head:
                num, nb = head[1:].split("(")
                num, nb = int(num), int(nb.rstrip(")"))
            else:
                num = int(head[1:])
                nb = {3: 2, 5: 4, 6: 4, 7: 4, 2: 3, 4: 3, 9: 8}[num]
            toks.append(("t", num, nb, _p(body)))
            continue
        for x in part.split():
            rest = x.startswith("r")
            x = x.lstrip("r")
            dots = len(x) - len(x.rstrip("."))
            base = F(4, int(x.rstrip(".")))
            w = base * (2 - F(1, 2 ** dots))
            toks.append(("r" if rest else "n", w))
    return toks


CELL_Q = {  # one quarter beat: (spec, weights by density 0..3)
    "4": (8, 4, 2, 1), "r4": (1, 1, 0.5, 0.2), "8 8": (2, 6, 4, 2), "r8 8": (0.5, 1.5, 1, 0.5),
    "8 r8": (0.3, 0.8, 0.6, 0.3), "8. 16": (0.3, 1.5, 1.5, 1), "16 8.": (0, 0.3, 0.4, 0.3),
    "8 16 16": (0, 1.5, 2.5, 2), "16 16 8": (0, 1.2, 2, 2), "16 8 16": (0, 0.4, 0.8, 0.8),
    "16 16 16 16": (0, 0.8, 5, 6), "r16 16 16 16": (0, 0.2, 0.8, 0.8), "r16 16 8": (0, 0.2, 0.5, 0.4),
    "t3:8 8 8": (0, 0.8, 1.2, 1), "t3:r8 8 8": (0, 0.1, 0.2, 0.2), "t6:16 16 16 16 16 16": (0, 0.05, 0.4, 0.8),
    "t5:16 16 16 16 16": (0, 0.02, 0.2, 0.4), "t7:16 16 16 16 16 16 16": (0, 0, 0.08, 0.25),
    "32 32 32 32 32 32 32 32": (0, 0, 0.2, 1), "16 16 32 32 32 32": (0, 0, 0.2, 0.6),
    "8.. 32": (0, 0.05, 0.1, 0.1), "t3:16 16 16 | 8": (0, 0.05, 0.2, 0.3), "16 r16 8": (0, 0.1, 0.2, 0.2),
    "16. 32 8": (0, 0.02, 0.15, 0.2),
}
CELL_H = {  # two quarter beats (aligned)
    "2": (6, 2, 0.6, 0.3), "4. 8": (1.5, 2, 1, 0.5), "8 4 8": (0.4, 1.5, 1, 0.4),
    "t3:4 4 4": (0.2, 0.6, 0.5, 0.2), "r2": (0.5, 0.3, 0.1, 0.05), "4 r4": (0.3, 0.3, 0.2, 0.1),
    "r4 4": (0.3, 0.3, 0.2, 0.1), "8 8 4": (0.3, 0.6, 0.4, 0.2),
}
CELL_C = {  # one compound beat (dotted quarter)
    "4.": (6, 3, 1.5, 0.5), "4 8": (4, 4, 2, 1), "8 8 8": (1.5, 5, 4, 2), "8 4": (0.5, 1, 0.6, 0.3),
    "8. 16 8": (0.2, 1.2, 1.2, 0.8), "16 16 16 16 16 16": (0, 0.6, 3, 5), "8 16 16 8": (0, 0.5, 1, 1),
    "16 16 8 8": (0, 0.5, 1, 1), "t2(3):8 8": (0, 0.15, 0.25, 0.2), "r8 8 8": (0.3, 0.8, 0.6, 0.3),
    "4 r8": (0.4, 0.4, 0.2, 0.1), "r4.": (0.3, 0.2, 0.1, 0.05), "8 r8 8": (0.1, 0.3, 0.3, 0.2),
    "t4(3):8 8 8 8": (0, 0.02, 0.1, 0.2),
}
CELL_E = {  # one eighth (in 5/8 7/8 groupings of 2+2+3)
    "8": (5, 4, 2, 1), "16 16": (0, 1, 2, 3), "r8": (1, 0.5, 0.3, 0.2),
}
CELLS_PARSED = {}


def cells(table, density):
    key = (id(table), density)
    if key not in CELLS_PARSED:
        CELLS_PARSED[key] = [(_p(s), w[density]) for s, w in table.items() if w[density] > 0]
    return CELLS_PARSED[key]


def tok_len(t):
    """actual length (quarters) of a token"""
    if t[0] == "t":
        return sum(tok_len(x) for x in t[3]) * F(t[2], t[1])
    return t[1]


def beat_plan(count, unit):
    """Beat groups of a bar: list of (kind, length) kind in q/c/e."""
    if unit == 8 and count % 3 == 0 and count >= 6:
        return [("c", F(3, 2))] * (count // 3)
    if unit == 8 and count == 3:
        return [("c", F(3, 2))]
    if unit == 8:
        groups = {5: [2, 3], 7: [2, 2, 3], 4: [2, 2], 2: [2]}.get(count, [2] * (count // 2) + [1] * (count % 2))
        out = []
        for g in groups:
            out.append(("q", F(1)) if g == 2 else ("c", F(3, 2)) if g == 3 else ("e", F(1, 2)))
        return out
    if unit == 2:
        return [("q", F(1))] * (count * 2)
    return [("q", F(1))] * count


def gen_rhythm(rng, plan, density, allow_tuplets, p_whole=0.0, start=F(0), slow=False):
    """Tokens filling the given beat plan."""
    toks = []
    i = 0
    total = sum(l for _, l in plan)
    if p_whole and rng.random() < p_whole and all(k == "q" for k, _ in plan) and total in split_dur(total)[:1]:
        return [("n", total)]
    while i < len(plan):
        kind, l = plan[i]
        if kind == "q" and i + 1 < len(plan) and plan[i + 1][0] == "q" and rng.random() < (0.5 if slow else 0.22):
            opts = [(c, w) for c, w in cells(CELL_H, density)
                    if allow_tuplets or not any(t[0] == "t" for t in c)]
            toks += wchoice(rng, opts)
            i += 2
            continue
        table = {"q": CELL_Q, "c": CELL_C, "e": CELL_E}[kind]
        opts = [(c, w) for c, w in cells(table, density) if allow_tuplets or not any(t[0] == "t" for t in c)]
        toks += wchoice(rng, opts)
        i += 1
    return toks


# ---------------------------------------------------------------- generator
class Gen:
    def __init__(self, seed, knobs=None):
        self.rng = random.Random(seed)
        self.seed = seed
        self.k = dict(DEFAULT_KNOBS)
        if knobs:
            self.k.update(knobs)
        self.uid = 0

    def nid(self, p):
        self.uid += 1
        return f"{p}{self.uid}"

    def chance(self, key):
        return self.rng.random() < self.k[key]

    # ------------------------------------------------------------ piece plan
    def plan(self):
        rng, k = self.rng, self.k
        self.n_staves = wchoice(rng, list(k["p_staves"].items()))
        self.style = wchoice(rng, [("classical", 4), ("pop", 4), ("jazz", 2), ("romantic", 3),
                                   ("baroque", 1.5), ("etude", 1.5), ("simple", 2)])
        if self.n_staves == 1:
            self.kind1 = wchoice(rng, [("lead", 6), ("melody", 3), ("bassline", 1.2), ("piano1", 1.5)])
        self.kind3 = wchoice(rng, [("voice_piano", 6), ("organ", 2), ("piano_dup", 1)]) if self.n_staves == 3 else None
        self.fifths = wchoice(rng, [(0, 10), (1, 8), (-1, 8), (2, 7), (-2, 7), (3, 5), (-3, 6), (4, 4),
                                    (-4, 4), (5, 2.5), (-5, 2.5), (6, 1.5), (-6, 1.5), (7, 0.7), (-7, 0.7)])
        self.minor = rng.random() < 0.3
        self.ascii_chords = rng.random() < 0.25
        mt = wchoice(rng, [((c, u, s), w) for c, u, s, w in METERS])
        if self.style == "baroque" and mt[1] == 8 and rng.random() < 0.5:
            mt = (4, 4, None)
        self.meter = mt
        lo, hi = k["measures"]
        self.n_meas = rng.randint(lo, hi)
        self.density = {"classical": [1, 2], "pop": [1, 2], "jazz": [1, 2], "romantic": [1, 2],
                        "baroque": [2], "etude": [2, 3], "simple": [0, 1]}[self.style]
        self.harm = Harmony(rng, self.fifths, self.minor, self.style, self.ascii_chords)
        # features
        f = {}
        for name in ("p_chord_symbols", "p_dynamics", "p_hairpins", "p_pedal", "p_fingering", "p_lyrics",
                     "p_tempo", "p_dir_text", "p_slurs", "p_artic", "p_graces", "p_tuplets", "p_ties",
                     "p_ottava", "p_clef_change", "p_cross_staff", "p_two_voices", "p_ornaments",
                     "p_arpeggio", "p_tremolo", "p_mnum", "p_multirest", "p_courtesy", "p_double_acc",
                     "p_rare_clef", "p_pickup", "p_repeat", "p_key_change", "p_meter_change"):
            f[name[2:]] = rng.random() < k[name]
        if self.style in ("pop", "jazz") and rng.random() < 0.5:
            f["chord_symbols"] = True
        if self.n_staves == 1 and self.kind1 == "lead":
            f["chord_symbols"] = rng.random() < 0.9
            f["lyrics"] = rng.random() < 0.3
        if self.n_staves == 3 and self.kind3 == "voice_piano":
            f["lyrics"] = rng.random() < 0.5
        if self.n_staves != 2:
            f["cross_staff"] = False
        self.f = f
        # clefs per staff
        if self.n_staves == 1:
            c = {"lead": "treble", "melody": "treble", "bassline": "bass", "piano1": "treble"}[self.kind1]
            if f["rare_clef"]:
                c = rng.choice(["treble8vb", "alto", "tenor", "bass8vb", "treble8va"] if c == "treble" else ["bass8vb", "tenor"])
            self.clefs = [c]
            self.roles = [{"lead": "melody", "melody": "melody", "bassline": "bassline", "piano1": "melody_harm"}[self.kind1]]
        elif self.n_staves == 2:
            self.clefs = ["treble", "bass"]
            if rng.random() < 0.04:
                self.clefs = ["treble", "treble"]
            if rng.random() < 0.02:
                self.clefs = ["bass", "bass"]
            if f["rare_clef"] and rng.random() < 0.5:
                self.clefs[0] = rng.choice(["alto", "treble8vb"])
            self.roles = [self.rh_role(), self.lh_role()]
        else:
            if self.kind3 == "voice_piano":
                self.clefs = [rng.choice(["treble"] * 5 + ["treble8vb", "bass"]), "treble", "bass"]
                self.roles = ["melody", rng.choice(["chords", "arpeggio", "melody_harm", "chords"]), self.lh_role()]
            elif self.kind3 == "organ":
                self.clefs = ["treble", "bass", "bass"]
                self.roles = [self.rh_role(), "chords_low", "pedal"]
            else:
                self.clefs = ["treble", "treble", "bass"]
                self.roles = ["melody", self.rh_role(), self.lh_role()]
        self.two_voice = [False] * self.n_staves
        if f["two_voices"]:
            for s in range(self.n_staves):
                if self.roles[s] in ("melody", "melody_harm", "chords", "bass_long", "pedal", "chords_low") \
                        and rng.random() < 0.55:
                    self.two_voice[s] = True
            if not any(self.two_voice):
                self.two_voice[0] = True

    def rh_role(self):
        st = self.style
        opts = {"classical": [("melody", 4), ("melody_harm", 3), ("octave_melody", 1), ("arpeggio", 1), ("runs", 1)],
                "pop": [("melody", 3), ("melody_harm", 3), ("chords", 3), ("octave_melody", 1.5)],
                "jazz": [("jazz", 5), ("melody_harm", 2), ("melody", 2), ("chords", 1)],
                "romantic": [("melody_harm", 3), ("octave_melody", 2), ("chords", 2), ("arpeggio", 1.5), ("melody", 2)],
                "baroque": [("melody", 5), ("runs", 2)],
                "etude": [("runs", 4), ("arpeggio", 3), ("melody", 1)],
                "simple": [("melody", 5), ("melody_harm", 2)]}[st]
        return wchoice(self.rng, opts)

    def lh_role(self):
        st = self.style
        opts = {"classical": [("alberti", 3), ("bass_long", 2), ("oompah", 2), ("arpeggio", 2), ("block", 1.5)],
                "pop": [("bass_long", 2), ("octaves", 2), ("arpeggio", 2.5), ("block", 2.5), ("oompah", 1)],
                "jazz": [("walking", 3), ("stride", 2), ("block", 2), ("bass_long", 1)],
                "romantic": [("arpeggio", 4), ("oompah", 2), ("bass_long", 1.5), ("octaves", 1.5)],
                "baroque": [("walking", 3), ("bassline", 3)],
                "etude": [("alberti", 2), ("block", 2), ("octaves", 2), ("arpeggio", 2)],
                "simple": [("bass_long", 4), ("block", 2), ("oompah", 1.5)]}[st]
        return wchoice(self.rng, opts)

    # ------------------------------------------------------------ measure plan
    def measure_plan(self):
        rng = self.rng
        n = self.n_meas
        meters = []
        cur = self.meter
        change_at = rng.randint(n // 3, n - 2) if self.f["meter_change"] and n > 5 else None
        for i in range(n):
            if i == change_at:
                cur = wchoice(rng, [((c, u, s), w) for c, u, s, w in METERS if (c, u, s) != cur])
            meters.append(cur)
        self.meters = meters
        self.keys = []
        kc = rng.randint(n // 3, n - 2) if self.f["key_change"] and n > 5 else None
        fk = self.fifths
        for i in range(n):
            if i == kc:
                fk = max(-7, min(7, fk + rng.choice([-3, -2, -1, 1, 2, 3, 5, -5])))
            self.keys.append(fk)
        self.key_change_at = kc
        self.meter_change_at = change_at
        self.pickup = None
        if self.f["pickup"]:
            c, u, _ = meters[0]
            bl = F(4, u)
            beats = rng.randint(1, max(1, c - 1)) if c > 1 else 1
            if u == 8 and c % 3 == 0:
                beats = rng.choice([1, 2])
            self.pickup = bl * beats
        # repeats / voltas
        self.rep = None
        if self.f["repeat"] and n >= 6:
            a = rng.choice([0, 0, rng.randint(1, n // 2)])
            b = rng.randint(a + 2, n - 2)
            volta = rng.random() < self.k["p_volta"] and b + 1 < n - 1
            self.rep = (a, b, volta)
        # a run of empty bars (multi-measure rest)
        self.mr_span = None
        if self.f["multirest"] and n >= 8:
            for _ in range(10):
                a, k = rng.randint(1, n - 4), rng.randint(2, 4)
                bad = set()
                if self.rep:
                    bad |= {self.rep[0], self.rep[1], self.rep[1] + 1, self.rep[1] + 2}
                bad |= {self.key_change_at, self.meter_change_at}
                if not any(x in bad for x in range(a, a + k + 1)) and                         len(set(self.meters[a:a + k])) == 1 and len(set(self.keys[a:a + k])) == 1:
                    self.mr_span = (a, k)
                    break
        # register plan per staff/measure: clef per measure, ottava
        self.meas_clef = [[self.clefs[s]] * n for s in range(self.n_staves)]
        self.ottava = [[0] * n for _ in range(self.n_staves)]
        if self.f["clef_change"] and n >= 4:
            for _ in range(rng.choice([1, 1, 2])):
                s = rng.randrange(self.n_staves)
                base = self.clefs[s]
                alt = {"treble": "bass", "bass": "treble"}.get(base)
                if not alt:
                    continue
                a = rng.randint(0, n - 2)
                b = min(n, a + rng.randint(1, 4))
                for i in range(a, b):
                    self.meas_clef[s][i] = alt
        if self.mr_span:   # no clef change / ottava inside or right after the empty bars
            a, k = self.mr_span
            for s in range(self.n_staves):
                for i in range(a, min(n, a + k + 1)):
                    self.meas_clef[s][i] = self.clefs[s]
        if self.f["ottava"] and n >= 3:
            s = 0 if self.n_staves < 3 else rng.choice([0, 1])
            if self.n_staves >= 2 and rng.random() < 0.3:
                s = self.n_staves - 1
            a = rng.randint(0, n - 2)
            b = min(n, a + rng.randint(1, 4))
            clef = self.clefs[s]
            up = clef.startswith("treble") or clef in ("alto", "tenor")
            for i in range(a, b):
                if self.meas_clef[s][i] == self.clefs[s]:
                    self.ottava[s][i] = (2 if rng.random() < 0.12 else 1) * (1 if up else -1)
            if self.mr_span:
                for i in range(self.mr_span[0] - 1, min(n, sum(self.mr_span) + 1)):
                    if i >= 0:
                        self.ottava[s][i] = 0
            # same magnitude across the span
            vals = [v for v in self.ottava[s] if v]
            if vals:
                v0 = vals[0]
                self.ottava[s] = [v0 if v else 0 for v in self.ottava[s]]

    # ------------------------------------------------------------ registers
    def register(self, s, i, role):
        """(low, high) sounding diatonic range for staff s in measure i"""
        clef = self.meas_clef[s][i]
        bottom = CLEF_BOTTOM[clef] + CLEF_SHIFT.get(clef, 0)     # sounding pitch of the bottom line
        top = bottom + 8
        ott = self.ottava[s][i] * 7
        if role in ("bass_long", "walking", "bassline", "pedal", "octaves", "stride"):
            lo, hi = bottom - 4, top - 2
        elif role in ("alberti", "block", "oompah", "chords_low", "arpeggio_lh"):
            lo, hi = bottom - 2, top + 1
        else:
            lo, hi = bottom - 1, top + 3
            if role == "octave_melody":
                lo += 5
                hi += 2
        if self.rng.random() < 0.15:   # ledger-line excursions (up to ~6 ledger lines)
            if clef.startswith("treble") and role not in ("bass_long",):
                hi = top + self.rng.randint(3, 12)
            else:
                lo = bottom - self.rng.randint(3, 12)
        return lo + ott, hi + ott

    # ------------------------------------------------------------ build
    def build(self):
        self.plan()
        self.measure_plan()
        rng = self.rng
        n = self.n_meas
        self.measures = []
        prev_pitch = {}
        for i in range(n):
            if i == self.key_change_at:
                self.harm.set_key(self.keys[i])
            c, u, sym = self.meters[i]
            length = F(4 * c, u)
            if i == 0 and self.pickup:
                length = self.pickup
            if i == n - 1 and self.pickup and rng.random() < 0.5 and self.pickup < F(4 * c, u):
                length = F(4 * c, u) - self.pickup
            plan = beat_plan(c, u)
            plan = self.trim_plan(plan, length, from_end=(i == 0 and self.pickup is not None))
            # harmony: one or two chords per bar
            ch = [(F(0), self.harm.next())]
            if length >= 2 and rng.random() < 0.35:
                half = sum(l for _, l in plan[:max(1, len(plan) // 2)])
                ch.append((half, self.harm.next()))
            m = {"i": i, "len": length, "meter": (c, u, sym), "plan": plan, "chords": ch,
                 "staves": [], "key": self.keys[i], "ctrl": []}
            for s in range(self.n_staves):
                layers = self.gen_staff(s, i, m, prev_pitch)
                m["staves"].append(layers)
            self.measures.append(m)
        self.cross_measure_ties()
        self.multirests()
        self.assign_ids()
        self.spell()
        self.fix_ties()
        self.controls()
        return self

    def fix_ties(self):
        """drop tie flags that have no matching partner (same written and
        sounding pitch, same drawn staff) in the next event of the layer"""
        seqs = {}
        for i, m in enumerate(self.measures):
            if m.get("skip"):
                continue
            for s, st in enumerate(m["staves"]):
                for li, layer in enumerate(st):
                    seqs.setdefault((s, li), []).extend((i, ev) for ev in iter_evs(layer))
        for (s, li), seq in seqs.items():
            for k, (i, ev) in enumerate(seq):
                nxt = seq[k + 1] if k + 1 < len(seq) else None
                ok_next = nxt is not None and nxt[0] in (i, i + 1) and nxt[1].kind == "n" and not nxt[1].graces
                for nt in ev.notes:
                    if nt.tie in ("i", "m"):
                        partner = None
                        if ok_next:
                            for n2 in nxt[1].notes:
                                if n2.d == nt.d and n2.a == nt.a and n2.wd == nt.wd and n2.tie in ("t", "m")                                         and (n2.staff or 0) == (nt.staff or 0):
                                    partner = n2
                        if partner is None:
                            nt.tie = "t" if nt.tie == "m" else None
                    if nt.tie in ("t", "m"):
                        prev = seq[k - 1] if k > 0 else None
                        ok = prev is not None and prev[0] in (i, i - 1) and prev[1].kind == "n" and any(
                            n0.d == nt.d and n0.a == nt.a and n0.wd == nt.wd and n0.tie in ("i", "m")
                            for n0 in prev[1].notes)
                        if not ok:
                            nt.tie = "i" if nt.tie == "m" else None

    def trim_plan(self, plan, length, from_end):
        tot = sum(l for _, l in plan)
        if tot == length:
            return plan
        out, acc = [], F(0)
        seq = list(reversed(plan)) if from_end else list(plan)
        for k, l in seq:
            if acc + l <= length:
                out.append((k, l))
                acc += l
            elif acc < length:
                rem = length - acc
                out.append(("q" if rem == 1 else "e" if rem == F(1, 2) else "c" if rem == F(3, 2) else "x", rem))
                acc = length
        if from_end:
            out.reverse()
        return out

    def chord_at(self, m, onset):
        c = m["chords"][0][1]
        for o, ch in m["chords"]:
            if onset >= o:
                c = ch
        return c

    # ------------------------------------------------------------ staves
    def gen_staff(self, s, i, m, prev_pitch):
        rng = self.rng
        role = self.roles[s]
        layers = []
        if self.mr_span and self.mr_span[0] <= i < sum(self.mr_span):
            return [[Ev("m", m["len"])]]
        if m["len"] >= 2 and rng.random() < (0.06 if self.n_staves > 1 else 0.03) and i > 0:
            ev = Ev("m", m["len"])
            return [[ev]]
        if self.n_staves == 3 and s == 0 and self.kind3 == "voice_piano" and rng.random() < 0.15:
            return [[Ev("m", m["len"])]]
        l1 = self.gen_layer(s, i, m, role, prev_pitch, voice=1)
        layers.append(l1)
        if self.two_voice[s] and rng.random() < 0.7:
            l2 = self.gen_layer(s, i, m, "inner" if s == 0 or self.clefs[s] == "treble" else "bass_long",
                                prev_pitch, voice=2)
            layers.append(l2)
            for ev in iter_evs(l1):
                ev.stem = "up"
            for ev in iter_evs(l2):
                ev.stem = "down"
            self.separate_voices(l1, l2)
            if rng.random() < 0.5:   # hidden voice-2 rests (MuseScore users delete them)
                for j, it in enumerate(l2):
                    if isinstance(it, Ev) and it.kind == "r" and rng.random() < 0.6:
                        it.kind = "s"
        return layers

    def separate_voices(self, l1, l2):
        """keep voice 2 below voice 1 wherever they sound together (shift whole
        voice-2 events down by octaves), then drop duplicate chord notes"""
        v1 = [(e.onset, e.onset + e.real, min(n.d for n in e.notes)) for e in iter_evs(l1) if e.notes]
        for ev in iter_evs(l2):
            if not ev.notes:
                continue
            lows = [lo for a, b, lo in v1 if a < ev.onset + ev.real and ev.onset < b]
            if lows:
                lo = min(lows)
                top = max(n.d for n in ev.notes)
                k = 0
                while top - 7 * k >= lo and k < 3:
                    k += 1
                for n in ev.notes:
                    n.d -= 7 * k
            seen, keep = set(), []
            for n in ev.notes:
                if n.d not in seen:
                    seen.add(n.d)
                    keep.append(n)
            ev.notes = keep

    def plan_for(self, m, density):
        return m["plan"]

    def gen_layer(self, s, i, m, role, prev_pitch, voice):
        rng = self.rng
        dens = rng.choice(self.density)
        if role in ("bass_long", "pedal", "inner", "chords_low"):
            dens = max(0, dens - 2) if role != "inner" else max(0, dens - 1)
        if role in ("alberti",):
            dens = max(dens, 1)
        if role in ("runs", "arpeggio") and voice == 1:
            dens = max(dens, 2)
        if role == "walking":
            dens = 0
        allow_t = self.f["tuplets"] and role not in ("bass_long", "pedal", "walking")
        slow = role in ("bass_long", "pedal", "inner", "chords_low", "block", "chords")
        plan = m["plan"]
        if role == "walking":
            toks = [("n", l) for _, l in plan]
        elif role in ("alberti", "arpeggio", "runs") and voice == 1:
            unit = F(1, 4) if dens >= 2 else F(1, 2)
            toks = []
            for k, l in plan:
                if k == "x":
                    toks += [("n", x) for x in split_dur(l)]
                    continue
                cnt = l / unit
                if cnt.denominator == 1:
                    toks += [("n", unit)] * int(cnt)
                else:
                    toks += [("n", x) for x in split_dur(l)]
            qb = [j for j, (kk, _) in enumerate(plan) if kk == "q"]
            if allow_t and rng.random() < 0.15 and qb:
                # a beat of sextuplets / triplets
                toks = self.retuplet(toks, plan, rng.choice(qb), unit)
        elif role == "oompah":
            toks = []
            for k, l in plan:
                toks += [("n", x) for x in split_dur(l)] if k != "c" else [("n", F(1)), ("n", F(1, 2))]
        else:
            toks = []
            for k, l in plan:
                if k == "x":
                    toks += [("n", x) for x in split_dur(l)]
            if not toks:
                toks = gen_rhythm(rng, plan, dens, allow_t, p_whole=0.15 if slow else 0.03, slow=slow)
        # tokens -> events with onsets
        items = self.tokens_to_items(toks)
        self.timeline(items, F(0), F(1))
        total = sum(ev.real for ev in iter_evs(items))
        assert total == m["len"], (total, m["len"], toks, plan)
        self.pitch_layer(items, s, i, m, role, prev_pitch, voice)
        if voice == 1 and self.f["graces"] and role in ("melody", "melody_harm", "octave_melody", "jazz", "runs"):
            self.add_graces(items, s, i, m)
        items = self.beam(items, m)
        return items

    def retuplet(self, toks, plan, j, unit):
        start = sum(l for _, l in plan[:j])
        out, t = [], F(0)
        done = False
        for tk in toks:
            if not done and t == start:
                done = True
                if unit == F(1, 4):
                    out.append(("t", 6, 4, [("n", F(1, 4))] * 6))
                else:
                    out.append(("t", 3, 2, [("n", F(1, 2))] * 3))
                skip = plan[j][1]
            if done and start <= t < start + plan[j][1]:
                t += tk[1]
                continue
            out.append(tk)
            t += tk[1]
        return out

    def tokens_to_items(self, toks):
        items = []
        for t in toks:
            if t[0] == "t":
                tp = Tup(t[1], t[2], self.tokens_to_items(t[3]))
                r = self.rng.random()
                tp.bracket = None if r < 0.5 else (False if r < 0.8 else True)
                tp.numvis = self.rng.random() > 0.08
                if not tp.numvis:
                    tp.bracket = None if tp.bracket is False else tp.bracket
                if t[1] in (5, 6, 7) and self.rng.random() < 0.08:
                    tp.fmt = "ratio"
                items.append(tp)
            else:
                items.append(Ev("r" if t[0] == "r" else "n", t[1]))
        return items

    def timeline(self, items, t, scale):
        for it in items:
            if isinstance(it, Ev):
                it.onset = t
                it.tup_scale = scale
                it.real = it.w * scale
                t += it.real
            elif isinstance(it, Tup):
                t = self.timeline(it.items, t, scale * F(it.numbase, it.num))
            elif isinstance(it, Beam):
                t = self.timeline(it.items, t, scale)
        return t

    # ------------------------------------------------------------ pitches
    def scale_pitch(self, d, m):
        """sounding alter of diatonic d in the key (plus harmonic minor LT)"""
        kalt = key_alters(m["key"])
        return kalt[d % 7]

    def nearest_chord_tone(self, d, chord, up=None):
        best = None
        for s, a in chord.tones[:4]:
            for o in range(-2, 3):
                dd = (d // 7 + o) * 7 + s
                if up is True and dd < d or up is False and dd > d:
                    continue
                if best is None or abs(dd - d) < abs(best[0] - d):
                    best = (dd, a)
        return best

    def chord_voicing(self, chord, top, n, spread=False, jazz=False, max_span=8):
        """n notes of the chord at or below diatonic `top`, within one hand's
        reach (max_span diatonic steps below the top note)"""
        tones = chord.tones[:]
        if not jazz:
            tones = tones[:4]
        out = []
        d = top
        cand = []
        for o in range(-3, 2):
            for s, a in tones:
                dd = (top // 7 + o) * 7 + s
                if dd <= top:
                    cand.append((dd, a))
        cand.sort(reverse=True)
        used = set()
        step = 2 if spread else 1
        for dd, a in cand:
            if len(out) >= n:
                break
            pc = (SEMI[dd % 7] + a) % 12
            if pc in used and len(used) < len(tones):
                continue
            if out and out[-1][0] - dd < 1:
                continue
            if top - dd > max_span:
                break
            out.append((dd, a))
            used.add(pc)
        return out

    def pitch_layer(self, items, s, i, m, role, prev_pitch, voice):
        rng = self.rng
        lo, hi = self.register(s, i, role)
        key = (s, voice)
        cur = prev_pitch.get(key)
        if cur is None or not (lo - 3 <= cur <= hi + 3):
            cur = rng.randint(lo + (hi - lo) // 3, hi - (hi - lo) // 4)
        evs = [e for e in iter_evs(items) if e.kind == "n"]
        arp_i = rng.randrange(4)
        direction = rng.choice([-1, 1])
        p_rest = 0.0
        for k, ev in enumerate(evs):
            chord = self.chord_at(m, ev.onset)
            strong = ev.onset.denominator == 1
            if role in ("melody", "melody_harm", "octave_melody", "jazz", "inner"):
                if strong and rng.random() < 0.7:
                    d, a = self.nearest_chord_tone(cur + rng.choice([-2, -1, 0, 1, 2]), chord)
                else:
                    step = wchoice(rng, [(-1, 4), (1, 4), (-2, 2), (2, 2), (0, 1), (-3, 1), (3, 1), (4, 0.4), (-4, 0.4), (7, 0.2), (-7, 0.2)])
                    d = cur + step
                    a = self.scale_pitch(d, m)
                    ct = {(SEMI[x] + y) % 12 for x, y in chord.tones}
                    if rng.random() < 0.04:   # chromatic neighbour
                        a += rng.choice([-1, 1])
                    elif self.f["double_acc"] and rng.random() < 0.06:
                        a = a + (1 if a > 0 else -1 if a < 0 else rng.choice([-1, 1]))
                        if rng.random() < 0.3:
                            a = 2 if a > 0 else -2
                    a = max(-2, min(2, a))
                if d > hi:
                    d -= 7 if d - 7 >= lo else (d - hi)
                if d < lo:
                    d += 7 if d + 7 <= hi else (lo - d)
                if role == "inner" and voice == 2:
                    d = min(d, hi - 3)
                cur = d
                notes = [(d, a)]
                if role == "melody_harm" and (strong or rng.random() < 0.3) and ev.w >= F(1, 2):
                    notes += self.chord_voicing(chord, d - 2, rng.choice([1, 2, 2, 3]))
                elif role == "octave_melody":
                    notes.append((d - 7, a))
                    if rng.random() < 0.4 and ev.w >= F(1, 2):
                        notes += self.chord_voicing(chord, d - 2, 1)
                elif role == "jazz" and ev.w >= F(1, 2) and rng.random() < 0.7:
                    notes += self.chord_voicing(chord, d - 1, rng.choice([2, 3, 4]), jazz=True)
            elif role in ("chords", "chords_low", "block"):
                top = cur + rng.choice([-1, 0, 0, 1])
                top = max(lo + 4, min(hi, top))
                n = rng.choice([3, 3, 4, 4, 5, 6]) if role != "chords_low" else rng.choice([2, 3])
                notes = self.chord_voicing(chord, top, n, jazz=self.style == "jazz")
                if self.style == "jazz" and rng.random() < 0.3 and len(notes) >= 3:
                    # add a cluster second (heads on both sides of the stem)
                    dd, aa = notes[1]
                    notes.append((dd + 1, self.scale_pitch(dd + 1, m)))
                cur = top
            elif role in ("bass_long", "pedal", "bassline", "walking", "octaves", "stride", "oompah", "alberti",
                          "arpeggio", "runs"):
                notes = self.lh_notes(role, ev, k, evs, chord, lo, hi, m, cur, arp_i, direction)
                if role in ("arpeggio", "runs", "walking", "bassline"):
                    cur = notes[0][0]
            else:
                notes = [(cur, self.scale_pitch(cur, m))]
            # dedupe and order
            seen, nl = set(), []
            for d, a in sorted(notes, key=lambda x: -x[0]):
                if d in seen:
                    continue
                seen.add(d)
                nl.append(Note(d, a))
            ev.notes = nl
            if role not in ("walking", "bassline") and rng.random() < 0.025 and not strong:
                ev.kind = "r"
                ev.notes = []
        prev_pitch[key] = cur
        # cross-staff notes (LH arpeggio rising into the treble staff / RH chord dipping into bass)
        if self.f["cross_staff"] and self.n_staves == 2 and rng.random() < 0.5:
            other = 1 if s == 0 else 0
            for ev in iter_evs(items):
                for nt in ev.notes:
                    if s == 1 and nt.d >= 4 * 7 + 0 and role in ("arpeggio", "alberti", "block", "oompah"):
                        nt.staff = 1
                    if s == 0 and nt.d <= 3 * 7 + 5 and role in ("chords", "melody_harm", "octave_melody"):
                        nt.staff = 2
                # a whole chord on one staff: keep all notes together or split (cross-staff chord)
        # ties between repeated notes
        if self.f["ties"]:
            for a_, b_ in zip(evs, evs[1:]):
                if a_.kind == "n" and b_.kind == "n" and a_.notes and rng.random() < 0.07 and not a_.graces:
                    b_.notes = [Note(n.d, n.a, n.staff) for n in a_.notes]
                    for n1, n2 in zip(a_.notes, b_.notes):
                        n1.tie = "i" if n1.tie is None else "m"
                        n2.tie = "t"
        # articulations / ornaments
        if self.f["artic"]:
            pa = rng.choice([0.05, 0.12, 0.25])
            arts = wchoice(rng, [(["stacc"], 5), (["acc"], 3), (["ten"], 2), (["marc"], 1), (["stacc", "ten"], 0.5), (["stacciss"], 0.5)])
            for ev in evs:
                if ev.kind == "n" and rng.random() < pa:
                    ev.artic = list(arts)
        if self.f["tremolo"]:
            for ev in evs:
                if ev.kind == "n" and ev.w >= F(1) and ev.tup_scale == 1 and rng.random() < 0.15:
                    ev.trem = rng.choice([1, 2, 3])
        if self.f["lyrics"] and ((self.n_staves == 1) or (self.n_staves == 3 and s == 0)) and voice == 1:
            for ev in evs:
                if ev.kind == "n" and not any(n.tie in ("t", "m") for n in ev.notes):
                    ev.lyric = rng.choice(SYLS)
        if self.f["fingering"] and voice == 1:
            for ev in evs:
                if ev.kind == "n" and rng.random() < 0.25:
                    ev.fing = rng.choice("12345")

    def lh_notes(self, role, ev, k, evs, chord, lo, hi, m, cur, arp_i, direction):
        rng = self.rng
        bass_s, bass_a = chord.bass
        b = None
        for o in range(0, 9):
            dd = o * 7 + bass_s
            if lo <= dd <= hi:
                b = dd
                break
        if b is None:
            b = lo
        first = ev.onset == 0 or (k > 0 and self.chord_at(m, evs[k - 1].onset) is not chord)
        if role in ("bass_long", "pedal", "bassline", "walking"):
            if role == "walking" and not first:
                d = cur + rng.choice([-2, -1, 1, 2, 3, -3])
                d = max(lo, min(hi, d))
                return [(d, self.scale_pitch(d, m))]
            if role == "bassline" and not (first or ev.onset.denominator == 1):
                d = cur + rng.choice([-1, 1, -2, 2])
                d = max(lo, min(hi, d))
                return [(d, self.scale_pitch(d, m))]
            out = [(b, bass_a)]
            if role == "bass_long" and rng.random() < 0.35 and b + 7 <= hi + 3:
                out.append((b + 7, bass_a))
            return out
        if role == "octaves":
            d = b if first or rng.random() < 0.5 else self.nearest_chord_tone(b + rng.choice([2, 4]), chord)[0]
            a = bass_a if d == b else self.scale_pitch(d, m)
            return [(d, a), (d + 7, a)] if d + 7 <= hi + 4 else [(d, a)]
        if role == "stride":
            if ev.onset.denominator == 1 and int(ev.onset) % 2 == 0:
                return [(b - 7 if b - 7 >= lo - 2 else b, bass_a), (b if b - 7 >= lo - 2 else b + 7, bass_a)]
            return self.chord_voicing(chord, hi, 3, jazz=self.style == "jazz")
        if role == "oompah":
            L = m["len"]
            if ev.onset == 0 or (L >= 4 and ev.onset == L / 2) or (first and ev.onset.denominator == 1):
                if ev.onset != 0 and rng.random() < 0.5:
                    d5 = self.nearest_chord_tone(b + 4, chord)
                    return [d5] if d5 else [(b, bass_a)]
                return [(b, bass_a)]
            return self.chord_voicing(chord, min(hi, b + 9), rng.choice([2, 3]))
        tones = []
        for o in range(-1, 4):
            for s, a in chord.tones[:4]:
                dd = (b // 7 + o) * 7 + s
                lim = b + (9 if role == "alberti" else 13)
                if not (self.f["cross_staff"] and self.n_staves == 2):
                    lim = min(lim, hi + 2)
                if b <= dd <= lim:
                    tones.append((dd, a))
        tones.sort()
        if not tones:
            tones = [(b, bass_a)]
        if role == "alberti":
            tri = tones[:3] if len(tones) >= 3 else tones * 3
            pat = [0, 2, 1, 2]
            return [tri[pat[k % 4] % len(tri)]]
        if role == "arpeggio":
            idx = k % (2 * len(tones) - 2) if len(tones) > 1 else 0
            if idx >= len(tones):
                idx = 2 * len(tones) - 2 - idx
            return [tones[idx]]
        if role == "runs":
            d = cur + direction
            if d > hi or d < lo:
                direction = -direction
                d = cur + direction
            return [(d, self.scale_pitch(d, m))]
        return [(b, bass_a)]

    def add_graces(self, items, s, i, m):
        rng = self.rng
        for ev in iter_evs(items):
            if ev.kind != "n" or not ev.notes or rng.random() > 0.1:
                continue
            top = ev.notes[0]
            kind = wchoice(rng, [("acciaccatura", 6), ("appoggiatura", 1.5), ("group", 2.5)])
            if kind == "group":
                k = rng.choice([2, 3, 3, 4])
                gs = []
                for j in range(k):
                    d = top.d - (k - j) * rng.choice([1, 1, -1])
                    g = Ev("n", F(1, 4) if rng.random() < 0.7 else F(1, 8), [Note(d, self.scale_pitch(d, m))])
                    g.grace = "unacc" if rng.random() < 0.15 else "acc"
                    gs.append(g)
                ev.graces = gs
            else:
                d = top.d + rng.choice([1, -1, 1, 2])
                g = Ev("n", F(1, 2) if rng.random() < 0.8 else F(1, 4), [Note(d, self.scale_pitch(d, m))])
                g.grace = "unacc" if kind == "acciaccatura" else "acc"
                ev.graces = [g]
            for g in ev.graces:
                g.onset = ev.onset
                g.real = F(0)

    # ------------------------------------------------------------ beams
    def beam(self, items, m):
        """group beamable events into Beam items (within beats / half bars)."""
        rng = self.rng
        p_rest_in = 0.35
        c, u, _ = m["meter"]
        group = F(1) if u == 4 else F(3, 2) if (u == 8 and c % 3 == 0) else F(1)
        if u == 4 and c in (2, 4) and rng.random() < 0.5:
            group = F(2)    # 8ths beamed by half bar (MuseScore 4/4 style)
        if u == 2:
            group = F(2)
        if u == 8 and c in (5, 7):
            group = None    # by plan
        bounds = []
        if group is None:
            t = F(0)
            for _, l in m["plan"]:
                bounds.append(t)
                t += l
        out = []
        cur = []

        def gid(t):
            if group is None:
                return max(i for i, b in enumerate(bounds) if b <= t)
            return t // group

        def flush():
            nonlocal cur
            # strip rests at edges
            while cur and cur[0].kind != "n":
                out.append(cur.pop(0))
            tail = []
            while cur and cur[-1].kind != "n":
                tail.insert(0, cur.pop())
            if len([e for e in cur if e.kind == "n"]) >= 2:
                b = Beam(cur)
                # secondary beam breaks at beats inside a half-bar beam
                for j in range(1, len(cur)):
                    if cur[j].onset.denominator == 1 and cur[j].w < F(1, 2) or (
                            cur[j].w <= F(1, 4) and cur[j - 1].w <= F(1, 4) and rng.random() < 0.03):
                        cur[j - 1].breaksec = 1
                out.append(b)
            else:
                out.extend(cur)
            out.extend(tail)
            cur = []

        for it in items:
            if isinstance(it, Tup):
                flush()
                inner = [x for x in it.items if isinstance(x, Ev)]
                if len(inner) == len(it.items) and all(DUR[e.w][0] in BEAMABLE for e in inner) and \
                        sum(1 for e in inner if e.kind == "n") >= 2 and rng.random() < 0.95:
                    it.items = [Beam(it.items)]
                out.append(it)
                continue
            ev = it
            beamable = DUR[ev.w][0] in BEAMABLE and ev.kind in ("n", "r")
            if not beamable:
                flush()
                out.append(ev)
                continue
            if cur and gid(ev.onset) != gid(cur[0].onset):
                flush()
            if ev.kind == "r" and rng.random() > p_rest_in:
                flush()
                out.append(ev)
                continue
            cur.append(ev)
        flush()
        return out

    # ------------------------------------------------------------ ties over barlines
    def cross_measure_ties(self):
        rng = self.rng
        if not self.f["ties"]:
            return
        for i in range(len(self.measures) - 1):
            if self.rep and i in (self.rep[1],):
                continue
            for s in range(self.n_staves):
                if rng.random() > 0.12:
                    continue
                L1, L2 = self.measures[i]["staves"][s], self.measures[i + 1]["staves"][s]
                if not L1 or not L2:
                    continue
                e1 = [e for e in iter_evs(L1[0])][-1]
                e2 = [e for e in iter_evs(L2[0])][0]
                if e1.kind != "n" or e2.kind != "n" or e2.graces:
                    continue
                if self.meas_clef[s][i] != self.meas_clef[s][i + 1] or self.ottava[s][i] != self.ottava[s][i + 1]:
                    continue
                e2.notes = [Note(n.d, n.a, n.staff) for n in e1.notes]
                for n1, n2 in zip(e1.notes, e2.notes):
                    n1.tie = "i" if n1.tie is None else "m"
                    n2.tie = "t"
                e2.lyric = None

    def multirests(self):
        """a planned run of empty bars becomes one multi-measure rest"""
        if not self.mr_span:
            return
        a, k = self.mr_span
        m0 = self.measures[a]
        for st in m0["staves"]:
            ev = Ev("M", m0["len"])
            ev.mrest_bars = k
            st[:] = [[ev]]
        m0["multirest"] = k
        for i in range(a + 1, a + k):
            self.measures[i]["skip"] = True

    # ------------------------------------------------------------ ids
    def assign_ids(self):
        for m in self.measures:
            m["id"] = self.nid("m")
            for st in m["staves"]:
                for layer in st:
                    self._ids(layer)

    def _ids(self, items):
        for it in items:
            if isinstance(it, Ev):
                for ev in it.graces + [it]:
                    ev.id = self.nid({"n": "e", "r": "r", "s": "s", "m": "mr", "M": "mm"}[ev.kind])
                    for nt in ev.notes:
                        nt.id = self.nid("n")
                    if len(ev.notes) == 1:
                        ev.notes[0].id = ev.id
            elif isinstance(it, Tup):
                it.id = self.nid("t")
                self._ids(it.items)
            elif isinstance(it, Beam):
                it.id = self.nid("b")
                self._ids(it.items)

    # ------------------------------------------------------------ spelling
    def drawn_staff(self, s, nt, ev):
        return (nt.staff or ev.staff or (s + 1)) - 1

    def spell(self):
        """written pitches (ottava), clef ranges, displayed accidentals"""
        rng = self.rng
        prev_altered = [dict() for _ in range(self.n_staves)]
        for i, m in enumerate(self.measures):
            kalt = key_alters(m["key"])
            per_staff = [[] for _ in range(self.n_staves)]
            for s, st in enumerate(m["staves"]):
                for layer in st:
                    for ev in iter_evs(layer):
                        for j, g in enumerate(ev.graces):
                            for nt in g.notes:
                                ds = self.drawn_staff(s, nt, g)
                                per_staff[ds].append((ev.onset, j - 100, nt))
                        for nt in ev.notes:
                            ds = self.drawn_staff(s, nt, ev)
                            per_staff[ds].append((ev.onset, 0, nt))
            for ds, lst in enumerate(per_staff):
                lst.sort(key=lambda x: (x[0], x[1]))
                state = {}
                ott = self.ottava[ds][i] * 7
                altered_now = {}
                for _, _, nt in lst:
                    nt.wd = nt.d - ott
                    # ottava never applies to notes cross-staffed from another staff's octave
                    d = nt.wd
                    cur = state.get(d, kalt[d % 7])
                    if nt.tie in ("t", "m"):
                        nt.acc_show = False
                        continue
                    if nt.a != cur:
                        nt.acc_show = True
                        state[d] = nt.a
                        altered_now[d] = nt.a
                    elif self.f["courtesy"] and (d in prev_altered[ds] and prev_altered[ds][d] != nt.a) \
                            and rng.random() < 0.8:
                        nt.acc_show = True
                        nt.acc_caut = True
                        nt.acc_paren = rng.random() < 0.5
                    elif rng.random() < 0.004:
                        nt.acc_show = True
                        nt.acc_caut = True
                        nt.acc_paren = rng.random() < 0.6
                prev_altered[ds] = altered_now

    # ------------------------------------------------------------ control events
    def controls(self):
        rng = self.rng
        f = self.f
        n_st = self.n_staves
        ms = self.measures
        for i, m in enumerate(ms):
            ctrl = m["ctrl"]
            c, u, _ = m["meter"]

            def ts(onset):
                return float(1 + onset * F(u, 4))
            # chord symbols
            if f["chord_symbols"]:
                for o, ch in m["chords"]:
                    if o < m["len"]:
                        ctrl.append(f'<harm staff="1" tstamp="{ts(o):g}" place="above">{escape(ch.name)}</harm>')
            # dynamics
            if f["dynamics"] and (i == 0 or rng.random() < 0.2):
                dyn = rng.choice(["p", "pp", "mp", "mf", "f", "ff", "sfz", "fp", "ppp", "sf", "rfz"])
                st = 1 if n_st == 1 else rng.choice([1, 2]) if n_st == 2 else 2
                o = rng.choice([F(0)] + [o for o, _ in m["chords"]])
                ctrl.append(f'<dynam staff="{st}" tstamp="{ts(o):g}" place="below">{dyn}</dynam>')
            if f["hairpins"] and rng.random() < 0.25:
                st = 1 if n_st == 1 else rng.choice([1, 2])
                span = rng.choice([0, 0, 1])
                end = i + span if i + span < len(ms) else i
                l2 = ms[end]["meter"]
                b2 = rng.uniform(1.5, 1 + float(ms[end]["len"] * F(l2[1], 4)) - 0.01)
                ctrl.append(f'<hairpin staff="{st}" tstamp="1" tstamp2="{end - i}m+{b2:.2f}" '
                            f'form="{rng.choice(["cres", "dim"])}" place="below"/>')
            if f["pedal"] and n_st >= 2:
                if rng.random() < 0.7:
                    st = n_st
                    ctrl.append(f'<pedal staff="{st}" tstamp="1" dir="down"/>')
                    ctrl.append(f'<pedal staff="{st}" tstamp="{float(1 + m["len"] * F(u, 4)) - 0.25:g}" dir="up"/>')
            if f["dir_text"] and rng.random() < 0.12:
                txt = rng.choice(["dolce", "cresc.", "dim.", "rit.", "a tempo", "legato", "espress.", "poco rit.",
                                  "sempre p", "con pedale", "rall.", "accel.", "leggiero", "cantabile"])
                st = rng.randint(1, n_st)
                ctrl.append(f'<dir staff="{st}" tstamp="1" place="{rng.choice(["above", "below"])}">'
                            f'<rend fontstyle="italic">{txt}</rend></dir>')
            if i == 0 and f["tempo"]:
                bpm = rng.choice([60, 66, 72, 76, 80, 84, 88, 92, 96, 100, 108, 112, 120, 126, 132, 138, 144, 160])
                unit, glyph = ("4", "") if u != 8 or c % 3 else ("4.", "")
                word = rng.choice(["", "", "Andante ", "Allegro ", "Moderato ", "Adagio ", "Swing ", "Lento ",
                                   "Allegretto ", "Slowly ", "Moderately "])
                dot = "" if unit == "4." else ""
                if rng.random() < 0.75:
                    ctrl.append(f'<tempo staff="1" tstamp="1" place="above" mm="{bpm}" mm.unit="4">{escape(word)}'
                                f'<rend glyph.auth="smufl">{glyph}{dot}</rend> = {bpm}</tempo>')
                else:
                    ctrl.append(f'<tempo staff="1" tstamp="1" place="above">{escape(word.strip() or "Allegro")}</tempo>')
            # per staff: slurs, ottava, ornaments, fermata, arpeggio
            for s, st in enumerate(m["staves"]):
                evs = [e for layer in st[:1] for e in iter_evs(layer) if e.kind == "n"]
                if f["slurs"] and len(evs) >= 2 and rng.random() < 0.4:
                    a = rng.randrange(0, len(evs) - 1)
                    b = rng.randrange(a + 1, len(evs))
                    end = evs[b]
                    if rng.random() < 0.25 and i + 1 < len(ms):
                        nxt = [e for layer in ms[i + 1]["staves"][s][:1] for e in iter_evs(layer) if e.kind == "n"]
                        if nxt:
                            end = nxt[rng.randrange(len(nxt))]
                    ctrl.append(f'<slur staff="{s + 1}" startid="#{evs[a].id}" endid="#{end.id}"/>')
                if f["ornaments"] and evs and rng.random() < 0.15:
                    e = rng.choice(evs)
                    kind = wchoice(rng, [("trill", 3), ("mordent", 2), ("turn", 1)])
                    if kind == "trill":
                        ctrl.append(f'<trill staff="{s + 1}" startid="#{e.id}"/>')
                    elif kind == "mordent":
                        ctrl.append(f'<mordent staff="{s + 1}" startid="#{e.id}" form="{rng.choice(["lower", "upper"])}"/>')
                    else:
                        ctrl.append(f'<turn staff="{s + 1}" startid="#{e.id}"/>')
                if f["arpeggio"] and rng.random() < 0.2:
                    chords = [e for e in evs if len(e.notes) >= 3]
                    if chords:
                        ctrl.append(f'<arpeg plist="#{rng.choice(chords).id}"/>')
                if evs and i == len(ms) - 1 and rng.random() < 0.5:
                    ctrl.append(f'<fermata staff="{s + 1}" startid="#{evs[-1].id}"/>')
                elif evs and rng.random() < 0.02:
                    ctrl.append(f'<fermata staff="{s + 1}" startid="#{rng.choice(evs).id}"/>')
                if evs and rng.random() < 0.01:
                    ctrl.append(f'<breath staff="{s + 1}" tstamp="{ts(evs[-1].onset + evs[-1].real) - 0.01:.2f}"/>')
                if f["fingering"]:
                    for e in evs:
                        if e.fing:
                            ctrl.append(f'<fing staff="{s + 1}" startid="#{e.notes[0].id}" '
                                        f'place="{"above" if s == 0 else "below"}">{e.fing}</fing>')
        # ottava spans
        for s in range(n_st):
            i = 0
            while i < len(ms):
                v = self.ottava[s][i]
                if not v:
                    i += 1
                    continue
                j = i
                while j + 1 < len(ms) and self.ottava[s][j + 1] == v:
                    j += 1
                first = [e for layer in ms[i]["staves"][s] for e in iter_evs(layer) if e.kind == "n"]
                last = [e for layer in ms[j]["staves"][s] for e in iter_evs(layer) if e.kind == "n"]
                if first and last:
                    first.sort(key=lambda e: e.onset)
                    last.sort(key=lambda e: e.onset + e.real)
                    dis = 8 if abs(v) == 1 else 15
                    place = "above" if v > 0 else "below"
                    ms[i]["ctrl"].append(f'<octave xml:id="ott{s + 1}_{i}" staff="{s + 1}" startid="#{first[0].id}" endid="#{last[-1].id}" '
                                         f'dis="{dis}" dis.place="{place}"/>')
                else:   # no notes to hang the line on: undo the shift
                    for k in range(i, j + 1):   # (grace and cross-staff notes drawn here too)
                        self.ottava[s][k] = 0
                        for s2 in range(n_st):
                            for layer in ms[k]["staves"][s2]:
                                for e in iter_evs(layer):
                                    for g in e.graces:
                                        for nt in g.notes:
                                            if self.drawn_staff(s2, nt, g) == s:
                                                nt.wd = nt.d
                                    for nt in e.notes:
                                        if self.drawn_staff(s2, nt, e) == s:
                                            nt.wd = nt.d
                i = j + 1


SYLS = ["la", "da", "love", "you", "the", "heart", "night", "come", "a-", "way", "in", "my", "dream", "sky",
        "oh", "be", "light", "home", "sing", "to", "me", "and", "now", "time", "so", "free", "fly", "Ah"]


# ---------------------------------------------------------------- MEI output
def pitch_attrs(nt, gen, s_draw, ev):
    d = nt.wd
    step, octv = STEPS[d % 7], d // 7
    out = [f'pname="{step}" oct="{octv}"']
    if nt.wd != nt.d:
        out.append(f'oct.ges="{nt.d // 7}"')
    child = ""
    ges = f' accid.ges="{ACC_GES[nt.a]}"'   # always explicit (Verovio matches ties by gestural pitch)
    if nt.acc_show and nt.acc_caut:
        enc = ' enclose="paren"' if nt.acc_paren else ""
        child = f'<accid accid="{ACC_MEI[nt.a]}"{ges} func="caution"{enc}/>'
    else:
        if nt.acc_show:
            out.append(f'accid="{ACC_MEI[nt.a]}"')
        if ges:
            out.append(ges.strip())
    if nt.tie:
        out.append(f'tie="{nt.tie}"')
    if nt.staff:
        out.append(f'staff="{nt.staff}"')
    return " ".join(out), child


def dur_attrs(w):
    dur, dots = DUR[w]
    return f'dur="{dur}"' + (f' dots="{dots}"' if dots else "")


def ev_xml(ev, gen, s):
    out = []
    for g in ev.graces:
        pass
    if ev.graces:
        gx = [ev_xml(g, gen, s) for g in ev.graces]
        if len(ev.graces) >= 2 and all(DUR[g.w][0] in BEAMABLE for g in ev.graces):
            out.append("<beam>" + "".join(gx) + "</beam>")
        else:
            out.extend(gx)
    if ev.kind == "r":
        out.append(f'<rest xml:id="{ev.id}" {dur_attrs(ev.w)}/>')
        return "".join(out)
    if ev.kind == "s":
        out.append(f'<space xml:id="{ev.id}" {dur_attrs(ev.w)}/>')
        return "".join(out)
    if ev.kind == "m":
        out.append(f'<mRest xml:id="{ev.id}"/>')
        return "".join(out)
    if ev.kind == "M":
        out.append(f'<multiRest xml:id="{ev.id}" num="{ev.mrest_bars}"/>')
        return "".join(out)
    attrs = [dur_attrs(ev.w)]
    if ev.grace:
        attrs.append(f'grace="{ev.grace}"')
    if ev.stem:
        attrs.append(f'stem.dir="{ev.stem}"')
    if ev.artic:
        attrs.append(f'artic="{" ".join(ev.artic)}"')
    if ev.breaksec:
        attrs.append(f'breaksec="{ev.breaksec}"')
    if ev.trem:
        attrs.append(f'stem.mod="{ev.trem}slash"')
    lyr = f'<verse n="1"><syl>{escape(ev.lyric)}</syl></verse>' if ev.lyric else ""
    if len(ev.notes) == 1:
        pa, child = pitch_attrs(ev.notes[0], gen, s, ev)
        x = f'<note xml:id="{ev.notes[0].id}" {" ".join(attrs)} {pa}>{child}{lyr}</note>'
        # the event id is the note id for single notes
    else:
        inner = []
        for nt in ev.notes:
            pa, child = pitch_attrs(nt, gen, s, ev)
            inner.append(f'<note xml:id="{nt.id}" {pa}>{child}</note>')
        x = f'<chord xml:id="{ev.id}" {" ".join(attrs)}>{"".join(inner)}{lyr}</chord>'
    if ev.trem:
        x = f"<bTrem>{x}</bTrem>"
    out.append(x)
    return "".join(out)


def items_xml(items, gen, s):
    out = []
    for it in items:
        if isinstance(it, Ev):
            out.append(ev_xml(it, gen, s))
        elif isinstance(it, Beam):
            out.append(f'<beam xml:id="{it.id}">' + items_xml(it.items, gen, s) + "</beam>")
        elif isinstance(it, Tup):
            a = [f'num="{it.num}" numbase="{it.numbase}"']
            if it.bracket is not None:
                a.append(f'bracket.visible="{str(it.bracket).lower()}"')
            if not it.numvis:
                a.append('num.visible="false"')
            if it.fmt == "ratio":
                a.append('num.format="ratio"')
            out.append(f'<tuplet xml:id="{it.id}" {" ".join(a)}>' + items_xml(it.items, gen, s) + "</tuplet>")
        elif isinstance(it, Clef):
            out.append(clef_xml(it))
    return "".join(out)


def clef_xml(c):
    a = f'shape="{c.shape}" line="{c.line}"'
    if c.dis:
        a += f' dis="{c.dis}" dis.place="{c.place}"'
    if not c.visible:
        a += ' visible="false"'
    return f"<clef {a}/>"


def staffdef_attrs(clef, fifths, meter):
    sh, ln, dis, pl = CLEFS[clef]
    a = f'clef.shape="{sh}" clef.line="{ln}"'
    if dis:
        a += f' clef.dis="{dis}" clef.dis.place="{pl}"'
    a += f' key.sig="{key_sig_str(fifths)}"'
    c, u, sym = meter
    a += f' meter.count="{c}" meter.unit="{u}"'
    if sym:
        a += f' meter.sym="{sym}"'
    return a


def key_sig_str(f):
    return "0" if f == 0 else f"{abs(f)}{'s' if f > 0 else 'f'}"


def to_mei(gen, title=None):
    ms = gen.measures
    n_st = gen.n_staves
    defs = []
    for s in range(n_st):
        defs.append(f'<staffDef n="{s + 1}" lines="5" {staffdef_attrs(gen.clefs[s], ms[0]["key"], ms[0]["meter"])}/>')
    if n_st == 1:
        grp = f'<staffGrp>{defs[0]}</staffGrp>'
    elif n_st == 2:
        bar = "true" if gen.rng.random() < 0.9 else "false"
        grp = f'<staffGrp symbol="brace" bar.thru="{bar}">{"".join(defs)}</staffGrp>'
    else:
        if gen.kind3 == "voice_piano":
            grp = f'<staffGrp>{defs[0]}<staffGrp symbol="brace" bar.thru="true">{defs[1]}{defs[2]}</staffGrp></staffGrp>'
        else:
            grp = f'<staffGrp symbol="bracket" bar.thru="true">{"".join(defs)}</staffGrp>'
    body = []
    cur_clef = list(gen.clefs)
    rep = gen.rep
    mnum = gen.f["mnum"]
    start_n = 0 if gen.pickup else 1
    in_ending = None
    for i, m in enumerate(ms):
        if m.get("skip"):
            continue
        # score-level changes
        sd = []
        if i > 0 and m["key"] != ms[i - 1]["key"]:
            sd.append(f'key.sig="{key_sig_str(m["key"])}"')
        if i > 0 and m["meter"] != ms[i - 1]["meter"]:
            c, u, sym = m["meter"]
            sd.append(f'meter.count="{c}" meter.unit="{u}"' + (f' meter.sym="{sym}"' if sym else ""))
        if sd:
            body.append(f"<scoreDef {' '.join(sd)}/>")
        # endings
        if rep and rep[2]:
            a, b, _ = rep
            if i == b and in_ending is None:
                body.append('<ending xml:id="end1" n="1" label="1.">')
                in_ending = 1
            elif i == b + 1 and in_ending == 1:
                body.append("</ending>")
                body.append('<ending xml:id="end2" n="2" label="2.">')
                in_ending = 2
            elif i == b + 2 and in_ending == 2:
                body.append("</ending>")
                in_ending = None
        attrs = [f'xml:id="{m["id"]}"']
        if mnum:
            attrs.append(f'n="{i + start_n}"')
        mc, mu, _ = m["meter"]
        if m["len"] != F(4 * mc, mu):      # pickup, or the last bar completing it
            attrs.append('metcon="false"')
        if rep and i == rep[0] and rep[0] > 0:
            attrs.append('left="rptstart"')
        right = None
        if rep and i == rep[1]:
            right = "rptend"
        if i + 1 < len(ms) and (ms[i + 1]["key"] != m["key"]) and not right:
            right = "dbl"
        if i == len(ms) - 1:
            right = "end" if not right else right
        if right:
            attrs.append(f'right="{right}"')
        x = [f"<measure {' '.join(attrs)}>"]
        for s, st in enumerate(m["staves"]):
            x.append(f'<staff n="{s + 1}">')
            want = gen.meas_clef[s][i]
            for li, layer in enumerate(st):
                pre = ""
                if want != cur_clef[s]:
                    sh, ln, dis, pl = CLEFS[want]
                    # one drawn clef; the other layers get a hidden copy (pitch context).
                    # The drawn one comes last: Verovio redraws the clef at the next
                    # system start with the visibility of the last clef it saw
                    pre = clef_xml(Clef(sh, ln, dis, pl, visible=(li == len(st) - 1)))
                x.append(f'<layer n="{li + 1}">{pre}{items_xml(layer, gen, s)}</layer>')
            cur_clef[s] = want
            x.append("</staff>")
        x.extend(m["ctrl"])
        x.append("</measure>")
        body.append("".join(x))
    if in_ending:
        body.append("</ending>")
    head = '<meiHead><fileDesc><titleStmt><title/></titleStmt><pubStmt/></fileDesc></meiHead>'
    mei = ('<?xml version="1.0" encoding="UTF-8"?>\n'
           '<mei xmlns="http://www.music-encoding.org/ns/mei" meiversion="5.0">'
           f'{head}<music><body><mdiv><score><scoreDef>{grp}</scoreDef><section>'
           + "".join(body) + "</section></score></mdiv></body></music></mei>")
    return mei


def summary(gen):
    """Model-side note list (sounding midi, onset, real duration) for cross-checks."""
    out = []
    for i, m in enumerate(gen.measures):
        for s, st in enumerate(m["staves"]):
            for li, layer in enumerate(st):
                for ev in iter_evs(layer):
                    for g in ev.graces:
                        for nt in g.notes:
                            out.append({"id": nt.id, "measure": i, "staff": s + 1, "layer": li + 1,
                                        "midi": midi_of(nt.d, nt.a), "onset": str(ev.onset), "dur": "0",
                                        "grace": True})
                    for nt in ev.notes:
                        out.append({"id": nt.id, "measure": i, "staff": s + 1, "layer": li + 1,
                                    "midi": midi_of(nt.d, nt.a), "onset": str(ev.onset), "dur": str(ev.real),
                                    "grace": False})
    return out


def generate(seed, knobs=None):
    g = Gen(seed, knobs).build()
    mei = to_mei(g)
    meta = {"seed": seed, "style": g.style, "n_staves": g.n_staves, "roles": g.roles, "clefs": g.clefs,
            "fifths": g.fifths, "meter": list(g.meter[:2]) + [g.meter[2]], "measures": g.n_meas,
            "features": {k: v for k, v in g.f.items() if v}, "notes": summary(g)}
    return mei, meta


if __name__ == "__main__":
    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    mei, meta = generate(seed)
    sys.stdout.reconfigure(encoding="utf-8")
    print(mei)
