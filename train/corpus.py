"""Real music from music21's bundled corpus, as MEI for render.render_score.

Pieces are excerpted (6-20 bars) and laid out like piano music:
  * 4-part pieces (Bach chorales, string quartets, Renaissance polyphony)
    are reduced to a grand staff: two upper parts as voices 1/2 of the treble
    staff, two lower parts as voices 1/2 of the bass staff (stems up/down);
  * 2-3 part pieces (piano, voice + piano) keep their staves;
  * single-line tunes (fiddle tunes, lead sheets) stay one staff.
music21 writes MusicXML, Verovio imports it and gives the MEI we render (so
the semantics and the drawing come from the same encoding).

    build_index()            # once: scans the corpus -> DATA/corpus_index.json
    mei, meta = excerpt(i, rng)
"""
import copy
import functools
import json
import os
import random
import warnings

import verovio

warnings.filterwarnings("ignore")
DATA = r"C:\Users\augus\s2s_data\reader"
INDEX = os.path.join(DATA, "corpus_index.json")
GROUPS = {   # corpus folder -> (group, max pieces)
    "bach": ("chorale", 450), "beethoven": ("quartet", 40), "mozart": ("quartet", 40), "haydn": ("quartet", 20),
    "palestrina": ("polyphony", 120), "monteverdi": ("polyphony", 40), "josquin": ("polyphony", 10),
    "schumann_robert": ("piano", 10), "schumann_clara": ("piano", 10), "chopin": ("piano", 5),
    "joplin": ("piano", 5), "schubert": ("piano", 5), "beach": ("piano", 5), "liliuokalani": ("piano", 5),
    "johnson_j_r": ("piano", 5), "weber": ("piano", 5), "handel": ("piano", 5), "corelli": ("piano", 5),
    "cpebach": ("piano", 5), "verdi": ("piano", 5), "leadSheet": ("melody", 5), "ryansMammoth": ("melody", 120),
    "oneills1850": ("melody", 40), "airdsAirs": ("melody", 10), "demos": ("piano", 13),
}


def _m21():
    import music21
    return music21


def build_index(limit=None, log=print):
    m21 = _m21()
    from music21 import corpus
    root = os.path.join(os.path.dirname(m21.__file__), "corpus")
    by = {}
    for p in corpus.getCorePaths():
        rel = os.path.relpath(str(p), root)
        top = rel.split(os.sep)[0]
        if top in GROUPS:
            by.setdefault(top, []).append(str(p))
    rng = random.Random(0)
    out = []
    for top, paths in sorted(by.items()):
        grp, mx = GROUPS[top]
        paths = sorted(paths)
        rng.shuffle(paths)
        n_ok = 0
        for p in paths:
            if n_ok >= (limit or mx):
                break
            try:
                sc = corpus.parse(p)
            except Exception:
                continue
            if not hasattr(sc, "parts"):
                continue
            parts = list(sc.parts)
            nm = len(parts[0].getElementsByClass("Measure")) if parts else 0
            if not parts or nm < 4 or len(parts) > 5:
                continue
            if len(parts) == 5 and grp != "polyphony":
                continue
            out.append({"path": p, "group": grp, "folder": top, "parts": len(parts), "measures": nm})
            n_ok += 1
        log(f"{top}: {n_ok}")
    os.makedirs(DATA, exist_ok=True)
    with open(INDEX, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=0)
    return out


@functools.lru_cache(maxsize=1)
def index():
    with open(INDEX, encoding="utf-8") as f:
        return json.load(f)


@functools.lru_cache(maxsize=8)
def _parse(path):
    from music21 import corpus
    return corpus.parse(path)


def _median_midi(stream_):
    ps = [p.midi for n in stream_.recurse().notes for p in n.pitches]
    ps.sort()
    return ps[len(ps) // 2] if ps else 60


def _merge_parts(upper, lower, stems=True):
    """Two single-voice parts -> one part, two voices per measure."""
    from music21 import stream
    out = stream.PartStaff()
    mu = list(upper.getElementsByClass("Measure"))
    ml = list(lower.getElementsByClass("Measure"))
    for a, b in zip(mu, ml):
        m = stream.Measure(number=a.number)
        for cls in ("KeySignature", "TimeSignature"):
            for e in a.getElementsByClass(cls):
                m.insert(e.offset, copy.deepcopy(e))
        if a.leftBarline is not None:
            m.leftBarline = copy.deepcopy(a.leftBarline)
        if a.rightBarline is not None:
            m.rightBarline = copy.deepcopy(a.rightBarline)
        for k, (src, sd) in enumerate(((a, "up"), (b, "down"))):
            v = stream.Voice(id=str(k + 1))
            for e in src.recurse().notesAndRests:
                if e.duration.quarterLength == 0 and not e.duration.isGrace:
                    continue
                e2 = copy.deepcopy(e)
                if stems and not e2.isRest:
                    e2.stemDirection = sd
                v.insert(e.getOffsetInHierarchy(src), e2)
            m.insert(0, v)
        out.append(m)
    return out


def _set_clef(part, which):
    from music21 import clef
    ms = list(part.getElementsByClass("Measure"))
    if not ms:
        return
    for c in list(ms[0].recurse().getElementsByClass("Clef")):
        c.activeSite.remove(c)
    for m in ms[1:]:
        for c in list(m.recurse().getElementsByClass("Clef")):
            c.activeSite.remove(c)
    ms[0].insert(0, clef.TrebleClef() if which == "treble" else clef.BassClef())


def _strip(sc, rng, keep_lyrics):
    from music21 import note
    for n in sc.recurse().notes:
        if not keep_lyrics:
            n.lyrics = []
    for p in sc.parts:
        p.partName = None
        p.partAbbreviation = None
        try:
            for inst in list(p.recurse().getElementsByClass("Instrument")):
                inst.partName = None
                inst.partAbbreviation = None
                inst.instrumentName = None
                inst.instrumentAbbreviation = None
        except Exception:
            pass


def excerpt(i, rng, n_bars=None):
    """Corpus piece i of the index -> (MEI string, meta)."""
    from music21 import layout, metadata, stream
    ent = index()[i]
    sc = _parse(ent["path"])
    parts = list(sc.parts)
    nm = ent["measures"]
    n_bars = n_bars or rng.randint(6, 20)
    a = rng.randint(0, max(0, nm - n_bars)) if nm > n_bars else 0
    first = parts[0].getElementsByClass("Measure")
    nums = [m.number for m in first]
    lo, hi = nums[min(a, len(nums) - 1)], nums[min(a + n_bars - 1, len(nums) - 1)]
    ex = sc.measures(lo, hi)
    parts = list(ex.parts)
    new = stream.Score()
    new.metadata = metadata.Metadata()
    new.metadata.title = ""
    if len(parts) >= 4 and ent["group"] != "melody":
        up = _merge_parts(parts[0], parts[1])
        dn = _merge_parts(parts[2], parts[3])
        _set_clef(up, "treble" if _median_midi(up) >= 57 else "bass")
        _set_clef(dn, "bass" if _median_midi(dn) < 60 else "treble")
        new.insert(0, up)
        new.insert(0, dn)
        new.insert(0, layout.StaffGroup([up, dn], symbol="brace", barTogether=True))
        kind = "grand_reduction"
    elif len(parts) in (2, 3):
        ps = [copy.deepcopy(p) for p in parts]
        for p in ps:
            new.insert(0, p)
        kind = f"{len(parts)}parts"
    else:
        new.insert(0, copy.deepcopy(parts[0]))
        kind = "single"
    _strip(new, rng, keep_lyrics=rng.random() < 0.25)
    from music21.musicxml.m21ToXml import GeneralObjectExporter
    xml = GeneralObjectExporter(new).parse().decode("utf-8")
    tk = verovio.toolkit()
    tk.setOptions({"header": "none", "footer": "none"})
    if not tk.loadData(xml):
        raise RuntimeError("verovio could not import the excerpt")
    mei = tk.getMEI()
    return mei, {"kind": "corpus", "path": os.path.relpath(ent["path"], os.path.dirname(_m21().__file__)),
                 "group": ent["group"], "layout": kind, "bars": [lo, hi]}


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "index":
        build_index()
    else:
        idx = index()
        r = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
        i = r.randrange(len(idx))
        mei, meta = excerpt(i, r)
        print(meta, len(mei))
