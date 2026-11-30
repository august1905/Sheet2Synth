"""Chord names from the notes, plus a playable guitar melody tab."""
import mido

from . import score as sc

NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
QUALITIES = [  # suffix, intervals, prior
    ("", (0, 4, 7), 1.0), ("m", (0, 3, 7), 1.0), ("7", (0, 4, 7, 10), 1.0),
    ("maj7", (0, 4, 7, 11), 1.0), ("m7", (0, 3, 7, 10), 1.0),
    ("6", (0, 4, 7, 9), 0.95), ("m6", (0, 3, 7, 9), 0.9),
    ("dim7", (0, 3, 6, 9), 0.95), ("m7b5", (0, 3, 6, 10), 0.95),
    ("dim", (0, 3, 6), 0.85), ("aug", (0, 4, 8), 0.8),
    ("sus4", (0, 5, 7), 0.8), ("7sus4", (0, 5, 7, 10), 0.8),
    ("9", (0, 4, 7, 10, 2), 0.9), ("maj9", (0, 4, 7, 11, 2), 0.9),
    ("m9", (0, 3, 7, 10, 2), 0.9), ("13", (0, 4, 10, 9), 0.85),
]
TUNING = [40, 45, 50, 55, 59, 64]  # E2 A2 D3 G3 B3 E4
MAX_FRET = 17


def name_chord(weights, bass_pc, flats=True):
    """weights: 12 pitch-class weights. Returns chord name or None."""
    tot = sum(weights)
    if tot <= 0:
        return None
    best, best_name = -1e9, None
    names = NAMES if flats else NAMES_SHARP
    for root in range(12):
        for suf, ivs, prior in QUALITIES:
            pcs = {(root + i) % 12 for i in ivs}
            inside = sum(weights[p] for p in pcs)
            outside = tot - inside
            missing = sum(1 for p in pcs if weights[p] <= 0.05 * tot)
            s = (inside - 1.2 * outside) / tot - 0.12 * missing - 0.03 * len(ivs)
            if root == bass_pc:
                s += 0.15
            s *= prior
            if s > best:
                best = s
                nm = names[root] + suf
                if bass_pc is not None and bass_pc != root and bass_pc in pcs:
                    nm += "/" + names[bass_pc]
                best_name = nm
    return best_name


def _root(name):
    return name[:2] if len(name) > 1 and name[1] in "b#" else name[:1]


def chords_from_notes(notes, meta, flats=True):
    """One chord per half bar (per bar in 3/x). Returns list of (start, name)."""
    out = []
    for m in meta:
        L = m["len"]
        if m["chords"]:  # chord symbols read from the sheet win
            for off, fig in m["chords"]:
                out.append((m["start"] + off, fig))
            continue
        halves = 2 if L >= 4 and abs(L % 2) < 1e-6 else 1
        for h in range(halves):
            a = m["start"] + h * L / halves
            b = a + L / halves
            w = [0.0] * 12
            bass, bass_t = None, 1e9
            for n in notes:
                s, e = n["start"], n["start"] + n["dur"]
                ov = min(b, e) - max(a, s)
                if ov <= 0:
                    continue
                wt = ov * (1.5 if n["hand"] == "L" else 0.6)
                w[n["pitch"] % 12] += wt
                if n["hand"] == "L" and (bass is None or (s <= bass_t + 0.25 and n["pitch"] < bass)
                                         or s < bass_t - 0.25):
                    if s >= a - 0.01 or bass is None:
                        bass, bass_t = n["pitch"], s
            nm = name_chord(w, bass % 12 if bass is not None else None, flats)
            if not nm:
                continue
            if out and h > 0 and _root(out[-1][1]) == _root(nm):
                continue  # same harmony, melody just moved
            if not out or out[-1][1] != nm:
                out.append((a, nm))
    return out


def melody(notes):
    """Skyline of the right hand."""
    rh = sorted([n for n in notes if n["hand"] == "R"], key=lambda n: (n["start"], -n["pitch"]))
    mel = []
    for n in rh:
        if mel and abs(mel[-1]["start"] - n["start"]) < 1e-3:
            continue
        if mel and mel[-1]["start"] + mel[-1]["dur"] > n["start"] + 1e-3 and \
                mel[-1]["pitch"] > n["pitch"] + 2:
            continue  # inner voice under a held melody note
        mel.append(dict(n))
    for a, b in zip(mel, mel[1:]):
        a["dur"] = min(a["dur"], b["start"] - a["start"])
    return mel


def fit_range(mel):
    best, best_sh = None, 0
    for sh in range(-36, 25, 12):
        ps = [n["pitch"] + sh for n in mel]
        out = sum(1 for p in ps if p < TUNING[0] or p > TUNING[-1] + MAX_FRET)
        med = sorted(ps)[len(ps) // 2] if ps else 64
        cost = out * 10 + abs(med - 62)
        if best is None or cost < best:
            best, best_sh = cost, sh
    for n in mel:
        p = n["pitch"] + best_sh
        while p < TUNING[0]:
            p += 12
        while p > TUNING[-1] + MAX_FRET:
            p -= 12
        n["gpitch"] = p
    return best_sh


def assign_frets(mel):
    """Viterbi over (string, fret) minimizing hand movement."""
    cands = []
    for n in mel:
        c = [(s, n["gpitch"] - o) for s, o in enumerate(TUNING) if 0 <= n["gpitch"] - o <= MAX_FRET]
        cands.append(c or [(5, max(0, n["gpitch"] - TUNING[5]))])
    if not cands:
        return
    INF = 1e18
    cost = [[0.04 * f + (0.3 if s == 0 else 0) for s, f in cands[0]]]
    back = [[-1] * len(cands[0])]
    for i in range(1, len(cands)):
        row, bk = [], []
        for s, f in cands[i]:
            best, bi = INF, 0
            for j, (s0, f0) in enumerate(cands[i - 1]):
                if f == 0 or f0 == 0:
                    mv = 0.6
                else:
                    mv = abs(f - f0) + max(0, abs(f - f0) - 4) * 2
                c = cost[i - 1][j] + mv + 0.15 * abs(s - s0)
                if c < best:
                    best, bi = c, j
            row.append(best + 0.04 * f)
            bk.append(bi)
        cost.append(row)
        back.append(bk)
    j = min(range(len(cost[-1])), key=lambda k: cost[-1][k])
    for i in range(len(cands) - 1, -1, -1):
        mel[i]["string"], mel[i]["fret"] = cands[i][j]
        j = back[i][j]


def ascii_tab(mel, meta, chord_list, per_line=4, cpq=6):
    """Text tab: 6 lines + chord line, `per_line` bars per system."""
    lines_out = []
    labels = ["e", "B", "G", "D", "A", "E"]
    by_m = {}
    for n in mel:
        by_m.setdefault(n["measure"], []).append(n)
    bars = []
    for mi, m in enumerate(meta):
        width = max(8, int(round(m["len"] * cpq)) + 2)
        grid = [["-"] * width for _ in range(6)]
        crow = [" "] * width
        nxt = 1
        for n in sorted(by_m.get(mi, []), key=lambda n: n["start"]):
            x = max(nxt, 1 + int(round((n["start"] - m["start"]) * cpq)))
            txt = str(n["fret"])
            nxt = x + len(txt) + 1
            row = 5 - n["string"]
            while x + len(txt) > width:
                for g in grid:
                    g.append("-")
                crow.append(" ")
                width += 1
            for k, ch in enumerate(txt):
                grid[row][x + k] = ch
        for t, nm in chord_list:
            if m["start"] - 1e-6 <= t < m["start"] + m["len"] - 1e-6:
                x = 1 + int(round((t - m["start"]) * cpq))
                while x + len(nm) > len(crow):
                    for g in grid:
                        g.append("-")
                    crow.append(" ")
                for k, ch in enumerate(nm):
                    crow[x + k] = ch
        bars.append((crow, grid))
    for i in range(0, len(bars), per_line):
        grp = bars[i:i + per_line]
        lines_out.append("   " + " ".join("".join(c) for c, _ in grp))
        for r in range(6):
            lines_out.append(labels[r] + "|-" + "|".join("".join(g[r]) for _, g in grp) + "|")
        lines_out.append("")
    return "\n".join(lines_out)


def write_guitar(notes, meta, out_prefix, bpm, time_sig, flats=True):
    chord_list = chords_from_notes(notes, meta, flats)
    mel = melody(notes)
    if mel:
        fit_range(mel)
        assign_frets(mel)
    tab = ascii_tab(mel, meta, chord_list) if mel else ""
    with open(out_prefix + "_tab.txt", "w", encoding="utf-8") as f:
        f.write(f"Tuning: standard (E A D G B E)   Tempo: {bpm} bpm\n")
        f.write("Melody tab with chord names. Numbers = frets.\n\n")
        f.write(tab)
    with open(out_prefix + "_chords.txt", "w", encoding="utf-8") as f:
        line, row = [], []
        for mi, m in enumerate(meta):
            names = [nm for t, nm in chord_list if m["start"] - 1e-6 <= t < m["start"] + m["len"] - 1e-6]
            row.append(" ".join(names) if names else "%")
            if len(row) == 4:
                line.append("| " + " | ".join(f"{c:<12}" for c in row) + " |")
                row = []
        if row:
            line.append("| " + " | ".join(f"{c:<12}" for c in row) + " |")
        f.write("\n".join(line) + "\n")
    gnotes = [{"start": n["start"], "dur": n["dur"], "pitch": n["gpitch"], "hand": "R"}
              for n in mel]
    sc.write_midi(gnotes, out_prefix + "_melody.mid", bpm, time_sig,
                  tracks=(("R", "Guitar Melody"),), program=25)
    _write_guitar_xml(mel, meta, chord_list, out_prefix + ".musicxml", time_sig)
    return chord_list


_bar_sig = sc.bar_sig


def _write_guitar_xml(mel, meta, chord_list, path, time_sig):
    from music21 import articulations, clef, harmony, meter, note, stream, tablature
    # an explicit signature wherever the bar length changes: without one music21
    # guesses per bar (minutes for odd OMR bar lengths: Hugo nocturne 46-190 s)
    # and odd OMR bars would be "overfull"
    p = stream.Part()
    p.partName = "Guitar"
    prev_sig = None
    for mi, m in enumerate(meta):
        mm = stream.Measure(number=mi + 1)
        if mi == 0:
            mm.insert(0, clef.Treble8vbClef())
        sig = _bar_sig(m["len"], time_sig)
        if sig != prev_sig:
            mm.insert(0, meter.TimeSignature(f"{sig[0]}/{sig[1]}"))
            prev_sig = sig
        for t, nm in chord_list:
            if m["start"] - 1e-6 <= t < m["start"] + m["len"] - 1e-6:
                try:
                    cs = harmony.ChordSymbol(nm.replace("m7b5", "m7b5"))
                    cs.writeAsChord = False
                    mm.insert(t - m["start"], cs)
                except Exception:
                    pass
        last_end = 0.0
        bar = [x for x in mel if x["measure"] == mi]
        offs = [round((x["start"] - m["start"]) * 24) / 24 for x in bar] + [m["len"]]
        for j, n in enumerate(bar):
            off = offs[j]
            dur = max(0.125, min(n["dur"], m["len"] - off))
            # an eighth grid, but never into the next note or the next bar
            q = min(round(dur * 8) / 8 or 0.125, offs[j + 1] - off, m["len"] - off)
            if q <= 1e-6:
                continue
            nn = note.Note(n["gpitch"], quarterLength=q)
            nn.articulations.append(articulations.StringIndication(6 - n["string"]))
            nn.articulations.append(articulations.FretIndication(n["fret"]))
            mm.insert(off, nn)
            last_end = max(last_end, off + q)
        p.append(mm)
    try:
        p.makeRests(fillGaps=True, inPlace=True, timeRangeFromBarDuration=True)
    except Exception:
        pass
    s = stream.Score()
    s.insert(0, p)
    s.write("musicxml", fp=path)
