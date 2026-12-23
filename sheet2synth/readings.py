"""The recording as a second witness for the sheet reader's uncertain bars.

The homemade reader solves each bar's rhythm by cost (reader.rhythm); where
the picture allows other readings (a flag or a dot the net missed, an eighth
or a quarter, two voices in one or the other order) it writes the next ones
that SOUND different, each a whole system: <stem>.alt<k>.musicxml, with their
notes in <stem>.reader.json ("readings" of each bar).

After a first alignment with the reader's choices, `choose` looks at the bars
the reader was unsure of, the bars the sheet check says don't add up and the
bars the recording found played elsewhere than written, and asks the
recording which reading it plays: every struck note of a reading gets the time
the bar's place in the recording gives it (the tempo curve between the bar's
downbeat and the next), and is matched, pitch by pitch and in order, to the
recorded onsets there (the ones no other bar's notes were matched to). A note
costs how far it is from its recorded onset (in windows of about half a
beat), 1 if none is near; a recorded onset in the bar that no note accounts
for costs 1. A reading replaces the reader's only when it costs clearly
less, on notes it places differently, with those notes found where it puts
them and the reader's not where the reader put them, and drops none of the
reader's notes (the recording can confirm a note, not its absence): the
recording must say so; where it is unsure, the reader's choice stays. `apply` then splices the
chosen bars into the system's MusicXML (omrfix.splice, as the sheet check
does with Audiveris's re-reads) as <stem>.heard.musicxml with its
<stem>.heard.reader.json, for the pipeline to read, check and stitch again.

No note is invented: a reading has the notes the picture shows (only their
times and lengths differ, or a chord the solver could drop), and pitches
stay as read.
"""
import json
import os
from fractions import Fraction

import numpy as np

from . import align, omrfix

UNSURE = 0.5          # a bar the reader was unsure of: its confidence below this
WIN_Q = 0.6           # matching window, quarters of the bar's tempo ...
WIN_MIN, WIN_MAX = 0.12, 0.35   # ... in seconds, within these
# measured on the bench songs (docs/homemade-reader-listener.md): no sure bar
# flips; every bar it re-read was checked against the print
GAIN_MIN = 0.6        # a reading replaces the reader's when it costs this much less ...
GAIN_PER_NOTE = 0.4   # ... and this much per note it places differently ...
PRIOR = 0.1           # ... plus this much per unit of picture cost it adds (rhythm.C_*)
HEARD_MIN = 0.6       # ... and this share of those notes are heard where it puts them (and at
                      # most 1 - this share of the reader's where the reader puts them)
NEAR = 0.5            # "heard where it puts them": a cost below this (within half a window)
TOL = 0.3             # two readings strike a note at the same place: within this share of a window


def _q(s):
    return float(Fraction(str(s)))


def struck(notes):
    """(onset in quarters, midi) of the notes a reading strikes: grace notes
    are timed by their chord and a note continuing a tie is not struck again."""
    return [(_q(n["onset"]), int(n["midi"])) for n in notes
            if not n.get("grace") and n.get("tie") != "stop"]


def positions(notes, length, nominal, pickup=False):
    """Where the stitch puts a reading's struck notes, as fractions of the
    bar: a reading longer than the bar's meter fills the bar it is played in
    (its rhythm squeezed, as the alignment repairs it), a shorter one keeps
    its rhythm and leaves the end empty (a pickup: the start)."""
    L = max(float(length), 1e-6)
    Lm = max(L, nominal)
    sh = nominal - L if pickup and L <= 0.75 * nominal else 0.0
    return [((o + sh) / Lm, p) for o, p in struck(notes)]


def time_of(res):
    """Stitched beat -> seconds of the recording, from an alignment result
    (its tempo curve, through the bars it repaired)."""
    bm, W, off = res.get("beat_map"), res["warp"], float(res["offset"])
    return lambda b: float(W(bm(b) if bm else b)) + off


def note_costs(times, pitches, audio, win):
    """Per note (expected time, pitch): |time - its recorded onset| / win,
    the onsets matched pitch by pitch in order (align._match_sorted); 1 for
    a note with none within win. audio: {pitch: sorted onsets}. Also returns
    the recorded onsets used, as {pitch: set of their indices}."""
    c = np.ones(len(times))
    used = {}
    by_p = {}
    for i, p in enumerate(pitches):
        by_p.setdefault(p, []).append(i)
    for p, idx in by_p.items():
        a = audio.get(p)
        if a is None or not len(a):
            continue
        idx = sorted(idx, key=lambda i: times[i])
        e = np.array([times[i] for i in idx], float)
        for k, l in align._match_sorted(e, a, win):
            c[idx[k]] = min(1.0, abs(float(a[l]) - float(e[k])) / win)
            used.setdefault(p, set()).add(l)
    return c, used


def placed_elsewhere(ta, pa, tb, pb, tol):
    """Indices of the notes (times ta, pitches pa) that no note of the other
    reading (tb, pb) strikes at the same pitch within tol seconds (matched in
    order), and how many of the other's notes are left over."""
    other = {}
    for t, p in zip(tb, pb):
        other.setdefault(p, []).append(t)
    other = {p: np.array(sorted(v)) for p, v in other.items()}
    c, used = note_costs(ta, pa, other, tol)
    left = sum(len(v) - len(used.get(p, ())) for p, v in other.items())
    return [i for i in range(len(ta)) if c[i] >= 1.0], left


def score_bar(readings, t0, t1, nominal, audio, win, pickup=False):
    """Each reading of one bar played between t0 and t1 (seconds): [(cost,
    notes placed differently from reading 0, share of those heard where this
    reading puts them, notes of reading 0 it does not strike (by pitch),
    share of reading 0's notes placed differently that are heard where
    reading 0 puts them)]. readings: [(notes,
    length)], the reader's own first. The cost is the notes' costs
    (note_costs) plus 1 per recorded onset in the bar that none of the
    reading's notes accounts for: a reading pays as much for a chord it drops
    that is played as for one it adds that is not."""
    span = t1 - t0
    tol = TOL * win
    out, ref = [], None
    for n, L in readings:
        ps = positions(n, L, nominal, pickup)
        times = [t0 + f * span for f, _ in ps]
        pitches = [p for _, p in ps]
        c, used = note_costs(times, pitches, audio, win)
        left = {p: int(np.sum((a >= t0) & (a < t1))) - sum(1 for l in used.get(p, ()) if t0 <= a[l] < t1)
                for p, a in audio.items()}
        if ref is None:
            ref = (times, pitches, c)
            idx, d, dropped, kept = [], 0, 0, 0.0
        else:
            idx, _ = placed_elsewhere(times, pitches, ref[0], ref[1], tol)
            idx0, _ = placed_elsewhere(ref[0], ref[1], times, pitches, tol)
            d = max(len(idx), len(idx0))
            dropped = sum(max(0, ref[1].count(p) - pitches.count(p)) for p in set(ref[1]))
            kept = float(np.mean(ref[2][idx0] < NEAR)) if idx0 else 0.0
        heard = float(np.mean(c[idx] < NEAR)) if idx else 0.0
        out.append((float(c.sum()) + sum(left.values()), d, heard, dropped, kept))
    return out


def decide(scored, costs):
    """The reading the recording supports, or None (keep the reader's). scored:
    score_bar's result (summed over the bar's occurrences); costs: each
    reading's picture cost (the reader's solver). The cheapest reading for
    the recording wins if it costs clearly less, on notes it places
    differently, heard where it puts them and not where the reader's choice
    puts them (Ballade bar 187: the plain arpeggio, played with rubato, is
    heard near enough both ways), and drops none of the reader's notes: the
    recording can say a note is there, not that it isn't (Delusion bars 26
    and 52: readings dropping a printed chord the transcription didn't hear
    fit it better; Anomalie bar 5: every 4-beat reading of the overfull bar
    drops a chord the pianist plays)."""
    if len(scored) < 2:
        return None
    k = min(range(1, len(scored)), key=lambda j: scored[j][0])
    gain = scored[0][0] - scored[k][0]
    d, heard, dropped, kept = scored[k][1:5]
    need = max(GAIN_MIN, GAIN_PER_NOTE * d) + PRIOR * max(0.0, costs[k] - costs[0])
    return k if (d >= 1 and gain >= need and heard >= HEARD_MIN and kept <= 1 - HEARD_MIN
                 and not dropped) else None


def _bar_trouble(res, starts):
    """Per stitched bar: notes the alignment found played elsewhere in the bar
    ("moved", or "displaced" by the tempo curve), and whether it was repaired
    (read with the wrong length)."""
    out = {}
    for x in res.get("notes") or []:
        b = x.get("_b0", x.get("beat"))
        if b is None:
            continue
        i = int(np.clip(np.searchsorted(starts, b + 1e-6) - 1, 0, len(starts) - 1))
        t = out.setdefault(i, {"moved": 0, "repaired": False})
        if x.get("src") == "moved" or x.get("displaced"):
            t["moved"] += 1
        if x.get("repaired"):
            t["repaired"] = True
    return out


def _book(read, c):
    """The reader's .reader.json of a chunk (and its MusicXML), or (None, None)."""
    paths = read.get(c["path"]) or []
    if len(paths) != 1:
        return None, None
    rep = os.path.splitext(paths[0])[0] + ".reader.json"
    try:
        with open(rep, encoding="utf-8") as f:
            return json.load(f), paths[0]
    except (OSError, ValueError):
        return None, None


def choose(good, read, meta, res, tr, log=print, out_json=None):
    """Which bars to read another way: {chunk index: {bar index: (k, file)}}
    (k: the reading's number, file: its MusicXML beside the chunk's), and the
    evaluation of every candidate bar (written to out_json if given).
    good: the stitched chunks (c["data"], c["bad_bars"] from the sheet check);
    read: {chunk path: [reader MusicXML]}; meta: the stitched bars ("chunk",
    "index", "start", "len", "nominal"); res: the alignment of the reader's
    choices (align.align); tr: the transcription."""
    if not meta or not res:
        return {}, []
    tm = time_of(res)
    starts = np.array([m["start"] for m in meta], float)
    bar_of = lambda b: int(np.clip(np.searchsorted(starts, b + 1e-6) - 1, 0, len(meta) - 1))  # noqa: E731
    taken = {}                     # stitched bar -> recorded notes its notes were matched to
    for b, p, t in res.get("heard_as") or []:
        taken.setdefault(bar_of(b), set()).add((p, round(t, 4)))
    all_taken = set().union(*taken.values()) if taken else set()
    trouble = _bar_trouble(res, starts)
    an = sorted((float(a), int(p)) for a, _, p, _ in tr["notes"])
    a_on = np.array([a for a, _ in an], float)
    a_p = np.array([p for _, p in an], int)
    books, evals, acc = {}, [], {}
    for mi, m in enumerate(meta):
        ci, i = m.get("chunk"), m.get("index")
        if ci is None or i is None or m.get("merged"):
            continue
        c = good[ci]
        if ci not in books:
            rj, src = _book(read, c)
            # a sheet check that joined bars renumbered them: its bars are not the reader's
            books[ci] = (rj, src) if rj and c.get("same_bars", True) else (None, None)
        rj, src = books[ci]
        if rj is None or not 0 <= i < len(rj["measures"]):
            continue
        rm = rj["measures"][i]
        alts = rm.get("readings") or []
        if not alts:
            continue
        why = []
        if rm.get("conf", 1.0) < UNSURE:
            why.append("unsure")
        if i in (c.get("bad_bars") or ()):
            why.append("doesn't add up")
        tb = trouble.get(mi, {})
        if tb.get("moved") or tb.get("repaired"):
            why.append("played elsewhere")
        s0, Ls = float(m["start"]), float(m["len"])
        N = float(m.get("nominal") or Ls)
        t0, t1 = tm(s0), tm(s0 + Ls)
        if not t1 > t0 + 0.05:
            continue
        win = float(np.clip(WIN_Q * (t1 - t0) / N, WIN_MIN, WIN_MAX))
        rd = [(rm["notes"], _q(rm.get("length") or N))] + [(x["notes"], _q(x["length"])) for x in alts]
        ps = {p for n, _ in rd for _, p in struck(n)}
        sel = (a_on >= t0 - win) & (a_on <= t1 + win) & np.isin(a_p, list(ps))
        mine = taken.get(mi, set())
        audio = {}
        for a, p in zip(a_on[sel], a_p[sel]):
            key = (int(p), round(float(a), 4))
            if key in all_taken and key not in mine:
                continue            # another bar's note
            audio.setdefault(int(p), []).append(float(a))
        audio = {p: np.array(sorted(v)) for p, v in audio.items()}
        sc = score_bar(rd, t0, t1, N, audio, win, pickup=(mi == 0))
        a = acc.setdefault((ci, i), {"scored": [[0.0, 0, 0.0, 0, 0.0] for _ in sc], "n": 0, "bars": [],
                                     "why": set(), "rm": rm, "src": src, "heard": []})
        if why:     # what the recording was asked (to replay a decision)
            a["heard"].append({"t0": round(t0, 4), "t1": round(t1, 4), "win": round(win, 4), "nominal": N,
                               "audio": {str(p): [round(float(x), 4) for x in v] for p, v in audio.items()}})
        for j, x in enumerate(sc):
            for q in range(5):
                a["scored"][j][q] += x[q]
        a["n"] += 1
        a["bars"].append(mi + 1)
        a["why"] |= set(why)
    chosen = {}
    for (ci, i), a in acc.items():
        rm, n = a["rm"], a["n"]
        sc = [(cost, d, heard / n, dropped, kept / n) for cost, d, heard, dropped, kept in a["scored"]]
        costs = [float(rm.get("cost") or 0.0)] + [float(x.get("cost") or 0.0) for x in rm["readings"]]
        # every bar is scored (the sure ones show what a right reading costs); only the doubtful are re-read
        k = decide(sc, costs) if a["why"] else None
        rs = [rm] + rm["readings"]
        ev = {"chunk": os.path.basename(a["src"]), "bar": i + 1, "bars": a["bars"], "why": sorted(a["why"]),
              "conf": rm.get("conf"), "status": rm.get("status"),
              "readings": [{"k": j, "length": rs[j].get("length"), "notes": len(struck(rs[j]["notes"])) * n,
                            "picture_cost": costs[j], "heard_cost": round(sc[j][0], 3), "moved": sc[j][1],
                            "heard": round(sc[j][2], 3), "dropped": sc[j][3], "kept": round(sc[j][4], 3)}
                           for j in range(len(sc))],
              "chosen": k or 0}
        if a["heard"]:
            ev["heard"] = a["heard"]
        evals.append(ev)
        if k:
            chosen.setdefault(ci, {})[i] = (rm["readings"][k - 1]["k"], rm["readings"][k - 1]["file"])
    if out_json:
        try:
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(evals, f, indent=1)
        except OSError:
            pass
    return chosen, evals


def apply(good, read, chosen):
    """Splice the chosen readings into their systems: <stem>.heard.musicxml
    and <stem>.heard.reader.json beside the reader's (the bars read another
    way carry "heard": what the reader had chosen). read[chunk path] then
    points at the new MusicXML. Returns the number of bars read again."""
    n = 0
    for ci, bars in chosen.items():
        c = good[ci]
        src = (read.get(c["path"]) or [None])[0]
        rj, _ = _book(read, c)
        base = omrfix.load(src) if src else None
        if base is None or rj is None:
            continue
        d = os.path.dirname(src)
        alts = {}
        done = 0
        for i, (k, name) in sorted(bars.items()):
            if name not in alts:
                alts[name] = omrfix.load(os.path.join(d, name))
            alt = alts[name]
            if alt is None:
                continue
            omrfix.splice(base, i, alt, i)
            rm = rj["measures"][i]
            x = next(r for r in rm["readings"] if r["k"] == k)
            rj["measures"][i] = dict(rm, notes=x["notes"], length=x["length"], cost=x["cost"],
                                     status=x["status"], alternatives=[], readings=[],
                                     heard={"k": k, "was": {kk: rm.get(kk) for kk in
                                                            ("length", "cost", "conf", "status", "notes")}})
            done += 1
        if not done:
            continue
        stem = os.path.splitext(src)[0]
        omrfix.save(base, stem + ".heard.musicxml")
        with open(stem + ".heard.reader.json", "w", encoding="utf-8") as f:
            json.dump(rj, f, indent=1)
        read[c["path"]] = [stem + ".heard.musicxml"]
        n += done
    return n
