"""Score-informed alignment: the sheet decides WHICH notes, the audio decides
WHEN, HOW LONG and HOW LOUD.

score notes (beats, from OMR)  +  transcription (seconds, from the audio)
  1. frame DTW of onset-weighted chroma/pitch features (score rendered at a
     nominal tempo), local tempo limited to 0.5-2x, penalised gaps for
     score-only / audio-only stretches, free start/end in the audio (intros,
     outros); the video's own timing (chunk display times) bands the search
  3. note matching per pitch (order preserving) around a monotone beat->time
     warp, twice (DTW warp, then warp from the matched notes)
  4. the sheet decides every note: unmatched sheet notes are timed from their
     chord, the model's onset activation or the warp; audio-only notes are
     ignored (reported only); only OMR-missed 8va/8vb runs move by octaves
  5. the MIDI starts one beat (or the pickup) before the first note; song.json
     "audio_offset" = audio seconds at MIDI time 0
  6. a tempo map with one set_tempo per beat so bars line up, notes at their
     exact audio times (ticks_per_beat 960)
"""
import numpy as np
import mido

TPB = 960
DMAX = 1.5      # longest MIDI beat (s): keeps tick rounding < 0.8 ms
# a sheet note whose pitch the homemade reader is this sure of ("pconf") keeps
# it: a heard note a semitone or an octave away is another instrument, an
# overtone or the room, not a misread (notes without "pconf" may be changed).
# On the degraded bench (13k notes) 99.1% of the notes at >= 0.95 have the
# right pitch; the 18% below hold 64% of the pitch errors.
PITCH_SURE = 0.95
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def note_name(p):
    return f"{NAMES[p % 12]}{p // 12 - 1}"


# ---------------------------------------------------------------- warps
def _pav(y, w, blocks=False):
    """Weighted isotonic (non-decreasing) regression; with blocks=True also
    returns the pooled block sizes."""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(float(yi)), wts.append(float(wi)), cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)), wts.append(w1 + w2), cnt.append(c1 + c2)
    return (np.array(vals), np.array(cnt)) if blocks else np.repeat(vals, cnt)


class Warp:
    """Monotone beat -> seconds map through (beat, time, weight) points."""

    def __init__(self, beats, times, weights=None):
        b, t = np.asarray(beats, float), np.asarray(times, float)
        w = np.ones(len(b)) if weights is None else np.asarray(weights, float)
        o = np.argsort(b, kind="stable")
        b, t, w = b[o], t[o], w[o]
        ub, inv = np.unique(np.round(b, 4), return_inverse=True)  # one point per beat: median
        tt = np.array([np.median(t[inv == k]) for k in range(len(ub))])
        ww = np.array([w[inv == k].sum() for k in range(len(ub))])
        fit = _pav(tt, ww)
        for _ in range(2):  # drop outliers, refit
            res = np.abs(tt - fit)
            keep = res <= 3 * np.median(res) + 0.12
            if keep.all() or keep.sum() < 2:
                break
            ub, tt, ww = ub[keep], tt[keep], ww[keep]
            fit = _pav(tt, ww)
        # one knot per pooled block (at its mean beat): strictly increasing,
        # no flat stretches where notes would collapse onto one time
        vals, cnt = _pav(tt, ww, blocks=True)
        idx = np.repeat(np.arange(len(cnt)), cnt)
        self.b = np.array([np.average(ub[idx == k], weights=ww[idx == k]) for k in range(len(cnt))])
        self.t = vals
        self.s0, self.s1 = self._slope(slice(0, 16)), self._slope(slice(-16, None))

    def _slope(self, sl):
        db, dt = np.diff(self.b[sl]), np.diff(self.t[sl])
        ok = db > 0.2
        s = np.median(dt[ok] / db[ok]) if ok.any() else 0.5
        return float(np.clip(s, 0.12, 2.0))

    def __call__(self, x):
        x = np.asarray(x, float)
        if len(self.b) == 1:
            return self.t[0] + (x - self.b[0]) * 0.5
        y = np.interp(x, self.b, self.t)
        y = np.where(x < self.b[0], self.t[0] + (x - self.b[0]) * self.s0, y)
        return np.where(x > self.b[-1], self.t[-1] + (x - self.b[-1]) * self.s1, y)

    def inverse(self, t):
        t = np.asarray(t, float)
        y = np.interp(t, self.t, self.b)
        y = np.where(t < self.t[0], self.b[0] + (t - self.t[0]) / self.s0, y)
        return np.where(t > self.t[-1], self.b[-1] + (t - self.t[-1]) / self.s1, y)


# ---------------------------------------------------------------- DTW
def _roll(starts, durs, pitches, hop, n):
    """Onset-weighted chroma (+ lighter pitch) feature per frame, unit norm.
    A small constant dimension makes silence comparable to silence."""
    F = np.zeros((n, 101), np.float32)
    F[:, 100] = 0.15
    f0 = np.round(np.asarray(starts) / hop).astype(int)
    nd = np.clip(np.round(np.asarray(durs) / hop).astype(int), 1, int(1.0 / hop))
    for f, d, p in zip(f0, nd, pitches):
        if not 0 <= f < n:
            continue
        pc, pi = 88 + p % 12, int(np.clip(p - 21, 0, 87))
        for k, wt in enumerate((1.0, 0.6, 0.3)):
            if f + k < n:
                F[f + k, pc] += wt
                F[f + k, pi] += 0.5 * wt
        F[f:f + d, pc] += 0.15
    return F / np.linalg.norm(F, axis=1, keepdims=True)


def dtw(Fs, Fa, lo=None, hi=None, pen=0.5):
    """Subsequence DTW (free start/end along the audio axis), cosine cost.
    Steps (1,1), (2,1), (1,2) keep the local tempo within 0.5-2x of nominal;
    vertical/horizontal steps cost `pen` extra (score-only / audio-only
    stretches). Row i may only use audio frames lo[i]:hi[i].
    Returns path [(i, j)] and mean cell cost."""
    n, m = len(Fs), len(Fa)
    lo = np.zeros(n, int) if lo is None else lo
    hi = np.full(n, m) if hi is None else hi
    INF = 1e12
    D1, D2 = np.full(m + 2, INF), np.full(m + 2, INF)  # rows i-1, i-2 (index j + 2)
    ptrs = []
    for i in range(n):
        a, b = int(lo[i]), int(hi[i])
        c = 1.0 - Fa[a:b] @ Fs[i]
        J = np.arange(a, b) + 2
        if i == 0:
            E, P = c.astype(float), np.zeros(b - a, np.int8)
        else:
            cand = np.stack([D1[J - 1], D2[J - 1], D1[J - 2], D1[J] + pen])
            P = np.argmin(cand, 0).astype(np.int8)
            E = c + cand[P, np.arange(b - a)]
        W = np.cumsum(c + pen)
        D = W + np.minimum.accumulate(E - W)
        P[D < E - 1e-9] = 4
        D2, D1 = D1, np.full(m + 2, INF)
        D1[a + 2:b + 2] = D
        ptrs.append(P)
    i, j = n - 1, int(np.argmin(D1[2:]))
    path = []
    while True:
        path.append((i, j))
        p = ptrs[i][j - lo[i]]
        if p == 4:
            j -= 1
            continue
        if i == 0:
            break
        i, j = (i - 1, j - 1) if p == 0 else (i - 2, j - 1) if p == 1 else             (i - 1, j - 2) if p == 2 else (i - 1, j)
    path.reverse()
    cost = float(np.mean([1.0 - Fa[j] @ Fs[i] for i, j in path]))
    return path, cost


def _band(anchors, beats, hop, m, lag):
    """Audio frame window per score frame from the video's own timing (chunk
    display times + lag); None without usable anchors."""
    if not anchors or len(anchors) < 2:
        return None
    ab, at = np.array(anchors, float).T
    o = np.argsort(ab, kind="stable")
    ab, at = ab[o], _pav(at[o], np.ones(len(o)))
    if at[-1] - at[0] < 5:
        return None
    gaps = np.diff(np.unique(at))
    W = max(12.0, 1.5 * float(np.median(gaps)) if len(gaps) else 12.0)
    e = np.interp(beats, ab, at) + lag
    lo = np.maximum.accumulate(np.clip(((e - W) / hop).astype(int), 0, m - 1))
    hi = np.maximum.accumulate(np.clip(((e + W) / hop).astype(int), 1, m))
    hi = np.maximum(hi, lo + 3)
    return lo, np.minimum(hi, m)


def coarse_warp(sb, sd, sp, tn, anchors=None, log=print, check=None):
    """Frame DTW of the score (rendered at a nominal tempo) against the
    transcription. Returns (Warp at the score's onset beats, stats)."""
    on = np.array([x[0] for x in tn])
    span_a = max(1.0, on.max() - on.min())
    b0 = sb.min()
    span_b = max(1.0, (sb + sd).max() - b0)
    hop = max(0.05, span_a / 4000)
    m = int(on.max() / hop) + 40
    Fa = _roll(on, [x[1] - x[0] for x in tn], [x[2] for x in tn], hop, m)
    spb = span_a / span_b
    for it in range(2):  # nominal tempo, then the tempo the first path shows
        n = int(span_b * spb / hop) + 2
        Fs = _roll((sb - b0) * spb, np.minimum(sd * spb, 1.0), sp, hop, n)
        path, cost = dtw(Fs, Fa)
        if check:
            check()
        ii, jj = np.array(path).T
        k = (ii > 0.05 * n) & (ii < 0.95 * n)
        slope = np.polyfit(ii[k], jj[k], 1)[0] if k.sum() > 10 else 1.0
        if it or abs(slope - 1) <= 0.15:
            break
        spb *= slope
    banded = False
    if anchors and len(anchors) >= 2:
        ab, at = np.array(sorted(anchors), float).T
        lag = float(np.median([j * hop - np.interp(b0 + i * hop / spb, ab, at)
                               for i, j in path[::5]]))
        band = _band(anchors, b0 + np.arange(n) * hop / spb, hop, m, lag)
        if band:
            p2, c2 = dtw(Fs, Fa, *band)
            if c2 <= cost + 0.02:
                path, cost, banded = p2, c2, True
            log(f"align: video lag {lag:+.1f} s, band {'used' if banded else 'ignored'}")
    log(f"align: frame DTW {len(Fs)}x{m} @ {hop * 1000:.0f} ms, {60 / spb:.0f} bpm nominal, "
        f"mean cost {cost:.2f}{', video band' if banded else ''}")
    T = lambda b: (np.asarray(b, float) - b0) * spb   # score beat -> rendered seconds
    # a piece whose tempo changes more than 2x (Ballade: Largo, then Presto) can't
    # follow one nominal tempo: render the score at the video's own pace too (the
    # systems' display times) and keep whichever path fits the audio better
    pace, paced = _video_pace(anchors), False
    if pace is not None:
        ts = pace(sb)
        n2 = int((float(pace((sb + sd).max())) - ts.min()) / hop) + 2
        Fs2 = _roll(ts - ts.min(), np.minimum(pace(sb + sd) - ts, 1.0), sp, hop, n2)
        p2, c2 = dtw(Fs2, Fa)
        log(f"align: video-paced DTW mean cost {c2:.2f}" + (" (used)" if c2 < cost - 0.005 else ""))
        if c2 < cost - 0.005:
            t_min = ts.min()
            path, cost, T, paced = p2, c2, (lambda b: pace(b) - t_min), True
    # warp points at score frames holding onsets
    ii, jj = np.array(path).T
    pts = []
    order = np.argsort(ii, kind="stable")
    ii, jj = ii[order], jj[order]
    for ub in np.unique(sb):
        f = int(round(float(T(ub)) / hop))
        a, b = np.searchsorted(ii, f), np.searchsorted(ii, f, side="right")
        if b > a:
            pts.append((ub, float(np.mean(jj[a:b])) * hop))
    return Warp(*zip(*pts)), {"dtw_cost": round(cost, 3), "video_band": banded,
                              "video_pace": paced}


def _video_pace(anchors):
    """Score beat -> seconds at the pace the video shows the systems (one knot
    per distinct display time: the systems of one page share it); None
    without at least 3 distinct times over 5 s."""
    if not anchors or len(anchors) < 3:
        return None
    ab, at = np.array(sorted(anchors), float).T
    at = _pav(at, np.ones(len(at)))
    kb, kt = [], []
    for b, t in zip(ab, at):
        if not kt or t > kt[-1] + 0.5:
            kb.append(b)
            kt.append(t)
    if len(kb) < 3 or kt[-1] - kt[0] < 5:
        return None
    kb, kt = np.array(kb), np.array(kt)
    slope = float(np.median(np.diff(kt) / np.maximum(np.diff(kb), 1e-6)))

    def pace(b):
        b = np.asarray(b, float)
        y = np.interp(b, kb, kt)
        y = np.where(b < kb[0], kt[0] + (b - kb[0]) * slope, y)
        return np.where(b > kb[-1], kt[-1] + (b - kb[-1]) * slope, y)
    return pace


# ---------------------------------------------------------------- matching
def _match_sorted(e, a, win, gap=0.6):
    """Order-preserving matching of expected times e to audio onsets a (both
    sorted); pairs farther than win never match. Returns [(k, l)]."""
    ns, na = len(e), len(a)
    if not ns or not na:
        return []
    ptr = np.zeros((ns + 1, na + 1), np.int8)
    W = gap * np.arange(na + 1)
    prev = W.copy()
    ptr[0, 1:] = 2
    for k in range(1, ns + 1):
        d = np.abs(a - e[k - 1])
        diag = prev[:-1] + np.where(d <= win, d / win, 1e9)
        up = prev[1:] + gap
        E = np.empty(na + 1)
        E[0] = prev[0] + gap
        E[1:] = np.minimum(diag, up)
        P = np.ones(na + 1, np.int8)
        P[1:] = np.where(diag <= up, 0, 1)
        D = W + np.minimum.accumulate(E - W)
        P[D < E - 1e-9] = 2
        ptr[k], prev = P, D
    k, l, out = ns, na, []
    while k > 0 and l >= 0:
        p = ptr[k, l]
        if p == 2:
            l -= 1
        elif p == 1:
            k -= 1
        else:
            out.append((k - 1, l - 1))
            k, l = k - 1, l - 1
    return out[::-1]


def match_notes(sb, sp, warp, on, ap, win):
    """sb/sp: score beats/pitches; on/ap: audio onsets/pitches.
    Returns dict score_idx -> audio_idx."""
    e = warp(sb)
    res = {}
    for p in np.intersect1d(sp, ap):
        si = np.where(sp == p)[0]
        si = si[np.argsort(e[si], kind="stable")]
        ai = np.where(ap == p)[0]
        ai = ai[np.argsort(on[ai], kind="stable")]
        for k, l in _match_sorted(e[si], on[ai], win):
            res[int(si[k])] = int(ai[l])
    return res


# ---------------------------------------------------------------- main
def align(notes, meta, tr, anchors=None, split=60, log=print, check=None, timing="sheet",
          time_sig=None, progress=None):
    """notes: score notes {start, dur, pitch, hand, measure} (beats);
    meta: measures {start, len}; tr: transcription {"notes": [(on, off, pitch,
    vel)], "pedal": [(on, off)], "rolls": {...} or None}; anchors: [(beat,
    video_time)] (chunk display times).

    The sheet decides every note: the result has exactly the score's notes
    (pitches and hands; OMR-missed 8va/8vb runs and single misreads take the
    played pitch), except that an unheard note continuing the same pitch exactly
    where it ends is merged into it as a held note (a tie the OMR missed). The
    audio gives onsets, releases, velocities and the pedal. Times in the
    result are MIDI times = audio time - offset (MIDI starts one beat, or the
    pickup, before the first note). Returns {"notes", "pedal", "warp",
    "offset", "report", "stats"}.

    timing="sheet" (default): every note plays exactly at its written rhythm;
    the recording gives one smooth tempo curve (fit_tempo through the heard
    notes), the loudness of each note and the pedal. timing="performance": each
    heard note at the moment it was played (the old behaviour)."""
    check = check or (lambda: None)
    prog = progress or (lambda f: None)
    n_sheet = len(notes)
    uniq = {}  # OMR double voices: one key can't be struck twice at once (not even
    for n in notes:  # by both hands: the same note read on both staves, cute bar 7)
        key = (round(n["start"], 4), n["pitch"])
        if key not in uniq or n["dur"] > uniq[key]["dur"]:
            uniq[key] = n
    notes = sorted(uniq.values(), key=lambda n: (n["start"], n["pitch"]))
    sb = np.array([n["start"] for n in notes], float)
    sd = np.array([n["dur"] for n in notes], float)
    sp = np.array([n["pitch"] for n in notes], int)
    hands = [n["hand"] for n in notes]
    if not len(notes) or not tr["notes"]:
        raise ValueError("nothing to align")
    # the piano part of the transcription: after the sheet first appears
    # (no channel intro), only at pitches the sheet has (+ octaves for 8va)
    t_cut = min(t for _, t in anchors) - 1.0 if anchors else -1e9
    allp = sorted(tr["notes"])
    rep_a = [x for x in allp if x[0] < t_cut]
    tn = [x for x in allp if x[0] >= t_cut]
    sheet_p = set(sp.tolist())
    near_p = {p + s for p in sheet_p for s in (0, 1, -1, 2, -2, 12, -12, 24, -24)}
    rep_a += [x for x in tn if x[2] not in near_p]
    tn = [x for x in tn if x[2] in near_p]
    if not tn:
        raise ValueError("no piano notes in the audio")
    on = np.array([x[0] for x in tn], float)
    ap = np.array([x[2] for x in tn], int)

    # 1-2. frame DTW -> coarse beat->time warp (sheet pitches only)
    exact = [x for x in tn if x[2] in sheet_p]
    prog(0.05)
    warp, dstats = coarse_warp(sb, sd, sp, exact, anchors, log, check)
    check()
    prog(0.55)

    # 3. note matching per pitch (a transcription note only matches a sheet
    # note of the same pitch), refining the warp from the matches
    m = match_notes(sb, sp, warp, on, ap, 0.35)
    for win in (0.2, 0.15):
        if len(m) >= 2:
            ks = list(m)
            warp = Warp(sb[ks], on[[m[k] for k in ks]])
        m = match_notes(sb, sp, warp, on, ap, win)
    check()
    e = warp(sb)

    # 3a. the instrument's own doubling: organ stops (16', 4', 2', 5 1/3',
    # 2 2/3'), octave-layered synth patches and bright tones make the listener
    # hear a second note an octave or a fifth from the key played. Where that
    # happens with a good share of the matched notes, a heard note at such a
    # distance from a sheet note, at its moment, is that key's sound: it
    # explains no sheet note (no slipped note), and in such a song a note
    # heard only at that distance is the doubling of a written note whose own
    # pitch the listener missed - never an 8va run or a misread.
    used = set(m.values())
    echo, echo_d = _echoes(m, sb, sp, on, ap, used, e)
    used |= echo

    # 4. OMR-missed 8va / 8vb: >= 4 consecutive notes of one hand, none heard
    # at the written pitch, all heard exactly 1-2 octaves away (and the written
    # pitch silent there)
    rolls = tr.get("rolls")
    shift, octs = {}, []
    for s in (12, -12, 24, -24):
        if s in echo_d:
            continue
        cand = {}
        for k in range(len(notes)):
            if k in m or k in shift:
                continue
            ok = [int(l) for l in np.where((ap == sp[k] + s) & (np.abs(on - e[k]) <= 0.12))[0]
                  if l not in used and not _sounding(rolls, int(sp[k]), float(on[l]))]
            if ok:
                cand[k] = min(ok, key=lambda l: abs(on[l] - e[k]))
        for h in ("R", "L"):
            seq = sorted((k for k in range(len(notes)) if hands[k] == h),
                         key=lambda k: (sb[k], sp[k]))
            run = []
            for k in seq + [None]:
                if k is not None and k in cand and cand[k] not in used and all(cand[k] != cand[r] for r in run):
                    run.append(k)
                    continue
                if len(run) >= 4:
                    for r in run:
                        shift[r], m[r] = s, cand[r]
                        used.add(cand[r])
                    octs.append({"hand": h, "shift": s, "notes": len(run),
                                 "from": _where(meta, min(sb[run])),
                                 "to": _where(meta, max(sb[run]))})
                run = [k] if k is not None and k in cand else []

    # 4a. OMR beat-position slips (voices read one after the other: Gymnopedie's
    # chords 2 beats late in 5-beat bars): a sheet note not heard near where the
    # sheet puts it, while its exact pitch is played, unexplained, inside the
    # same bar, is that note. Nearest first; nothing is added.
    # A chord whose other notes were heard where the sheet puts it was read in
    # the right place: its unheard notes stay with it (moving them onto a
    # same-pitch note the performer adds elsewhere in the bar splits the chord -
    # Sunny, Ballade). A slipped chord moves as one: its notes must land
    # together, or none of them moves.
    starts = np.array([x["start"] for x in meta], float)
    ends = starts + np.array([x["len"] for x in meta], float)
    group = {}
    for k in range(len(notes)):
        group.setdefault((round(float(sb[k]), 4), hands[k]), []).append(k)
    heard_at = {g for g, ks in group.items() if any(k in m for k in ks)}
    bar_cands = []
    for k in range(len(notes)):
        if k in m or (round(float(sb[k]), 4), hands[k]) in heard_at:
            continue
        mi = int(np.clip(np.searchsorted(starts, sb[k] + 1e-6) - 1, 0, len(meta) - 1))
        t0, t1 = float(warp(starts[mi])) - 0.05, float(warp(ends[mi])) + 0.05
        for l in np.where((ap == sp[k]) & (on >= t0) & (on < t1))[0]:
            if int(l) not in used:
                bar_cands.append((abs(on[l] - e[k]), k, int(l)))
    in_bar = {}
    for cost, k, l in sorted(bar_cands):
        if k in in_bar or l in used:
            continue
        in_bar[k] = l
        used.add(l)
    for g, ks in group.items():
        mv = [k for k in ks if k in in_bar]
        if len(mv) >= 2 and np.ptp([on[in_bar[k]] for k in mv]) > 0.06:
            for k in mv:  # the chord's notes didn't land together: no slip
                used.discard(in_bar.pop(k))
    m.update(in_bar)

    # 4b. single-note OMR misreads (wrong accidental, a line off, octave): a sheet
    # note not heard at its written pitch, while an otherwise unexplained note
    # 1-2 semitones or an octave away is played at that very moment, is that
    # note. It takes the played pitch, timing and length. Nothing is added: the
    # MIDI still has exactly one note per sheet note.
    mates0, at_beat = {}, {}
    for k, l in m.items():
        mates0.setdefault(round(float(sb[k]), 4), []).append(on[l])
    for k in range(len(notes)):
        at_beat.setdefault(round(float(sb[k]), 4), set()).add(int(sp[k]))
    cands = []
    for k in range(len(notes)):
        if k in m:
            continue
        b = round(float(sb[k]), 4)
        mt = mates0.get(b, [])
        t = float(np.median(mt)) if mt else float(e[k])
        win = 0.06 if mt else 0.1
        for d in (1, -1, 2, -2, 12, -12):
            if sp[k] + d in at_beat[b] or d in echo_d:  # another sheet note's pitch / the timbre's doubling
                continue
            for l in np.where((ap == sp[k] + d) & (np.abs(on - t) <= win))[0]:
                if int(l) not in used and not _sounding(rolls, int(sp[k]), float(on[l])):
                    cost = abs(on[l] - t) + (0.01 * abs(d) if abs(d) < 12 else 0.03)
                    cands.append((cost, k, int(l), d))
    fix, rep_fix, kept, rep_kept = {}, [], set(), []
    for cost, k, l, d in sorted(cands):
        if k in m or l in used:
            continue
        if (notes[k].get("pconf") or 0.0) >= PITCH_SURE:   # the reader is sure of the sheet note
            if k not in kept:
                kept.add(k)
                rep_kept.append({**_where(meta, sb[k]), "sheet": note_name(int(sp[k])),
                                 "heard": note_name(int(sp[k] + d)), "hand": hands[k],
                                 "pconf": notes[k]["pconf"], "time": round(float(on[l]), 3)})
            continue
        m[k], fix[k] = l, d
        used.add(l)
        rep_fix.append({**_where(meta, sb[k]), "sheet": note_name(int(sp[k])),
                        "played": note_name(int(sp[k] + d)), "hand": hands[k],
                        "time": round(float(on[l]), 3)})

    prog(0.7)
    # 5. every sheet note gets a time: matched -> the audio; others -> the
    # matched onset of their chord, an onset in the model's activation, or the warp
    rolls = tr.get("rolls")
    placed, mates = {}, {}
    for k, l in m.items():
        placed.setdefault(int(ap[l]), []).append(on[l])
        mates.setdefault(round(float(sb[k]), 4), []).append(on[l])
    out, rep_s, how = [], [], {"chord": 0, "onset": 0, "warp": 0}
    for k, n in enumerate(notes):
        p = int(sp[k] + shift.get(k, 0) + fix.get(k, 0))
        nl = max(0.05, float(warp(sb[k] + sd[k]) - e[k]))  # warped notated length
        if k in m:
            a0, a1, _, v = tn[m[k]]
            a1 = max(a1, a0 + 0.04)  # the played length (detached playing stays detached)
            src = ("octave" if k in shift else "pitchfix" if k in fix
                   else "moved" if k in in_bar else "match")
            out.append({"on": a0, "off": a1, "pitch": p, "vel": v, "hand": n["hand"],
                        "src": src, "beat": float(sb[k]), "bend": float(sb[k] + sd[k]), "nl": nl})
            continue
        mt = mates.get(round(float(sb[k]), 4), [])
        guess = float(np.median(mt)) if mt else float(e[k])
        pk = _onset_peak(rolls, p, guess, placed.get(p, []), 0.08 if mt else 0.12)
        if mt and (max(mt) - min(mt) <= 0.05 or pk is None):
            t0, src = guess, "chord"
        elif pk is not None:
            t0, src = pk, "onset"
        else:
            t0, src = guess, "warp"
        while any(abs(t0 - x) < 0.03 for x in placed.get(p, [])):  # never re-strike at once
            t0 += 0.03
        how[src] += 1
        placed.setdefault(p, []).append(t0)
        out.append({"on": t0, "off": t0 + nl, "pitch": p, "vel": None, "hand": n["hand"],
                    "src": src, "beat": float(sb[k]), "bend": float(sb[k] + sd[k]), "nl": nl})
        rep_s.append({**_where(meta, sb[k]), "pitch": note_name(p), "hand": n["hand"],
                      "time": round(t0, 3), "timed_by": src})

    # unheard sheet notes: as long as the heard notes of the same chord and hand;
    # otherwise the way this performer holds nearby notes (played length /
    # notated length of heard notes in the same hand). Never longer than notated.
    heard = [x for x in out if x["vel"] is not None]
    ht = np.array([x["on"] for x in heard])
    hr = np.array([(x["off"] - x["on"]) / x["nl"] for x in heard], float)
    hh = np.array([x["hand"] for x in heard])
    chord_len = {}
    for x in heard:
        chord_len.setdefault((round(x["beat"], 4), x["hand"]), []).append(x["off"] - x["on"])
    for x in out:
        if x["vel"] is not None:
            continue
        cl = chord_len.get((round(x["beat"], 4), x["hand"]))
        if cl:
            d = float(np.median(cl))
        else:
            sel = (np.abs(ht - x["on"]) < 3.0) & (hh == x["hand"]) if len(ht) else np.zeros(0, bool)
            r = float(np.median(hr[sel])) if sel.sum() >= 3 else (float(np.median(hr)) if len(hr) else 0.6)
            d = x["nl"] * float(np.clip(r, 0.1, 1.0))
        x["off"] = x["on"] + float(np.clip(d, 0.04, x["nl"]))

    # missed ties (the user's one exception to "one MIDI note per sheet note"): an
    # unheard sheet note of the same pitch and hand that starts exactly where the
    # previous such note ends on the sheet is that note held on - a tie Audiveris
    # didn't export (often across a system break). Re-striking it would sound
    # wrong, so it is merged into the held note: a heard note keeps its played
    # release (which already covers the tie), an unheard one holds to the end.
    ends, tied, rep_tie = {}, set(), []
    # a chord struck again (some of its notes heard re-struck right there) is
    # repeated, not tied: its unheard notes were missed by the model, not held
    # (Anomalie bar 22: repeated eighth chords merged into held notes)
    heard_now, ending = {}, {}
    for k, x in enumerate(out):
        if x["vel"] is not None:
            heard_now.setdefault((x["hand"], round(float(sb[k]), 3)), set()).add(x["pitch"])
        ending.setdefault((x["hand"], round(float(sb[k] + sd[k]), 3)), set()).add(x["pitch"])
    for k in sorted(range(len(out)), key=lambda k: (sb[k], out[k]["pitch"])):
        x, held = out[k], k
        key = (x["hand"], round(float(sb[k]), 3))
        root = ends.get((x["hand"], x["pitch"], key[1]))
        restruck = bool(heard_now.get(key, set()) & ending.get(key, set()))
        if root is not None and x["vel"] is None and not restruck:
            if out[root]["vel"] is None:
                out[root]["off"] = max(out[root]["off"], x["off"])
            out[root]["bend"] = max(out[root]["bend"], x["bend"])
            tied.add(k)
            rep_tie.append({**_where(meta, sb[k]), "pitch": note_name(x["pitch"]),
                            "hand": x["hand"]})
            held = root   # a chain of ties keeps extending the first note
        ends[(x["hand"], x["pitch"], round(float(sb[k] + sd[k]), 3))] = held
    out = [x for k, x in enumerate(out) if k not in tied]

    # velocities: damp outliers (backing track), unmatched from their neighbours
    # (a little softer: the model didn't hear them at all)
    ht = np.array([x["on"] for x in heard])
    hv = np.array([x["vel"] for x in heard], float)
    hh = np.array([x["hand"] for x in heard])
    gmed = float(np.median(hv)) if len(hv) else 64.0
    vel = []
    for x in out:
        sel = (np.abs(ht - x["on"]) < 2.0) & (hh == x["hand"]) if len(ht) else np.zeros(0, bool)
        med = float(np.median(hv[sel])) if sel.sum() >= 3 else gmed
        v = med - 8 if x["vel"] is None else float(np.clip(x["vel"], med - 25, med + 25))
        vel.append(int(np.clip(round(v), 1, 127)))
    for x, v in zip(out, vel):
        x["vel"] = v

    prog(0.85)
    timing_stats = {"timing": "performance"}
    meta_out, beat_map = meta, None
    if timing == "sheet":
        meta_r, bmap, fixed = _repair_bars(out, meta, tn, log)
        sw = _sheet_timing(out, time_sig, log, meta_r)
        if sw is not None:
            warp, timing_stats = sw
            meta_out, beat_map = meta_r, bmap
            timing_stats["bars_repaired"] = len(fixed)
        else:                       # too little heard: the played times stay, so do the bars
            for x in out:
                x["beat"], x["bend"] = x.get("_b0", x["beat"]), x["bend"] - (x["beat"] - x.get("_b0", x["beat"]))

    # chords that don't sound together (heard notes > 80 ms from their chord):
    # rolled chords do this a little; a wrong match does it a lot
    spread, n_chord = 0, 0
    by_chord = {}
    for x in out:
        if x["src"] not in ("chord", "onset", "warp"):
            by_chord.setdefault((round(x["beat"], 4), x["hand"]), []).append(x["on"])
    for ts in by_chord.values():
        if len(ts) >= 2:
            med = float(np.median(ts))
            n_chord += len(ts)
            spread += sum(abs(t - med) > 0.08 for t in ts)

    # timing far from the smooth warp (rubato beyond the beat), for the report
    loc = lambda b: float(np.clip(warp(b + 0.5) - warp(b - 0.5), 0.1, 2.0))
    rep_shift = []
    for k, l in m.items():
        sh = on[l] - e[k]
        if abs(sh) > max(0.08, 0.3 * loc(sb[k])):
            rep_shift.append({**_where(meta, sb[k]), "pitch": note_name(int(ap[l])),
                              "shift_ms": round(sh * 1000), "time": round(float(on[l]), 3)})

    # MIDI starts at the music: one beat (or the pickup) before the first note
    first = min(x["on"] for x in out)
    last = max(x["off"] for x in out)
    t_m0 = float(warp(meta[0]["start"]))
    beat0 = float(np.clip(warp(meta[0]["start"] + 1) - t_m0, 0.15, DMAX))
    t0 = t_m0 if first - t_m0 >= 0.5 * beat0 else t_m0 - beat0
    offset = max(0.0, min(t0, first - 0.05))
    for x in out:
        x["on"] -= offset
        x["off"] -= offset
    pedal = [(max(a, first) - offset, min(b, last + 3.0) - offset)
             for a, b in tr.get("pedal") or [] if b > first and a < last]
    if timing_stats.get("timing") == "sheet":
        pedal = _snap_pedal(pedal, sorted({x["on"] for x in out}))
    warp = Warp(warp.b, warp.t - offset)
    out.sort(key=lambda x: (x["on"], x["pitch"]))

    rep_a += [x for l, x in enumerate(tn) if l not in used]
    rep_a = [{"time": round(a, 3), "pitch": note_name(p), "vel": v,
              "reason": "before the sheet appears" if a < t_cut else
              "pitch not in the sheet" if p not in near_p else "no sheet note there"}
             for a, _, p, v in sorted(rep_a)]
    stats = {"score_notes": len(notes), "sheet_duplicates_merged": n_sheet - len(notes),
             "matched": len(m),
             "matched_pct": round(100.0 * len(m) / len(notes), 1),
             "octave_shifts": len(octs), "octave_shifted_notes": len(shift),
             "misreads_fixed": len(fix), "misreads_refused": len(kept), "moved_in_bar": len(in_bar),
             "timbre_doubling": echo_d, "doubling_notes_ignored": len(echo),
             "ties_merged": len(tied),
             "split_chord_pct": round(100.0 * spread / max(1, n_chord), 1),
             "score_only": len(notes) - len(m), "score_only_by_chord": how["chord"],
             "score_only_by_onset": how["onset"], "score_only_by_warp": how["warp"],
             "audio_notes": len(allp), "audio_only_ignored": len(allp) - len(m),
             "audio_offset": round(offset, 4), **dstats, **timing_stats}
    log(f"align: matched {len(m)}/{len(notes)} sheet notes ({len(shift)} in {len(octs)} "
        f"octave runs); unmatched timed by chord {how['chord']}, onset {how['onset']}, "
        f"warp {how['warp']}; {len(tied)} missed ties merged; "
        f"{len(allp) - len(m)} audio notes ignored; "
        f"MIDI starts at {offset:.2f} s of the audio")
    # which recorded note each heard sheet note is: (written beat, the recorded
    # pitch, its onset s), for readings.choose (the notes another bar has)
    heard_as = [(float(sb[k]), int(ap[l]), float(on[l])) for k, l in m.items()]
    return {"notes": out, "pedal": pedal, "warp": warp, "offset": offset, "t_cut": t_cut,
            "stats": stats, "meta": meta_out, "beat_map": beat_map, "heard_as": heard_as,
            "report": {"score_only": rep_s, "octave_shifts": octs, "misreads_fixed": rep_fix,
                       "misreads_refused": rep_kept,
                       "ties_merged": rep_tie,
                       "large_shifts": rep_shift,
                       "audio_only": rep_a}}


def fit_tempo(pb, pt, pw=None, b_lo=None, b_hi=None, lam=1.0, delta=0.04, delta_s=0.03, iters=15,
              knots=None):
    """Smooth beat -> seconds map through (beat, onset time, weight) points.

    One unknown per beat (the time each beat falls on; tempo is constant within
    a beat). Minimises a robust (Huber) misfit to the points plus lam x a robust
    penalty on tempo changes from one beat to the next: a few wrong points can't
    bend it, rubato and ritardandi are followed, a fermata or a sudden a tempo
    costs only linearly. Beats without points take the tempo of their
    neighbours. knots: the beats the tempo may change on (default: every
    whole beat; the MIDI writer's beat grid, which follows the bars, when given).
    Returns (knot beats, knot times)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    pb, pt = np.asarray(pb, float), np.asarray(pt, float)
    pw = np.ones(len(pb)) if pw is None else np.asarray(pw, float)
    b_lo = float(np.floor(min(pb.min(), b_lo if b_lo is not None else pb.min())))
    b_hi = float(np.ceil(max(pb.max(), b_hi if b_hi is not None else pb.max())))
    if knots is None:
        kb = np.arange(b_lo, b_hi + 1.0)
    else:
        kb = np.unique(np.round(np.concatenate([np.asarray(knots, float), [b_lo, b_hi]]), 6))
        kb = kb[(kb >= b_lo) & (kb <= b_hi)]
    K, n = len(kb), len(pb)
    i = np.clip(np.searchsorted(kb, pb, side="right") - 1, 0, K - 2)
    f = pb - kb[i]
    A = sp.csr_matrix((np.concatenate([1 - f, f]), (np.tile(np.arange(n), 2), np.concatenate([i, i + 1]))),
                      shape=(n, K))
    # tempo change between neighbouring knot intervals (slopes, per beat)
    h = np.diff(kb)
    D = sp.diags([1 / h[:-1], -(1 / h[:-1] + 1 / h[1:]), 1 / h[1:]], [0, 1, 2], shape=(K - 2, K))
    # start through the points themselves (monotone), so the robust weights start
    # from small residuals everywhere: a rubato piece is far from any one tempo
    o = np.argsort(pb, kind="stable")
    x = np.interp(kb, pb[o], np.maximum.accumulate(pt[o]))
    for _ in range(iters):
        r = A @ x - pt
        wd = pw * np.minimum(1.0, delta / np.maximum(np.abs(r), 1e-9))
        d = D @ x
        ws = np.minimum(1.0, delta_s / np.maximum(np.abs(d), 1e-9))
        M = (A.T @ sp.diags(wd) @ A + lam * (D.T @ sp.diags(ws) @ D) + 1e-9 * sp.eye(K)).tocsc()
        x_new = spl.spsolve(M, A.T @ (wd * pt))
        if np.max(np.abs(x_new - x)) < 1e-5:
            x = x_new
            break
        x = x_new
    # always forward. No tempo limit: where the points say so the map follows,
    # e.g. a cadenza the sheet counts as 7 beats played in 0.4 s (Hugo); a
    # duplicated page that made the old alignment rush is removed before this.
    spb = np.maximum(np.diff(x), 0.005 * np.diff(kb))
    # before the first / after the last heard beat there is nothing to follow: the
    # piece's usual tempo, not the last few beats' (Skating's ending vamp)
    typical = float(np.median(spb / np.diff(kb))) * np.diff(kb)   # seconds per interval
    first, last = float(pb.min()), float(pb.max())
    spb = np.where(kb[1:] <= first + 1e-9, typical, spb)
    spb = np.where(kb[:-1] >= last - 1e-9, typical, spb)
    x0 = float(np.interp(first, kb, x))      # keep the first heard beat where it is
    t = np.concatenate([[0.0], np.cumsum(spb)])
    t += x0 - float(np.interp(first, kb, t))
    return kb, t



def _detect_swing(heard, tm, time_sig):
    """Swung eighths: the off-beat eighths of a simple meter (x.5 beats on the
    sheet) played consistently late, like 2:1. Returns the played position of the
    off-beat (0.5 = straight) or None."""
    if time_sig and time_sig[1] not in (2, 4):
        return None
    obs = []
    for x in heard:
        b = x["beat"]
        if abs(b - np.floor(b) - 0.5) < 1e-3 and x["bend"] - b <= 0.5 + 1e-3:
            fb = float(tm.inverse(x["played"])) - np.floor(b)
            if 0.3 < fb < 0.85:
                obs.append(fb)
    if len(obs) < 24:
        return None
    obs = np.array(obs)
    s = float(np.median(obs))
    if 0.56 <= s <= 0.75 and np.mean(obs > 0.54) >= 0.65:
        return round(s, 3)
    return None


def _snap(q, triplets=True):
    """Nearest 16th (or triplet 8th) position."""
    base = np.floor(q)
    cand = [base + k / 4 for k in range(5)] + ([base + k / 3 for k in range(4)] if triplets else [])
    return float(min(cand, key=lambda c: abs(c - q)))


def _is_triplet(p):
    return abs(p * 3 - round(p * 3)) < 1e-3 and abs(p * 4 - round(p * 4)) > 1e-3


def _overlap(g, c):
    """How well a played cluster c fits written chord g: the pitches it has
    (1 each) plus ones a semitone or an octave off (a missed accidental or
    octave line: 0.3 each, so in chromatic writing the right notes win), and
    the share of the chord found either way."""
    exact = len(g & c)
    near = sum(1 for p in g - c if any(p + d in c for d in (-1, 1, -12, 12)))
    return exact + 0.3 * near, (exact + near) / max(1, len(g))


def _bar_sequence_match(groups, clusters, gpos=None, cpos=None, gaps=None):
    """Written chords (in order) to played onset clusters (in time order), by
    the pitches they share, order kept (an LCS): a misread rhythm can't throw
    it off. A chord counts by how many of its notes are found, so a single
    unplayed note can't take a full chord's place; between equally good
    matches, the one played about where it is written in the bar (gpos, cpos:
    fractions of the bar) wins. Two clusters under 70 ms apart (gaps[j]: from
    cluster j-1 to j) may be one chord spread out. Returns {group index: [cluster
    indices]}."""
    G, C = len(groups), len(clusters)

    def score(i, js):
        c = set().union(*(clusters[j] for j in js))
        v, frac = _overlap(groups[i], c)
        if v <= 0 or frac < 0.3:
            return -1e9
        if gpos is not None:
            v -= 0.1 * abs(gpos[i] - float(np.mean([cpos[j] for j in js])))
        return v

    sc = np.array([[score(i, [j]) for j in range(C)] for i in range(G)]).reshape(G, C)
    sc2 = np.full((G, C), -1e9)                  # group i on clusters j-1 and j together
    if gaps is not None:
        for j in range(1, C):
            if gaps[j] < 0.07:
                for i in range(G):
                    sc2[i, j] = score(i, [j - 1, j])
    S = np.zeros((G + 1, C + 1))
    for i in range(1, G + 1):
        for j in range(1, C + 1):
            best = max(S[i - 1, j], S[i, j - 1], S[i - 1, j - 1] + sc[i - 1, j - 1])
            if j >= 2:
                best = max(best, S[i - 1, j - 2] + sc2[i - 1, j - 1])
            S[i, j] = best
    out, i, j = {}, G, C
    while i > 0 and j > 0:
        if sc[i - 1, j - 1] > 0 and abs(S[i, j] - (S[i - 1, j - 1] + sc[i - 1, j - 1])) < 1e-9:
            out[i - 1] = [j - 1]
            i, j = i - 1, j - 1
        elif j >= 2 and sc2[i - 1, j - 1] > 0 and abs(S[i, j] - (S[i - 1, j - 2] + sc2[i - 1, j - 1])) < 1e-9:
            out[i - 1] = [j - 2, j - 1]
            i, j = i - 1, j - 2
        elif S[i - 1, j] >= S[i, j - 1]:
            i -= 1
        else:
            j -= 1
    return out


def _repair_bars(out, meta, tn, log):
    """Bars the OMR read with a wrong length (a grace note read as a quarter, a
    rest missing: a 4/4 bar of 7 beats) that the performer plays as a normal
    bar. Their chords are matched to the recording again, in order, by pitch;
    where the written positions slipped (a run of chords all played the same
    distance earlier or later than written) the run moves back by that
    distance, rounded to a 16th, keeping the written rhythm inside it; a chord
    nobody played goes with its run. Regression (Anomalie bar 22: the grace note
    read as a quarter pushed the rest of the bar 3 beats late; its eighth
    chords came out as a 50 ms stutter). Later bars move by the beats the bar
    gained or lost. Changes out in place; returns (new meta, beat map
    old->new, repaired bar numbers)."""
    for x in out:
        x["_b0"] = x["beat"]                  # written position, before any bar moves
    heard = [x for x in out if x["src"] in ("match", "octave", "pitchfix", "moved")]
    if len(heard) < 8 or not meta:
        return meta, None, []
    L0 = float(np.median([m["len"] for m in meta]))
    pts = {}
    for x in heard:
        if x["src"] != "moved":
            pts.setdefault(round(x["beat"], 4), []).append(x["on"])
    if len(pts) < 8:
        return meta, None, []
    pb = np.array(sorted(pts))
    pt = np.array([float(np.median(pts[b])) for b in pb])
    kb, kt = fit_tempo(pb, pt, None, min(x["beat"] for x in out) - 1, max(x["bend"] for x in out) + 1)
    spb = np.diff(kt) / np.diff(kb)
    ton = np.array([a[0] for a in tn], float)
    tp = np.array([a[2] for a in tn], int)
    starts = np.array([m["start"] for m in meta], float)
    by_bar = {}
    for x in out:
        i = int(np.clip(np.searchsorted(starts, x["beat"] + 1e-6) - 1, 0, len(meta) - 1))
        by_bar.setdefault(i, []).append(x)

    def heard_at(b):
        ts = [x["on"] for x in heard if abs(x["_b0"] - b) < 1e-4]
        return float(np.median(ts)) if ts else None

    # the local tempo a bar is judged by: seconds per beat of the nearest bars
    # read at their right length, downbeat to heard downbeat. Not the curve: a
    # misread bar seldom comes alone (Gymnopédie bars 18-20, each read 5 beats
    # long, its two voices one after the other) and the curve bends to them.
    good = {}
    for j, m in enumerate(meta[:-1]):
        if abs(m["len"] - float(m.get("nominal") or L0)) < 0.25:
            a, b = heard_at(m["start"]), heard_at(m["start"] + m["len"])
            if a is not None and b is not None and b > a:
                good[j] = (b - a) / m["len"]

    def local_spb(i, s0, L):
        near = [good[j] for j in sorted(good, key=lambda j: abs(j - i)) if j != i][:6]
        if len(near) >= 2:
            return float(np.median(near))
        k = int(np.clip(np.searchsorted(kb, s0), 0, len(spb) - 1))
        near = np.concatenate([spb[max(0, k - 12):max(0, k - 1)], spb[k + int(L) + 1:k + int(L) + 13]])
        return float(np.median(near)) if len(near) else float(np.median(spb))

    new_meta, shift, fixed, olds, news = [], 0.0, [], [], []
    for i, m in enumerate(meta):
        s0, L = float(m["start"]), float(m["len"])
        nom = float(m.get("nominal") or L0)
        xs = by_bar.get(i, [])
        olds.append(s0)
        news.append(s0 + shift)
        newpos = None
        if abs(L - nom) >= 0.25 and xs:
            loc = local_spb(i, s0, L)
            t0 = heard_at(s0)
            t1 = heard_at(s0 + L) if i + 1 < len(meta) else None
            if t0 is None:
                # no downbeat heard: the previous bar's last heard chord plus the
                # written time left in that bar (the curve itself may rush here:
                # Skating bar 38, read with an empty first beat)
                prev = [x for x in heard if s0 - 4 * nom <= x["_b0"] < s0 - 1e-6]
                if prev:
                    lastb = max(x["_b0"] for x in prev)
                    t0 = float(np.median([x["on"] for x in prev if abs(x["_b0"] - lastb) < 1e-4])) + (s0 - lastb) * loc
            t0 = t0 if t0 is not None else float(np.interp(s0, kb, kt))
            t1 = t1 if t1 is not None else float(np.interp(s0 + L, kb, kt))
            beats = (t1 - t0) / loc if loc > 0 else 0
            if t1 > t0 and abs(beats - nom) < abs(beats - L) and abs(beats - nom) <= 0.35 * nom:
                newpos, times, _ = _reposition_bar(xs, s0, L, nom, t0, t1, ton, tp)
        elif xs and L >= 1:
            # the right length, but a run of chords played well before where it is
            # written (a note read too long early in the bar, the rest in both
            # hands a beat late: Sunny bar 12). Only earlier: a held note (a
            # fermata) makes the rest come later, and that is the performance.
            t0, t1 = heard_at(s0), (heard_at(s0 + L) if i + 1 < len(meta) else None)
            loc = local_spb(i, s0, L)
            if t0 is not None and t1 is not None and t1 > t0 and abs((t1 - t0) / loc - L) <= 0.2 * L:
                cand, times, offgrid = _reposition_bar(xs, s0, L, L, t0, t1, ton, tp)
                early = [p for p in times if cand.get(p, p) <= p - 0.5 + 1e-6]
                # a slip moves a run as a block by a note value: every chord still
                # apart and on its own grid. A run that had to squeeze to fit is a
                # flourish played fast (Anomalie bar 42); triplets pushed off the
                # triplet grid are a swung anticipation (Skating bar 8). The
                # tempo curve has those.
                if len(early) >= 2 and len(set(cand.values())) == len(cand) and not offgrid:
                    newpos, nom = cand, L
        if newpos is not None:
            for x in xs:
                p = round(x["_b0"] - s0, 4)
                # the tempo fit takes the re-matched times here (the first
                # matching followed the misread rhythm)
                if x["src"] in ("match", "octave", "pitchfix", "moved"):
                    if p in times:
                        x["on"] = times[p]
                    else:
                        x["nofit"] = True
                e = x["bend"] - s0
                nb = s0 + shift + newpos[p]
                if e <= L + 1e-6:
                    nxt = [newpos[q] for q in newpos if newpos[q] > newpos[p] + 1e-6 and
                           any(y["hand"] == x["hand"] and abs(y["_b0"] - s0 - q) < 1e-4 for y in xs)]
                    ne = nb + min(e - p, (min(nxt) - newpos[p]) if nxt else e - p, nom - newpos[p])
                    ne = max(ne, nb + 0.125)
                else:                                # held into a later bar
                    ne = x["bend"] + shift + (nom - L)
                x["beat"], x["bend"], x["repaired"] = nb, ne, True
            fixed.append(i + 1)
            new_meta.append(dict(m, start=s0 + shift, len=nom))
            shift += nom - L
        else:
            for x in xs:
                x["beat"] += shift
                x["bend"] += shift
            new_meta.append(dict(m, start=s0 + shift))
    if not fixed:
        return meta, None, []
    olds.append(float(meta[-1]["start"] + meta[-1]["len"]))
    news.append(new_meta[-1]["start"] + new_meta[-1]["len"])
    o, n = np.array(olds), np.array(news)

    def beat_map(b):
        b = np.asarray(b, float)
        return np.where(b > o[-1], b + (n[-1] - o[-1]), np.interp(b, o, n))
    log(f"sheet timing: {len(fixed)} bar(s) read with the wrong length "
        f"({', '.join(map(str, fixed[:12]))}{'...' if len(fixed) > 12 else ''}) put right from the performance")
    return new_meta, beat_map, fixed


def _reposition_bar(xs, s0, L, nom, t0, t1, ton, tp):
    """New positions (bar-relative beats) of a misread bar's written onsets,
    and the played time of each one found in the recording."""
    groups = {}
    for x in xs:
        groups.setdefault(round(x["_b0"] - s0, 4), set()).add(int(x["pitch"]))
    ps = sorted(groups)
    top = nom - 0.125
    want = {q for g in groups.values() for p in g for q in (p, p - 1, p + 1, p - 12, p + 12)}
    sel = np.where((ton >= t0 - 0.06) & (ton < t1 - 0.03))[0]
    sel = sel[np.isin(tp[sel], list(want))]
    clusters, ctimes = [], []
    for j in sel[np.argsort(ton[sel])]:
        # a cluster: onsets under 40 ms apart (a grace note 48 ms before its
        # chord stays apart, Anomalie bar 22); a chord spread wider is two
        # clusters the matching may join (Skating bar 117)
        if ctimes and ton[j] - ctimes[-1][-1] < 0.04:
            clusters[-1].add(int(tp[j]))
            ctimes[-1].append(float(ton[j]))
        else:
            clusters.append({int(tp[j])})
            ctimes.append([float(ton[j])])
    gaps = [0.0] + [ctimes[j][0] - ctimes[j - 1][-1] for j in range(1, len(ctimes))]
    hit = (_bar_sequence_match([groups[p] for p in ps], clusters, [p / L for p in ps],
                               [(float(np.median(c)) - t0) / (t1 - t0) for c in ctimes], gaps)
           if clusters else {})
    times = {ps[g]: float(np.median([t for c in cs for t in ctimes[c]])) for g, cs in hit.items()}
    played = {p: (t - t0) / (t1 - t0) * nom for p, t in times.items()}
    # runs of onsets shifted by the same amount (the misreading); each keeps its
    # written rhythm, moved by its shift rounded to a 16th
    runs, cur = [], []
    for p in ps:
        if p in played:
            d = played[p] - p
            if cur and abs(d - np.median([played[q] - q for q in cur])) > 0.2:
                runs.append(cur)
                cur = []
            cur.append(p)
    if cur:
        runs.append(cur)
    # the bar's finest written note value: a slip is a whole number of them (a
    # run played 1.87 beats early in eighths slipped by 2; a slow piece's chord a
    # little late, in a bar of beats, is on its beat - Gymnopédie - while in a
    # bar of 16ths 3/4 of a beat is 3/4 of a beat - Anomalie bar 5)
    fu = next((u for u in (1.0, 0.5, 1 / 3) if all(abs(p / u - round(p / u)) < 1e-3 for p in ps)), 0.25)
    newpos, last, offgrid = {}, None, 0
    for run in runs:
        m = float(np.median([played[p] - p for p in run]))
        D = float(np.floor(m / fu + 0.5)) * fu
        for p in run:
            v = p + D
            if abs(_snap(v, _is_triplet(p)) - v) > 1e-6:       # off the grid of its own rhythm
                v = _snap(v, _is_triplet(p))
                offgrid += 1
            v = float(np.clip(v, 0.0, top))
            if last is not None and v <= newpos[last] + 1e-6:
                # chords played apart stay apart (a 16th at least); ones played
                # together share a place. Where a run starts on the place of the
                # chord just before it (a grace note, played early, kept with
                # the run before), that one steps back a 16th if it can, so the
                # run keeps its place.
                if times[p] - times[last] > 0.04:
                    before = [newpos[q] for q in newpos if q < last]
                    back = newpos[last] - 0.25
                    if (p == run[0] and back >= 0.0 and (not before or back > max(before) + 1e-6)
                            and v >= newpos[last] - 1e-6):
                        newpos[last] = back
                    else:
                        gap = max(0.25, round((played[p] - played[last]) * 4) / 4)
                        v = min(newpos[last] + gap, top)
                v = max(v, newpos[last])
            newpos[p], last = v, p
    # chords nobody played go between their played neighbours, in proportion
    # to where they are written - not with the run before (three bars read as
    # one, squeezed back to one, piled them all on its last 32nd: Skating bar
    # 117) - and only into room the played ones leave; else with the chord
    # before
    known = sorted(newpos)
    prev = None
    for p in ps:
        if p in newpos:
            prev = newpos[p]
            continue
        a = max((k for k in known if k < p), default=None)
        b = min((k for k in known if k > p), default=None)
        tri = _is_triplet(p)                     # a 16th stays a 16th, a triplet a triplet

        def grid(v):
            return float(np.floor(v / fu + 0.5)) * fu if fu >= 0.5 else _snap(v, tri)
        # one the first matching heard (a grace note, heard with the chord after
        # it here) goes where it was played, if there is room
        own = [x["on"] for x in xs if abs(x["_b0"] - s0 - p) < 1e-4 and t0 - 0.06 <= x.get("on", -1) < t1
               and x["src"] in ("match", "octave", "pitchfix")]
        if own:
            v = grid((float(np.median(own)) - t0) / (t1 - t0) * nom)
            lo_ = newpos[a] if a is not None else -1e-9
            hi_ = newpos[b] if b is not None else top + 1e-9
            if lo_ + 1e-6 < v < hi_ - 1e-6 and (prev is None or v >= prev):
                newpos[p] = prev = v
                continue
        if a is not None and b is not None:
            v = grid(newpos[a] + (p - a) / (b - a) * (newpos[b] - newpos[a]))
            v = v if newpos[a] + 1e-6 < v < newpos[b] - 1e-6 else newpos[a]
        elif a is not None:
            v = grid(newpos[a] + (p - a) * min(1.0, max(0.0, nom - newpos[a]) / max(L - a, 1e-6)))
            v = float(np.clip(v, newpos[a], top))
        elif b is not None:
            v = grid(newpos[b] - (b - p) * min(1.0, max(0.0, newpos[b]) / max(b, 1e-6)))
            v = float(np.clip(v, 0.0, newpos[b]))
        else:
            v = float(np.clip(grid(p * nom / L), 0.0, top))   # nothing heard: shrink / stretch evenly
        v = v if prev is None else max(v, prev)
        newpos[p] = prev = v
    if ps[0] == 0:
        newpos[ps[0]] = 0.0
    return newpos, times, offgrid


def _drop_sparse_rushes(pb, pt, pw, kb, kt):
    """Points that make the curve rush (> 1.8x the surrounding tempo) on thin
    evidence (under one heard beat per written beat) are matches to the wrong
    notes - sheet bars the recording doesn't play there (an ending the
    performer vamps instead, bars after the recording stops). A dense run (a
    cadenza the sheet counts in many beats, every note heard) is real. Returns
    a keep mask, or None when nothing is dropped."""
    spb = np.diff(kt) / np.diff(kb)      # seconds per beat (knot intervals may be part beats)
    ref = np.array([np.median(spb[max(0, k - 12):k + 13]) for k in range(len(spb))])
    fast = spb < ref / 1.8
    keep = np.ones(len(pb), bool)
    k = 0
    while k < len(fast):
        if not fast[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(fast) and fast[j + 1]:
            j += 1
        a, b = kb[k], kb[j + 1]
        inside = (pb > a + 1e-6) & (pb < b - 1e-6)
        if inside.sum() < (b - a):                     # not a densely heard run
            keep &= ~inside
            # a rush at the edge of the evidence: the points past it are the
            # wrong ones (the last bars matched to notes of earlier ones; a
            # closing vamp matched to its first bars, the bars before it crammed
            # into a second: Skating 137-140). At the end that is the last 6% of
            # the piece; at the start 8 beats (a free intro is real playing:
            # Ballade's opening).
            tail, head = pb >= b - 1e-6, pb <= a + 1e-6
            near_b = max(8.0, 0.06 * (pb.max() - pb.min()))
            near_n = max(8, int(0.06 * len(pb)))
            if 0 < tail.sum() <= near_n and pb.max() - b <= near_b:
                keep &= ~tail
            if 0 < head.sum() <= 8 and a - pb.min() <= 8:
                keep &= ~head
        k = j + 1
    return keep if not keep.all() else None


def _sheet_timing(out, time_sig, log, meta=None):
    """Re-time every note at its written rhythm on a smooth tempo curve fitted
    to the heard notes (see align(timing="sheet")). Changes out in place;
    returns (tempo warp, stats) or None when too little was heard."""
    heard = [x for x in out if x["src"] in ("match", "octave", "pitchfix")]
    for x in out:
        x["played"] = x["on"]
    if len({round(x["beat"], 4) for x in heard}) < 8:
        log("sheet timing: too few notes heard; keeping the played times")
        return None
    lo = min(x["beat"] for x in out) - 1
    hi = max(x["bend"] for x in out) + 1

    def points(swing=None, skip_offbeats=False):
        pts = {}
        for x in heard:
            if x.get("nofit"):
                continue
            b = x["beat"]
            off = abs(b - np.floor(b) - 0.5) < 1e-3
            if off and skip_offbeats:
                continue
            if off and swing:
                b = np.floor(b) + swing
            pts.setdefault(round(b, 4), []).append(x["on"])
        pb = np.array(sorted(pts))
        return (pb, np.array([float(np.median(pts[b])) for b in pb]),
                np.sqrt([min(4, len(pts[b])) for b in pb]))

    # the tempo may change on the beats of the MIDI grid (bar start + whole
    # beats, the bar's end), so every note lands exactly on its written tick
    knots = None
    if meta:
        ks = [m["start"] + k for m in meta for k in range(int(np.ceil(m["len"] - 1e-6)))]
        ks.append(meta[-1]["start"] + meta[-1]["len"])
        b0, b1 = meta[0]["start"], ks[-1]
        ks += list(np.arange(b0 - 1, lo - 1, -1.0)) + list(np.arange(b1 + 1, hi + 1, 1.0))
        knots = np.array(ks, float)

    def fit(pb, pt, pw):
        kb, kt = fit_tempo(pb, pt, pw, lo, hi, knots=knots)
        for _ in range(3):
            keep = _drop_sparse_rushes(pb, pt, pw, kb, kt)
            if keep is None or keep.sum() < 8:
                break
            pb, pt, pw = pb[keep], pt[keep], pw[keep]
            kb, kt = fit_tempo(pb, pt, pw, lo, hi, knots=knots)
        return kb, kt, pb, pt

    # swing is measured against the beats (off-beat eighths left out of that
    # fit: they would bend the curve towards themselves)
    swing = None
    if not time_sig or time_sig[1] in (2, 4):
        pb, pt, pw = points(skip_offbeats=True)
        if len(pb) >= 8:
            kb, kt, _, _ = fit(pb, pt, pw)
            swing = _detect_swing(heard, Warp(kb, kt), time_sig)
    kb, kt, pb, pt = fit(*points(swing))
    tm = Warp(kb, kt)
    # notes heard far from where the sheet puts them, compared with the other
    # hand around them: the OMR misplaced them (a voice read a beat late,
    # triplets for eighths: Skating bars 8, 16, 24). A real tempo change moves
    # both hands; a misread voice moves alone. Measured against a stiff curve
    # (the fitted one bends to meet them: it rushed at 0.09 s/beat there), they
    # are left out of the fit and go where they were played, like "moved" chords.
    pb0, pt0, pw0 = points(swing)
    skb, skt = fit_tempo(pb0, pt0, pw0, lo, hi, lam=40.0, knots=knots)
    grp = {}
    for x in heard:
        if not x.get("nofit"):
            grp.setdefault((round(x["beat"], 4), x["hand"]), []).append(x)
    res_g = {}
    for (b, h), xs in grp.items():
        ts = [x["played"] for x in xs]
        if max(ts) - min(ts) <= 0.06:                      # the group agrees with itself
            res_g[(b, h)] = float(np.median(ts)) - float(np.interp(b, skb, skt))
    shifted = 0
    for (b, h), r in res_g.items():
        other = [v for (b2, h2), v in res_g.items() if h2 != h and abs(b2 - b) <= 1.5]
        if not other:
            other = [v for (b2, h2), v in res_g.items() if (b2, h2) != (b, h) and abs(b2 - b) <= 2.0]
        if not other:
            continue
        k = int(np.clip(np.searchsorted(skb, b) - 1, 0, len(skb) - 2))
        loc = float((skt[k + 1] - skt[k]) / (skb[k + 1] - skb[k]))
        n = len(grp[(b, h)])
        if abs(r - float(np.median(other))) > max(0.08, (0.4 if n >= 2 else 0.5) * loc):
            for x in grp[(b, h)]:
                x["displaced"] = x["nofit"] = True
            shifted += 1
    if shifted:
        kb, kt, pb, pt = fit(*points(swing))
        tm = Warp(kb, kt)
    # a chord the OMR put in the wrong place inside its bar ("moved") and the
    # displaced ones: their played time, on the nearest 16th / triplet of the curve
    moved = {}
    for x in out:
        if (x["src"] == "moved" or x.get("displaced")) and not x.get("repaired"):
            moved.setdefault((round(x["beat"], 4), x["hand"]), []).append(x)
    # (a displaced group whose chord-mates in the other hand stayed: those
    # unheard notes of its group go with it)
    for x in out:
        if x["src"] in ("chord", "onset", "warp") and (round(x["beat"], 4), x["hand"]) in moved:
            moved[(round(x["beat"], 4), x["hand"])].append(x)
    starts = np.array([m["start"] for m in meta], float) if meta else None

    def on_grid(b):                          # a 16th / triplet of its own bar
        if starts is None:
            return _snap(b)
        i = max(0, int(np.searchsorted(starts, b + 1e-6)) - 1)
        return float(starts[i] + _snap(b - starts[i]))

    for xs in moved.values():
        ts = [x["played"] for x in xs if x["src"] not in ("chord", "onset", "warp")]
        nb = on_grid(float(tm.inverse(np.median(ts or [x["played"] for x in xs]))))
        if abs(nb - xs[0]["beat"]) > 1.0 + 1e-6:
            # a voice the OMR slipped is a beat off at most; further, the note
            # was matched to the same pitch played elsewhere in the bar (season
            # bar 1's pickup went 2 1/3 beats early; Anomalie bar 13's E3, played
            # as Eb3 on the beat, went to an E3 of the voicing 2 1/4 beats on).
            # It keeps its written place.
            continue
        for x in xs:
            x["bend"] += nb - x["beat"]
            x["beat"] = nb

    # swing only moves the off-beat of beats that move in eighths: a beat with
    # 16ths or triplets in it keeps its written subdivision (else the 16th after
    # a swung eighth is squeezed to nothing, cute bar 7)
    busy = set()
    for x in out:
        f = x["beat"] - np.floor(x["beat"])
        if min(abs(f - 0.25), abs(f - 0.75), abs(f - 1 / 3), abs(f - 2 / 3)) < 1e-3:
            busy.add(int(np.floor(x["beat"] + 1e-6)))

    def at(b):
        f = b - np.floor(b)
        if swing and abs(f - 0.5) < 1e-3 and int(np.floor(b + 1e-6)) not in busy:
            b = np.floor(b) + swing
        return float(tm(b))

    for x in out:
        t0, t1 = at(x["beat"]), at(x["bend"])
        x["on"] = t0
        x["off"] = t0 + max(0.03, (t1 - t0) - min(0.04, 0.12 * (t1 - t0)))   # a breath before the next
    _playable(out)
    res = np.abs(np.interp(pb, kb, kt) - pt) * 1000
    stats = {"timing": "sheet", "tempo_dev_ms": round(float(np.median(res)), 1),
             "tempo_dev_p90_ms": round(float(np.percentile(res, 90)), 1),
             "swing": swing, "moved_chords": len(moved)}
    log(f"sheet timing: every note at its written rhythm on the recording's tempo curve "
        f"(heard notes within {stats['tempo_dev_ms']:.0f} ms, 90% within {stats['tempo_dev_p90_ms']:.0f} ms)"
        + (f"; swing {swing:.2f}" if swing else ""))
    return tm, stats


def _playable(out, merge=0.045, min_len=0.06):
    """Last guard on what a piano can play. The same key struck twice within
    45 ms is one note (two readings of it: both staves, a voice the OMR doubled,
    a chord moved where the note already sounds), kept once with the longer
    length; and no note is shorter than 60 ms (a grace note the OMR gave a 64th
    sounds like a click) unless the same key is struck again sooner. Changes
    out in place (drops merged notes)."""
    by = {}
    for k, x in enumerate(out):
        by.setdefault(x["pitch"], []).append(k)
    drop = set()
    for ks in by.values():
        ks.sort(key=lambda k: out[k]["on"])
        keep = []
        for k in ks:
            if keep and out[k]["on"] - out[keep[-1]]["on"] < merge:
                a = out[keep[-1]]
                a["off"] = max(a["off"], out[k]["off"])
                a["bend"] = max(a.get("bend", 0), out[k].get("bend", 0))
                if a.get("vel") is None or (out[k].get("vel") or 0) > a["vel"]:
                    a["vel"] = out[k].get("vel")
                drop.add(k)
            else:
                keep.append(k)
        for a, b in zip(keep, keep[1:]):
            xa, xb = out[a], out[b]
            xa["off"] = min(max(xa["off"], xa["on"] + min_len), xb["on"] - 0.005) if xb["on"] - 0.005 > xa["on"] else xa["off"]
        if keep:
            xl = out[keep[-1]]
            xl["off"] = max(xl["off"], xl["on"] + min_len)
    if drop:
        out[:] = [x for k, x in enumerate(out) if k not in drop]


def _snap_pedal(pedal, onsets, win=0.12):
    """The pedal's changes, put on the notes they belong to: a release a little
    before or after a note goes exactly to it (the old harmony stops as the new
    one sounds), and the re-press follows 60 ms later."""
    if not pedal or not onsets:
        return pedal
    ons = np.asarray(onsets, float)

    def near(t):
        i = np.searchsorted(ons, t)
        c = [ons[j] for j in (i - 1, i) if 0 <= j < len(ons) and abs(ons[j] - t) <= win]
        return min(c, key=lambda o: abs(o - t)) if c else None

    out = []
    for a, b in sorted(pedal):
        nb = near(b)
        b = nb - 0.005 if nb is not None else b
        if out and a - out[-1][1] < 0.15:          # a quick re-press after a release
            a = out[-1][1] + 0.06
        if b - a > 0.05:
            out.append((a, b))
    return out


def _where(meta, b):
    """{"measure", "beat"} (1-based) of a score position; measure 0 = before."""
    starts = np.array([x["start"] for x in meta], float)
    if b < starts[0] - 1e-6:
        return {"measure": 0, "beat": round(float(b - starts[0]), 3)}
    mi = int(np.clip(np.searchsorted(starts, b + 1e-6) - 1, 0, len(meta) - 1))
    return {"measure": mi + 1, "beat": round(float(b - starts[mi]) + 1, 3)}


ECHO_D = (-12, 12, 24, -24, 7, 19)   # 16', 4', 2', 32', 5 1/3', 2 2/3' (and octave-stacked synths)
ECHO_RATE = 0.15    # share of matched notes with a twin at that distance before it counts as the timbre


def _echoes(m, sb, sp, on, ap, used, e, win=0.04, win_unheard=0.12):
    """Heard notes that are the instrument's own octave/fifth doubling of a
    sheet note (at its matched time, or near its expected time e[k] when its
    own pitch wasn't heard) -> (set of transcription indices, [distances that double])."""
    if len(m) < 20:
        return set(), []
    sheet_at = {}
    for k in range(len(sb)):
        sheet_at.setdefault(round(float(sb[k]), 4), set()).add(int(sp[k]))
    by_p = {}
    for l in np.argsort(on, kind="stable"):
        by_p.setdefault(int(ap[l]), []).append(int(l))
    times = {p: on[ls] for p, ls in by_p.items()}

    def twins(p, t, w):
        if p not in by_p:
            return []
        ts = times[p]
        i0, i1 = np.searchsorted(ts, t - w), np.searchsorted(ts, t + w, side="right")
        return by_p[p][i0:i1]

    doubled = []
    for d in ECHO_D:
        n = sum(1 for k, l in m.items()
                if int(sp[k]) + d not in sheet_at[round(float(sb[k]), 4)] and twins(int(ap[l]) + d, on[l], win))
        if n >= ECHO_RATE * len(m):
            doubled.append(d)
    echo = set()
    for k in range(len(sb)):
        t, w = (on[m[k]], win) if k in m else (e[k], win_unheard)
        for d in doubled:
            if int(sp[k]) + d not in sheet_at[round(float(sb[k]), 4)]:   # a written note there is its own
                echo.update(x for x in twins(int(sp[k]) + d, t, w) if x not in used)
    return echo, doubled


def _sounding(rolls, p, t, win=0.15, fps=100, th=0.3):
    """Does the listener hear pitch p sounding within [t - 30 ms, t + win]?
    Organs with a 16' stop, octave-doubled synths and bright patches make the
    listener hear a note an octave (or a fifth) away from the key played as
    well as - or louder than - the key itself; a sheet note whose own pitch
    is sounding there is not a misread, whatever else is heard."""
    if not rolls or "frame" not in rolls or not 21 <= p <= 108:
        return False
    R = rolls["frame"]
    a, b = max(0, int((t - 0.03) * fps)), min(len(R), int((t + win) * fps) + 1)
    return b > a and float(R[a:b, p - 21].max()) >= th


def _onset_peak(rolls, p, t, placed, win, fps=100, th=0.05):
    """Time of the strongest onset activation of pitch p within +-win of t,
    ignoring onsets already used by another note of that pitch."""
    if not rolls or "onset" not in rolls or not 21 <= p <= 108:
        return None
    R = rolls["onset"]
    a, b = max(0, int((t - win) * fps)), min(len(R), int((t + win) * fps) + 1)
    if b <= a:
        return None
    seg = R[a:b, p - 21].astype(float)
    for x in placed:
        f = int(round(x * fps)) - a
        seg[max(0, f - 5):max(0, f + 6)] = 0
    f = int(np.argmax(seg))
    return (a + f) / fps if seg[f] >= th else None


# ---------------------------------------------------------------- tempo map
def build_grid(meta, warp, t_end, time_sig=None, exact=False):
    """MIDI beat grid: one point per score beat (plus lead-in / tail / inserted
    beats where the audio has time the sheet doesn't), times from the warp.
    A bar whose OMR length disagrees with how long it lasts in the audio
    (wrong voice durations) becomes k regular bars; k > 1 only when the OMR
    length says so too (a missed barline), so a long cadenza bar stays one bar.
    Time the sheet doesn't have stays inside its bar (one MIDI bar per sheet
    bar, plus lead-in and tail). A beat far shorter than the rest of its bar
    (an OMR beat-position slip in the warp, not the performer) is evened out
    inside the bar, so downbeats stay where the audio put them; a degenerate
    downbeat borrows from the neighbouring beats. Returns times, ticks,
    tempos and time signatures; times are re-derived from the integer
    set_tempo values, so time <-> tick conversion is exact.

    exact=True (sheet timing: the warp is already the smooth tempo curve the
    notes were placed on): every grid beat is the warp at that beat, nothing
    evened out or inserted, so every note lands on its written tick."""
    den = time_sig[1] if time_sig else 4
    L = _mode_len(meta)
    bounds = np.array([x["start"] for x in meta] + [meta[-1]["start"] + meta[-1]["len"]])
    TB = np.asarray(warp(bounds), float)
    dm = np.diff(TB)
    Ls = np.array([x.get("nominal") or L for x in meta], float)  # each section's meter
    lens = np.array([x["len"] for x in meta], float)
    reg = np.abs(lens - Ls) < 1e-3
    spq_bar = dm / lens  # seconds per quarter of each bar
    T, q, mlen, starts = [], [], [], []
    for i, x in enumerate(meta):
        starts.append(len(T))
        Li = float(Ls[i])
        near = spq_bar[max(0, i - 6):i + 7][reg[max(0, i - 6):i + 7]]
        bar = Li * float(np.median(near if len(near) else spq_bar[reg] if reg.any() else spq_bar))
        k = 0
        if not reg[i] and Li.is_integer() and bar > 0:
            ra, ro = dm[i] / bar, x["len"] / Li  # length in bars: audio vs OMR
            kk = max(1, int(round(ra)))
            if kk > 1 and abs(ra - kk) <= 0.3 and abs(ro - kk) <= 0.5:
                k = kk  # k bars on both counts: the OMR missed a barline
            elif abs(ra - 1) + 0.05 < abs(ra - ro) or _sig(x["len"], den, exact=True) is None:
                k = 1   # one bar with wrong voice durations (a cadenza bar too), or
                # a length no time signature can hold (4 1/6): bar lines would drift
        if k and exact:   # bar lines for the missed barline, beats from the curve
            bs = x["start"] + np.arange(int(np.ceil(x["len"] - 1e-6)))
            T += list(np.asarray(warp(bs), float))
            q += list(np.diff(np.append(bs, x["start"] + x["len"])))
            mlen += [Li] * k if abs(k * Li - x["len"]) < 1e-6 else [x["len"]]
        elif k:
            nb = int(k * Li)
            T += list(TB[i] + dm[i] * np.arange(nb) / nb)
            q += [1.0] * nb
            mlen += [Li] * k
        else:
            bs = x["start"] + np.arange(int(np.ceil(x["len"] - 1e-6)))
            T += list(np.asarray(warp(bs), float))
            q += list(np.diff(np.append(bs, x["start"] + x["len"])))
            mlen.append(x["len"])
    T, q = np.array(T + [TB[-1]]), np.array(q)
    # lead-in: anything before 0 is squeezed into [0, T[k]]
    if T[0] < 0.02:
        k = int(np.argmax(T > 0.05 * (np.arange(len(T)) + 1)))
        T[:k + 1] = np.linspace(0, T[k], k + 1)
    for k in range(1, len(T)):
        T[k] = max(T[k], T[k - 1] + (0.002 if exact else 0.02) * q[k - 1])
    for a, b in zip(starts, starts[1:] + [len(q)]):
        if not exact:
            _even_out(T, q, a, b)
    spq = np.diff(T) / q  # a degenerate downbeat: borrow from the neighbour beats too
    for i in ([] if exact else np.where(spq < 0.5 * np.array([np.median(spq[max(0, k - 8):k + 9])
                                                              for k in range(len(spq))]))[0]):
        a, b = max(0, i - 4), min(len(q), i + 5)
        _even_out(T, q, a, b, float(np.median(np.diff(T[max(0, i - 8):i + 10]) / q[max(0, i - 8):i + 9])))
    # where the warp itself collapsed (a badly read stretch: whole bars in a few
    # ms, 2467 BPM in the Ballade's coda), spread the beats over a wider window
    # (time first from the stretched beats nearby, where the warp put it)
    med0 = float(np.median(np.diff(T) / q))
    floor = 0.45 * med0
    for donor in (() if exact else (1.5 * med0, 2 * floor)):
        for i in range(len(q)):
            for h in (4, 8, 16, 32, 64, 128, 256):
                if (T[i + 1] - T[i]) / q[i] >= 0.99 * floor:
                    break
                a, b = max(0, i - h), min(len(q), i + h + 1)
                _even_out(T, q, a, b, donor, floor)
    spq = np.diff(T) / q  # seconds per quarter
    med = np.array([np.median(spq[max(0, k - 8):k + 9]) for k in range(len(spq))])
    ivs, bars = [], []  # (seconds, ticks) per MIDI beat; bar lengths in quarters
    lead_bars = 0       # MIDI bars before sheet bar 1 (song.json "first_bar" = 1 - this)
    lead = T[0]
    if lead > 0:
        d0 = float(np.clip(med[0], 0.15, DMAX))
        n0 = max(1, int(round(lead / d0)), int(np.ceil(lead / DMAX)))
        L0 = meta[0]["len"]
        full = int(n0 // L0)
        ivs += [(lead / n0, TPB)] * n0
        bars += [(x, 0.0) for x in ([n0 - full * L0] if n0 - full * L0 else []) + [L0] * full]
        lead_bars = len(bars)
    # score bars; an interval much longer than the local beat is time the
    # sheet doesn't have (repeat, fermata, ad lib): it gets extra beats
    k = 0
    for ml in mlen:
        qq, add = 0.0, 0.0
        while k < len(q) and qq + 1e-6 < ml:
            d = T[k + 1] - T[k]
            n = 1
            if not exact and d / q[k] > max(2.5 * med[k], DMAX):
                n = max(int(np.ceil(d / (q[k] * DMAX))), int(round(d / (q[k] * med[k]))))
            ivs += [(d / n, int(round(TPB * q[k])))] * n
            qq += q[k]
            add += (n - 1) * q[k]
            k += 1
        bars.append((ml, add))
    # tail: keep the last tempo until every event has ended (a final chord
    # held past the last barline lengthens the last bar, like a fermata)
    t_last = sum(d for d, _ in ivs)  # (the lead-in is in ivs)
    d_last = float(np.clip(spq[-1], 0.15, DMAX))
    extra = 0
    while t_last < t_end - 0.01:
        ivs.append((d_last, TPB))
        t_last += d_last
        extra += 1
    bars[-1] = (bars[-1][0], bars[-1][1] + extra)
    # inserted time stays inside its bar: MIDI bar n is sheet bar n (+ lead-in)
    split = [ml + add for ml, add in bars]
    # integer tempos and exact times
    ticks, times, tempos = [0], [0.0], []
    for d, tk in ivs:
        tempo = max(1, int(round(d * 1e6 * TPB / tk)))
        tempos.append(tempo)
        ticks.append(ticks[-1] + tk)
        times.append(times[-1] + tempo * tk / TPB / 1e6)
    sigs, tick, last = [], 0, None
    for qq in split:
        sig = _sig(qq, den)
        if sig != last:
            sigs.append((tick, sig))
            last = sig
        tick += int(round(qq * TPB))
    return {"times": np.array(times), "ticks": np.array(ticks), "tempos": tempos, "sigs": sigs,
            "lead_bars": lead_bars}


def _even_out(T, q, a, b, ref=None, lo=None):
    """Beats a..b-1 (times T[a..b], T[a] and T[b] stay): lift beats shorter than
    lo (default: half of ref, default ref: their median), taking the time from
    the beats longer than ref (in place)."""
    if b - a < 2:
        return
    qq = q[a:b]
    s = np.diff(T[a:b + 1]) / qq
    ref = float(np.median(s)) if ref is None else ref
    lo = 0.6 * ref if lo is None else lo
    short = s < lo
    ex = np.maximum(0.0, s - ref) * qq
    need = float(((lo - s[short]) * qq[short]).sum())
    if need <= 1e-9 or ex.sum() <= 1e-9:
        return
    take = min(need, float(ex.sum()))
    s = s.copy()
    s[short] += (lo - s[short]) * (take / need)
    s -= ex / qq * (take / ex.sum())
    T[a + 1:b] = T[a] + np.cumsum(s * qq)[:-1]


def _mode_len(meta):
    vals, cnt = np.unique([round(x["len"], 3) for x in meta], return_counts=True)
    return float(vals[np.argmax(cnt)])


def _sig(quarters, den, exact=False):
    for d in (den, 4, 8, 16):
        num = quarters * d / 4
        if abs(num - round(num)) < 1e-6 and round(num) >= 1:
            return int(round(num)), d
    return None if exact else (max(1, int(round(quarters))), 4)


def time_to_tick(grid, t):
    T, K = grid["times"], grid["ticks"]
    t = np.asarray(t, float)
    k = np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 2)
    return np.round(K[k] + (t - T[k]) / (T[k + 1] - T[k]) * (K[k + 1] - K[k])).astype(np.int64)


def tick_to_time(grid, tick):
    T, K = grid["times"], grid["ticks"]
    tick = np.asarray(tick, float)
    k = np.clip(np.searchsorted(K, tick, side="right") - 1, 0, len(K) - 2)
    return T[k] + (tick - K[k]) / (K[k + 1] - K[k]) * (T[k + 1] - T[k])


# ---------------------------------------------------------------- writing
def write_midi(res, path, meta, time_sig=None, program=0):
    """Expressive MIDI: tempo map (one set_tempo per beat), notes at their
    real times, velocities, CC64 on both hands. Returns the grid."""
    notes, pedal = res["notes"], res["pedal"]
    t_end = max([x["off"] for x in notes] + [b for _, b in pedal] + [0.0])
    grid = build_grid(meta, res["warp"], t_end, time_sig,
                      exact=(res.get("stats") or {}).get("timing") == "sheet")
    mf = mido.MidiFile(ticks_per_beat=TPB)
    t0 = mido.MidiTrack()
    mf.tracks.append(t0)
    ev = [(0, 0, mido.MetaMessage("track_name", name="Tempo"))]
    ev += [(tk, 1, mido.MetaMessage("time_signature", numerator=a, denominator=b))
           for tk, (a, b) in grid["sigs"]]
    ev += [(int(tk), 2, mido.MetaMessage("set_tempo", tempo=tp))
           for tk, tp in zip(grid["ticks"][:-1], grid["tempos"])]
    _append(t0, ev)
    ped = [(int(a), int(b)) for a, b in zip(time_to_tick(grid, [p[0] for p in pedal]),
                                            time_to_tick(grid, [p[1] for p in pedal]))]
    for ch, (hand, name) in enumerate((("R", "Right Hand"), ("L", "Left Hand"))):
        tr = mido.MidiTrack()
        mf.tracks.append(tr)
        ev = [(0, 0, mido.MetaMessage("track_name", name=name)),
              (0, 1, mido.Message("program_change", program=program, channel=ch))]
        for a, b in ped:
            if b > a:
                ev += [(a, 3, mido.Message("control_change", control=64, value=127, channel=ch)),
                       (b, 2, mido.Message("control_change", control=64, value=0, channel=ch))]
        mine = [x for x in notes if x["hand"] == hand]
        ons = time_to_tick(grid, [x["on"] for x in mine])
        offs = time_to_tick(grid, [x["off"] for x in mine])
        for p, items in _by_pitch(mine, ons, offs).items():
            for a, b, v in items:
                ev += [(a, 4, mido.Message("note_on", note=p, velocity=v, channel=ch)),
                       (b, 1, mido.Message("note_off", note=p, velocity=0, channel=ch))]
        _append(tr, ev)
    mf.save(path)
    return grid


def _by_pitch(notes, ons, offs):
    """Per pitch: drop same-tick duplicates (keep louder), cut a note where the
    next strike of that key begins, never shorter than one tick."""
    d = {}
    for x, a, b in zip(notes, ons, offs):
        d.setdefault(int(np.clip(x["pitch"], 0, 127)), []).append(
            [int(a), int(b), int(np.clip(x["vel"], 1, 127))])
    out = {}
    for p, items in d.items():
        items.sort()
        keep = []
        for it in items:
            if keep and it[0] == keep[-1][0]:
                keep[-1] = [it[0], max(it[1], keep[-1][1]), max(it[2], keep[-1][2])]
            else:
                keep.append(it)
        for i, it in enumerate(keep):
            nxt = keep[i + 1][0] if i + 1 < len(keep) else None
            end = it[1] if nxt is None else min(it[1], nxt)
            it[1] = max(end, it[0] + 1)
        out[p] = [tuple(x) for x in keep]
    return out


def _append(track, ev):
    ev.sort(key=lambda e: (e[0], e[1]))
    last = 0
    for tick, _, msg in ev:
        track.append(msg.copy(time=int(tick - last)))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=0))


# ---------------------------------------------------------------- metrics
def midi_notes(path):
    """[(onset s, offset s, pitch, velocity, channel)] from a MIDI file."""
    mf = mido.MidiFile(path)
    t, act, out = 0.0, {}, []
    for msg in mf:  # merged tracks, msg.time in seconds through the tempo map
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            act.setdefault((msg.channel, msg.note), []).append((t, msg.velocity))
        elif msg.type in ("note_off", "note_on"):
            q = act.get((msg.channel, msg.note))
            if q:
                a, v = q.pop(0)
                out.append((a, t, msg.note, v, msg.channel))
    return sorted(out)


def placement_error(notes, back):
    """Largest |written onset - aligned onset| (s), per hand channel + pitch."""
    by = {}
    for a, _, p, _, ch in back:
        by.setdefault((ch, p), []).append(a)
    by = {k: np.array(sorted(v)) for k, v in by.items()}
    worst = 0.0
    for x in notes:
        arr = by.get((0 if x["hand"] == "R" else 1, x["pitch"]))
        if arr is None:
            return float("inf")
        worst = max(worst, float(np.min(np.abs(arr - x["on"]))))
    return worst


def onset_f1(est, ref, tol=0.05):
    """Onset-only note F1 (same pitch, |dt| <= tol). est/ref: [(onset, pitch)]."""
    by = {}
    for t, p in ref:
        by.setdefault(p, [[], []])[1].append(t)
    for t, p in est:
        by.setdefault(p, [[], []])[0].append(t)
    hit, errs = 0, []
    for e, r in by.values():
        e, r = sorted(e), sorted(r)
        i = j = 0
        while i < len(e) and j < len(r):
            if abs(e[i] - r[j]) <= tol:
                errs.append(abs(e[i] - r[j]))
                hit, i, j = hit + 1, i + 1, j + 1
            elif e[i] < r[j]:
                i += 1
            else:
                j += 1
    pr = hit / max(1, len(est))
    rc = hit / max(1, len(ref))
    f1 = 2 * pr * rc / max(1e-9, pr + rc)
    return {"f1": round(f1, 4), "precision": round(pr, 4), "recall": round(rc, 4),
            "median_abs_err_ms": round(float(np.median(errs)) * 1000, 2) if errs else None,
            "p95_abs_err_ms": round(float(np.percentile(errs, 95)) * 1000, 2) if errs else None}
