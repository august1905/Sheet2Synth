"""Score a reading of one system against its ground truth.

truth_measures(gt)        -> the structure sheet2synth.score.read_chunk returns
                             (measures with per-staff "events" (onset, dur,
                             [midi], grace) and "len"), ties joined the way
                             music21's stripTies joins them, chords as one event
compare(pred, truth)      -> counts for note P/R/F1 and bar metrics
summarize(list of counts) -> aggregated metrics

Notes are compared as (pitch, onset in bar) and (pitch, onset, duration),
with and without the staff; grace notes separately. Bars of the reading
are aligned to the truth bars by dynamic programming (a missed or split
barline costs one gap), so one extra bar doesn't zero everything after it.
"""
from collections import defaultdict
from fractions import Fraction as F

TOL = 0.02     # quarter notes


def _f(x):
    return float(F(x))


def truth_measures(gt, include_hidden=False):
    notes = [n for n in gt["notes"] if include_hidden or n.get("head") is not None]
    by_layer = defaultdict(list)
    for n in notes:
        by_layer[(n["layer_staff"], n["layer"])].append(n)
    midx = {m["index"]: k for k, m in enumerate(gt["measures"])}
    # join tie chains inside this system (matchByPitch, like stripTies)
    absorbed, extra = set(), defaultdict(F)
    mstart, t = {}, F(0)
    for m in gt["measures"]:
        mstart[m["index"]] = t
        t += F(m["len"])
    for key, lst in by_layer.items():
        lst.sort(key=lambda n: (mstart.get(n["measure"], 0) + F(n["onset"]), n["grace"] is not None))
        for i, n in enumerate(lst):
            if not n.get("tie_start") or n["grace"] or n["id"] in absorbed:
                continue
            cur, total = n, F(n["dur"])
            while cur.get("tie_start"):
                end = mstart.get(cur["measure"], 0) + F(cur["onset"]) + F(cur["dur"])
                nxt = None
                for m2 in lst:
                    if m2["id"] in absorbed or m2 is cur or m2["grace"]:
                        continue
                    if m2.get("tie_stop") and m2["midi"] == cur["midi"] and \
                            mstart.get(m2["measure"], 0) + F(m2["onset"]) == end:
                        nxt = m2
                        break
                if nxt is None:
                    break
                absorbed.add(nxt["id"])
                total += F(nxt["dur"])
                cur = nxt
            extra[n["id"]] = total
    n_st = gt["layout"]["n_staves"]
    out = []
    for m in gt["measures"]:
        rows = []
        for s in range(n_st):
            ev = defaultdict(list)
            for n in notes:
                if n["measure"] != m["index"] or n["staff"] != s or n["id"] in absorbed:
                    continue
                dur = extra.get(n["id"], F(n["dur"]))
                g = bool(n["grace"])
                ev[(n["layer_staff"], n["layer"], F(n["onset"]), dur, g)].append(n["midi"])
            events = [(float(k[2]), float(k[3]), sorted(v), k[4]) for k, v in sorted(ev.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1]))]
            has_rest = any(r["measure"] == m["index"] and r["staff"] == s for r in gt["rests"])
            rows.append({"events": events, "chords": [], "len": _f(m["len"]),
                         "has_content": bool(events) or has_rest,
                         "rep_start": m["rep_start"], "rep_end": m["rep_end"], "ending": m["ending"]})
        out.append({"staves": rows, "len": _f(m["len"]), "rep_start": m["rep_start"], "rep_end": m["rep_end"],
                    "ending": m["ending"], "chords": [], "bars": m.get("bars", 1), "index": m["index"]})
    clefs = {}
    return {"measures": out, "fifths": gt["measures"][0]["key"] if gt["measures"] else None,
            "time": None, "clefs_first": [], "clefs_last": [], "bpm": None}


def _notes(meas, grace):
    """[(staff, pitch, onset, dur)] of a measure."""
    out = []
    for s, row in enumerate(meas["staves"]):
        if not row:
            continue
        for on, du, ps, g in row["events"]:
            if bool(g) != grace:
                continue
            for p in ps:
                out.append((s, int(p), float(on), float(du)))
    return out


def _match(tr, pr, use_dur, use_staff):
    used = [False] * len(pr)
    tp = 0
    for (s, p, o, d) in tr:
        for j, (s2, p2, o2, d2) in enumerate(pr):
            if used[j] or p2 != p or abs(o2 - o) > TOL:
                continue
            if use_dur and abs(d2 - d) > TOL:
                continue
            if use_staff and s2 != s:
                continue
            used[j] = True
            tp += 1
            break
    return tp


def _sim(tm, pm):
    a, b = _notes(tm, False), _notes(pm, False)
    if not a and not b:
        return 1.0 if abs(tm["len"] - pm["len"]) < TOL else 0.5
    tp = _match(a, b, False, False)
    return 2 * tp / max(1, len(a) + len(b))


def align(truth, pred, gap=0.4):
    """Needleman-Wunsch over bars: list of (ti or None, pi or None)."""
    T, P = truth["measures"], pred["measures"] if pred else []
    n, m = len(T), len(P)
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0], B[i][0] = D[i - 1][0] - gap, (i - 1, 0)
    for j in range(1, m + 1):
        D[0][j], B[0][j] = D[0][j - 1] - gap, (0, j - 1)
    sims = [[_sim(T[i], P[j]) for j in range(m)] for i in range(n)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = [(D[i - 1][j - 1] + sims[i - 1][j - 1], (i - 1, j - 1)),
                 (D[i - 1][j] - gap, (i - 1, j)), (D[i][j - 1] - gap, (i, j - 1))]
            D[i][j], B[i][j] = max(c, key=lambda x: x[0])
    out, i, j = [], n, m
    while i > 0 or j > 0:
        pi, pj = B[i][j]
        out.append((i - 1 if pi == i - 1 and i > 0 else None, j - 1 if pj == j - 1 and j > 0 else None))
        i, j = pi, pj
    return out[::-1]


def compare(pred, truth):
    """Counts (sum them over systems with summarize)."""
    c = defaultdict(float)
    T = truth["measures"]
    P = pred["measures"] if pred else []
    c["systems"] = 1
    c["bars_truth"] = len(T)
    c["bars_pred"] = len(P)
    c["bar_count_diff"] = len(P) - len(T)
    c["bar_count_ok"] = int(len(P) == len(T))
    c["read_failed"] = int(not P)
    pairs = align(truth, pred) if P else [(i, None) for i in range(len(T))]
    for ti, pi in pairs:
        tm = T[ti] if ti is not None else None
        pm = P[pi] if pi is not None else None
        for grace in (False, True):
            a = _notes(tm, grace) if tm else []
            b = _notes(pm, grace) if pm else []
            pre = "grace_" if grace else ""
            c[pre + "n_truth"] += len(a)
            c[pre + "n_pred"] += len(b)
            if a and b:
                c[pre + "tp_po"] += _match(a, b, False, False)
                if not grace:
                    c["tp_pod"] += _match(a, b, True, False)
                    c["tp_pos"] += _match(a, b, False, True)
                    c["tp_pods"] += _match(a, b, True, True)
        if tm is not None:
            ok_len = pm is not None and abs(pm["len"] - tm["len"]) < TOL
            c["bar_len_ok"] += int(ok_len)
            if pm is not None:
                a, b = _notes(tm, False), _notes(pm, False)
                exact = len(a) == len(b) and _match(a, b, True, True) == len(a)
                c["bar_exact"] += int(exact)
    return dict(c)


def _prf(tp, n_pred, n_truth):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_truth if n_truth else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def summarize(counts):
    s = defaultdict(float)
    for c in counts:
        for k, v in c.items():
            if k != "bar_count_diff":
                s[k] += v
        s["abs_bar_count_diff"] += abs(c.get("bar_count_diff", 0))
    out = {"systems": int(s["systems"]), "bars": int(s["bars_truth"]), "notes": int(s["n_truth"])}
    for name, tp in (("pitch_onset", "tp_po"), ("pitch_onset_dur", "tp_pod"), ("pitch_onset_staff", "tp_pos"),
                     ("pitch_onset_dur_staff", "tp_pods")):
        p, r, f = _prf(s[tp], s["n_pred"], s["n_truth"])
        out[name] = {"P": p, "R": r, "F1": f}
    p, r, f = _prf(s["grace_tp_po"], s["grace_n_pred"], s["grace_n_truth"])
    out["grace_pitch_onset"] = {"P": p, "R": r, "F1": f, "n": int(s["grace_n_truth"])}
    bt = max(1, s["bars_truth"])
    out["exact_bar_rate"] = round(s["bar_exact"] / bt, 4)
    out["bar_len_ok_rate"] = round(s["bar_len_ok"] / bt, 4)
    out["bar_count_ok_rate"] = round(s["bar_count_ok"] / max(1, s["systems"]), 4)
    out["mean_abs_bar_count_diff"] = round(s["abs_bar_count_diff"] / max(1, s["systems"]), 3)
    out["read_failed"] = int(s["read_failed"])
    return out
