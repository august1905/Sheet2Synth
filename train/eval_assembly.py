"""Evaluate the homemade reader's assembly (sheet2synth.reader: staff geometry,
assemble, rhythm solver, MusicXML writer) on agent A's held-out samples.
Run with the APP's Python from the repo root:

    python train/eval_assembly.py                              # val: perfect + noisy (+ net if a checkpoint exists)
    python train/eval_assembly.py --split bench --modes perfect,net
    python train/eval_assembly.py --split val --limit 300 --ctx chain --workers 3
    python train/eval_assembly.py --split val --only 000123,000456 -v   # print failing bars

Modes (what the assembly is fed):
  perfect   every truth object (score 1) and the truth masks, on the sample's
            image. On the bench that image is the degraded one (geometry is
            unchanged, so the truth stays valid while the assembly's pixel
            checks -- band cuts, stem/beam stacks, staff blanks -- see the noise).
  noisy     the perfect detections through detections.degrade (glyphs dropped,
            jittered, confused, duplicated; false positives; damaged masks) at
            each --noise level.
  net       the app's path: staff.find_staves + net.infer + assemble, with
            --ckpt or else sheet2synth.reader.model_path().
Context:
  iso       each system read on its own (no carried time/key), like
            bench_audiveris.py reads Audiveris (pass 1).
  chain     the systems of one piece read in order with the state carried
            from OUR previous system, as the app does. A piece whose first
            available system is not its first gets the truth's time and key.

Scoring is train/scoring.py on the MusicXML read back through
sheet2synth.score.read_chunk, exactly as bench_audiveris.py scores
Audiveris. Also reported:
  * exact bars on bars without band artifacts: bars with a note the
    canonical band cut away or moved to the wrong staff (band_shift), or a
    clipped/split notehead, rest, accidental, flag, dot, clef or tuplet
    number. Those are faults of the chunk layout, which no reader can undo.
  * timing per system (assembly; net mode also staff + net)
  * a side-by-side with DATA/bench/audiveris_results.json on the same bench
    images (bench split).
Writes DATA/assembly_eval/<split>_<mode>_<ctx>.json (summary, per-image
counts, failing bars) and DATA/assembly_eval/xml/... (our MusicXML).
"""
import argparse
import collections
import json
import os
import random
import sys
import time
import traceback
import zlib
from fractions import Fraction
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import scoring  # noqa: E402

DATA = r"C:\Users\augus\s2s_data\reader"
OUT = os.path.join(DATA, "assembly_eval")
ARTIFACT_PREFIX = ("notehead", "rest_", "acc_", "flag_", "dot_augmentation", "clef_", "tuplet_", "grace_slash")

# per worker process
_W = {}


# ----------------------------------------------------------------------------- truth helpers
def _meter_num(count):
    s = str(count)
    try:
        return sum(int(p) for p in s.split("+"))
    except ValueError:
        return None


def truth_state(gt):
    """The state the app would carry into this system had the previous one
    been read right: time and key in effect at its start."""
    if not gt["measures"]:
        return {}
    m0 = gt["measures"][0]
    st = {"fifths": m0.get("key"), "seen": True}
    meter = m0.get("meter") or []
    if len(meter) >= 2 and meter[0] is not None:
        num = _meter_num(meter[0])
        if num:
            st["time"] = [num, int(meter[1])]
            if len(meter) > 2 and meter[2] in ("common", "cut"):
                st["time_symbol"] = meter[2]
    # a meter no bar of the system agrees with (a score with no time
    # signature gets 4/4 by default in the truth): none is in force
    lens = [m.get("len") for m in gt["measures"] if m.get("len") is not None]
    if "time" in st and len(lens) >= 2:
        nom = Fraction(st["time"][0] * 4, st["time"][1])
        if all(Fraction(str(L)) != nom for L in lens):
            st.pop("time", None)
            st.pop("time_symbol", None)
    return st


def band_edges(gt):
    """Rows of the chunk where a band of the canonical layout starts or ends
    (music crossing them was cut or moved)."""
    cut = (gt.get("layout") or {}).get("cut") or {}
    H = gt["size"][0] if gt.get("size") else None
    rows = set()
    for b in cut.get("bands") or []:
        src0, src1, dst0 = b[0], b[1], b[2]
        for y in (dst0, dst0 + (src1 - src0)):
            if 1 < y < (H or 1e9) - 2:
                rows.add(float(y))
    return sorted(rows)


def artifact_bars(gt):
    """Indices of truth measures touched by the band layout: a note cut away
    or moved, a clipped symbol, or a stem / beam that runs into a band edge."""
    bad = set()
    for n in gt["notes"]:
        if n.get("band_shift") or n.get("head") is None:
            bad.add(n["measure"])
    ms = gt["measures"]

    def bar_at(x):
        for m in ms:
            if m.get("x0") is not None and m["x0"] - 2 <= x <= m["x1"] + 2:
                return m["index"]
        return None

    edges = band_edges(gt)
    if edges:
        def touches(y):
            return any(abs(y - e) <= 2.5 for e in edges)
        for st in gt.get("stems") or []:
            if touches(st["y0"]) or touches(st["y1"]):
                k = bar_at(st["x"])
                if k is not None:
                    bad.add(k)
        for b in gt.get("beams") or []:
            ys = [p[1] for p in b["poly"]]
            if touches(min(ys)) or touches(max(ys)):
                for x in (min(p[0] for p in b["poly"]), max(p[0] for p in b["poly"])):
                    k = bar_at(x)
                    if k is not None:
                        bad.add(k)
    for o in gt["objects"]:
        if o.get("foreign") or not (o.get("clipped") or o.get("split")):
            continue
        if not o["name"].startswith(ARTIFACT_PREFIX):
            continue
        cx = o["c"][0]
        for m in ms:
            if m.get("x0") is not None and m["x0"] - 2 <= cx <= m["x1"] + 2:
                bad.add(m["index"])
    return bad


def key_truth_suspect(gt):
    """The truth sounds sharps/flats that nothing in the image writes: no key
    signature drawn and no accidental before the note in its bar (a corpus
    piece whose key was lost when rendering). Such systems cannot be read
    right from the image; they are reported apart."""
    if gt.get("keysigs"):
        return False
    bad = 0
    seen = {}
    for n in sorted(gt["notes"], key=lambda n: (n["measure"], n["head"][0] if n.get("head") else 0)):
        k = (n["measure"], n["staff"], n.get("pname"), n.get("oct"))
        if n.get("accid"):
            seen[k] = n["accid"]
            continue
        if n.get("tie_stop") or n.get("grace"):
            continue
        g = n.get("accid_ges")
        if g and g != "n" and k not in seen:
            bad += 1
    return bad >= 2


def bar_detail(truth, pred, art, limit=8):
    """Per truth bar: exact?, artifact?, and the differing notes of failures."""
    out = []
    P = pred["measures"] if pred else []
    pairs = scoring.align(truth, pred) if P else [(i, None) for i in range(len(truth["measures"]))]
    for ti, pi in pairs:
        if ti is None:
            out.append({"t": None, "p": pi, "exact": False, "art": False, "extra_bar": True})
            continue
        tm = truth["measures"][ti]
        pm = P[pi] if pi is not None else None
        a = sorted(scoring._notes(tm, False))
        b = sorted(scoring._notes(pm, False)) if pm else []
        exact = pm is not None and len(a) == len(b) and scoring._match(a, b, True, True) == len(a)
        rec = {"t": ti, "p": pi, "exact": exact, "art": tm["index"] in art}
        if not exact:
            sa, sb = collections.Counter(a), collections.Counter(b)
            rec["len"] = [tm["len"], pm["len"] if pm else None]
            rec["truth_only"] = sorted((sa - sb).elements())[:limit]
            rec["ours_only"] = sorted((sb - sa).elements())[:limit]
        out.append(rec)
    return out


def read_chunk_tied(path, n_staves):
    """score.read_chunk with ties joined note to note: a note continues the
    open tie of its own pitch on its staff only when it carries a tie stop.
    (read_chunk used music21's stripTies, which flattens a staff's voices and
    joins by adjacency: a tied note followed by the same pitch in another
    voice swallows it, and two voices tied at once chain into one note.)
    score.read_chunk now joins note to note too (score.staff_events), so the
    two readings agree; this one is kept to compare older runs."""
    from music21 import stream, harmony, chord as m21chord
    from sheet2synth import score
    sc = score._parse(path)
    staves = score._staff_streams(sc, n_staves)
    per_staff = []
    for st in staves:
        if st is None:
            per_staff.append([])
            continue
        ms = []
        open_ = {}
        for m in st.getElementsByClass(stream.Measure):
            ev = []
            for n in m.recurse().notes:
                if isinstance(n, harmony.ChordSymbol):
                    continue
                off = float(n.getOffsetInHierarchy(m))
                ql = float(n.quarterLength)
                grace = n.duration.isGrace
                members = list(n.notes) if isinstance(n, m21chord.Chord) else [n]
                for p in members:
                    tie = p.tie if p.tie is not None else (None if isinstance(n, m21chord.Chord) else n.tie)
                    if isinstance(n, m21chord.Chord) and tie is None and n.tie is not None and len(members) == 1:
                        tie = n.tie
                    k = p.pitch.midi
                    if tie is not None and tie.type in ("stop", "continue") and k in open_ and not grace:
                        open_[k][1] += ql
                        if tie.type == "stop":
                            del open_[k]
                        continue
                    rec = [off, ql, [k], grace]
                    ev.append(rec)
                    if tie is not None and tie.type in ("start", "continue") and not grace:
                        open_[k] = rec
            ms.append({"events": ev, "len": float(m.highestTime),
                       "has_content": bool(ev) or bool(list(m.recurse().notesAndRests))})
        per_staff.append(ms)
    measures = []
    n_meas = max((len(x) for x in per_staff), default=0)
    for i in range(n_meas):
        row = [x[i] if i < len(x) else None for x in per_staff]
        if not any(r and r["has_content"] for r in row):
            continue
        for r in row:
            if r:
                r["events"] = [tuple(e[:2]) + (e[2], e[3]) for e in r["events"]]
        measures.append({"staves": row, "len": max(r["len"] for r in row if r), "rep_start": False,
                         "rep_end": False, "ending": 0, "chords": []})
    return {"measures": measures} if measures else None


# ----------------------------------------------------------------------------- pitch calibration
CALIB_FIELDS = ("conf", "pconf", "head", "ev", "frac", "src", "acc", "out", "small", "ottava", "bar", "clef", "onset_staff", "spatial")


def calib_notes(res, gt):
    """Per (non-grace) note of the reading: its confidences and features, and
    whether its pitch is right. Two matchings to the truth:
      onset_staff  the truth bar (by x overlap), onset and staff: notes of
                   the right pitch pair first, the rest pair up as a wrong
                   pitch, ours left over are spurious ('ok' | 'pitch' | 'spur')
      spatial      the truth head under ours (within half an interline):
                   'ok' | 'pitch' | 'spur' whatever the rhythm reads."""
    il = float(res.interline or 20.0)
    tms = [m for m in gt["measures"] if m.get("x0") is not None]
    tnotes = [n for n in gt["notes"] if n.get("head") is not None]
    groups = collections.defaultdict(list)
    for n in tnotes:
        if n.get("grace"):
            continue
        groups[(n["measure"], Fraction(n["onset"]), n["staff"] + 1)].append(n["midi"])
    heads = [((n["head"][0] + n["head"][2]) / 2, (n["head"][1] + n["head"][3]) / 2, n["midi"]) for n in tnotes]
    ours = []
    for m in res.measures:
        best = None
        for tm in tms:
            ov = min(m.x1, tm["x1"]) - max(m.x0, tm["x0"])
            if best is None or ov > best[0]:
                best = (ov, tm["index"])
        tb = best[1] if best is not None and best[0] > 0.5 * max(1.0, m.x1 - m.x0) else None
        for e in m.events:
            if e.kind != "chord" or getattr(e, "grace", False):
                continue
            for n in e.notes:
                h = n.gid
                frac = abs(h.stepf - h.step) if getattr(h, "stepf", None) is not None else 0.0
                acc = h.acc[2] if getattr(h, "acc", None) is not None and len(h.acc) > 2 else None
                out = h.stepf is not None and not (-1.6 <= h.stepf <= 9.6)
                ours.append({"conf": round(float(min(n.conf, e.conf)), 4), "pconf": round(float(n.pconf), 4),
                             "head": round(float(n.conf), 4), "ev": round(float(e.conf), 4), "frac": round(float(frac), 3),
                             "src": n.psrc, "acc": None if acc is None else round(float(acc), 3), "out": bool(out),
                             "small": bool(getattr(h, "small", False)), "ottava": int(n.ottava),
                             "bar": round(float(m.conf), 3), "midi": n.midi, "x": n.x, "y": n.y,
                             "clef": round(float((n.pfeat or {}).get("clef", 1.0)), 3),
                             "key": (tb, Fraction(e.onset or 0), n.staff)})
    # onset + staff
    by = collections.defaultdict(list)
    for k, o in enumerate(ours):
        by[o["key"]].append(k)
    res_os = ["spur"] * len(ours)
    for key, ks in by.items():
        if key[0] is None:
            continue
        left = list(groups.get(key, []))
        rest = []
        for k in ks:
            if ours[k]["midi"] in left:
                left.remove(ours[k]["midi"])
                res_os[k] = "ok"
            else:
                rest.append(k)
        for k in rest:
            if left:
                left.pop()
                res_os[k] = "pitch"
    # spatial
    pairs = []
    for k, o in enumerate(ours):
        for j, (hx, hy, hm) in enumerate(heads):
            dx, dy = abs(o["x"] - hx), abs(o["y"] - hy)
            if dx <= 0.5 * il and dy <= 0.5 * il:
                pairs.append((dx * dx + dy * dy, k, j))
    pairs.sort()
    res_sp = ["spur"] * len(ours)
    used_k, used_j = set(), set()
    for _, k, j in pairs:
        if k in used_k or j in used_j:
            continue
        used_k.add(k)
        used_j.add(j)
        res_sp[k] = "ok" if ours[k]["midi"] == heads[j][2] else "pitch"
    return [[o["conf"], o["pconf"], o["head"], o["ev"], o["frac"], o["src"], o["acc"], o["out"], o["small"],
             o["ottava"], o["bar"], o["clef"], res_os[k], res_sp[k]] for k, o in enumerate(ours)]


CALIB_BINS = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01)


def calib_table(recs, field="conf", match="onset_staff"):
    """Share of wrong-pitch and spurious notes per confidence bin."""
    fi, mi = CALIB_FIELDS.index(field), CALIB_FIELDS.index(match)
    rows = []
    allc = [c for r in recs for c in r.get("calib") or []]
    if not allc:
        return ""
    lines = [f"| {field} | notes | share | pitch wrong | spurious | ok |", "|---|---|---|---|---|---|"]
    for a, b in zip(CALIB_BINS, CALIB_BINS[1:]):
        cs = [c for c in allc if a <= c[fi] < b]
        if not cs:
            continue
        n = len(cs)
        pw = sum(c[mi] == "pitch" for c in cs) / n
        sp = sum(c[mi] == "spur" for c in cs) / n
        lab = f"<{b}" if a == 0 else (f">={a}" if b > 1 else f"{a}-{b}")
        lines.append(f"| {lab} | {n} | {n / len(allc):.3f} | {pw:.4f} | {sp:.4f} | {1 - pw - sp:.4f} |")
        rows.append((lab, n, pw, sp))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- worker
def _init(cfg):
    _W.update(cfg)
    from sheet2synth import score  # noqa: F401  (import once per process)
    if cfg["mode"] == "net":
        from sheet2synth.reader import net
        _W["model"] = net.load(cfg["ckpt"], threads=cfg["threads"])


def _read_one(m, state):
    from sheet2synth.reader import assemble, detections, musicxml
    from sheet2synth import reader as R, score
    stem = os.path.join(_W["dir"], m["id"])
    with open(stem + ".json", encoding="utf-8") as f:
        gt = json.load(f)
    n_st = gt["layout"]["n_staves"]
    rec = {"id": m["id"], "n_staves": n_st, "kind": (gt.get("degradation") or {}).get("kind", "clean"),
           "source": m["source"]["kind"], "style": m["source"].get("style") or m["source"].get("group")}
    new_state, res, tm = None, None, {}
    try:
        if _W["mode"] == "net":
            gray = detections.read_gray(stem + ".png")
            res, new_state, tm = R.read_array(gray, _W["model"], state=json.loads(json.dumps(state or {})))
        else:
            dets = detections.load_sample(stem)
            if _W["mode"] == "noisy":
                rng = random.Random(zlib.crc32(f"{m['id']}/{_W['noise']}".encode()))
                dets, nlog = detections.degrade(dets, rng, _W["noise"])
                rec["noise_events"] = len(nlog)
            t = time.perf_counter()
            res, new_state, _a = assemble.assemble(dets, state=json.loads(json.dumps(state or {})))
            tm["assemble"] = time.perf_counter() - t
        xml = os.path.join(_W["xml_dir"], m["id"] + ".musicxml")
        musicxml.write(res, xml)
        pred = score.read_chunk([xml], n_st)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc(limit=6)
        pred = None
    truth = scoring.truth_measures(gt)
    rec["counts"] = scoring.compare(pred, truth)
    art = artifact_bars(gt)
    bars = bar_detail(truth, pred, art)
    rec["bars_art"] = sum(1 for b in bars if b.get("t") is not None and b["art"])
    rec["bars_art_exact"] = sum(1 for b in bars if b.get("t") is not None and b["art"] and b["exact"])
    rec["fail"] = [b for b in bars if not b["exact"]]
    # the same file with ties joined note to note (what read_chunk's
    # stripTies loses across voices)
    try:
        pv = read_chunk_tied(xml, n_st) if pred is not None else None
        bv = bar_detail(truth, pv, art) if pv is not None else bars
        rec["exact_tied"] = sum(1 for b in bv if b.get("t") is not None and b["exact"])
        rec["exact_tied_art"] = sum(1 for b in bv if b.get("t") is not None and b["exact"] and b["art"])
        tied_ok = {b["t"] for b in bv if b.get("t") is not None and b["exact"]}
        for b in rec["fail"]:
            if b.get("t") in tied_ok:
                b["m21_tie"] = True
    except Exception as e:      # noqa: BLE001
        rec["exact_tied"] = rec["counts"].get("bar_exact", 0)
        rec["exact_tied_art"] = rec["bars_art_exact"]
        rec["tied_error"] = f"{type(e).__name__}: {e}"
    rec["truth_suspect"] = key_truth_suspect(gt)
    rec["timing"] = {k: round(v, 4) for k, v in tm.items()}
    if res is not None:
        rec["time_inferred"] = bool(getattr(res, "time_inferred", False))
        rec["unsure_bars"] = sum(1 for mm in res.measures if mm.conf < 0.5)
        if _W["mode"] in ("net", "noisy"):
            try:
                rec["calib"] = calib_notes(res, gt)
            except Exception as e:      # noqa: BLE001
                rec["calib_error"] = f"{type(e).__name__}: {e}"
    return rec, new_state


def _job(group):
    """A list of manifest records read in order (chain) or one record (iso)."""
    out = []
    state = None
    prev = None
    for m in group:
        if _W["ctx"] == "chain":
            src = m["source"]
            contiguous = prev is not None and (
                (src.get("page") == prev.get("page") and src.get("system") == prev.get("system", -9) + 1) or
                (src.get("page") == (prev.get("page") or 0) + 1 and src.get("system") == 0))
            if not contiguous or state is None:
                first = src.get("page", 1) == 1 and src.get("system", 0) == 0
                if first:
                    state = None
                else:
                    with open(os.path.join(_W["dir"], m["id"] + ".json"), encoding="utf-8") as f:
                        state = truth_state(json.load(f))
            rec, state = _read_one(m, state)
            prev = src
        else:
            rec, _ = _read_one(m, None)
        out.append(rec)
    return out


# ----------------------------------------------------------------------------- reporting
def summarize(recs):
    s = scoring.summarize([r["counts"] for r in recs])
    bars = s["bars"]
    art = sum(r["bars_art"] for r in recs)
    art_exact = sum(r["bars_art_exact"] for r in recs)
    exact = sum(r["counts"].get("bar_exact", 0) for r in recs)
    s["bars_band_artifact"] = art
    s["exact_bar_rate_no_artifact"] = round((exact - art_exact) / max(1, bars - art), 4)
    ok = [r for r in recs if not r.get("truth_suspect")]
    ok_bars = sum(r["counts"].get("bars_truth", 0) for r in ok) - sum(r["bars_art"] for r in ok)
    ok_exact = sum(r["counts"].get("bar_exact", 0) for r in ok) - sum(r["bars_art_exact"] for r in ok)
    s["truth_suspect_systems"] = len(recs) - len(ok)
    s["exact_bar_rate_clean"] = round(ok_exact / max(1, ok_bars), 4)
    # with ties joined note to note instead of read_chunk's stripTies
    ok_tied = sum(r.get("exact_tied", r["counts"].get("bar_exact", 0)) - r.get("exact_tied_art", r["bars_art_exact"])
                  for r in ok)
    s["exact_bar_rate_clean_tied"] = round(ok_tied / max(1, ok_bars), 4)
    s["errors"] = sum(1 for r in recs if r.get("error"))
    s["time_inferred"] = sum(1 for r in recs if r.get("time_inferred"))
    ts = sorted(sum(r["timing"].values()) for r in recs if r.get("timing"))
    if ts:
        s["ms_per_system_median"] = round(1000 * ts[len(ts) // 2], 1)
        s["ms_per_system_p95"] = round(1000 * ts[min(len(ts) - 1, int(0.95 * len(ts)))], 1)
        s["ms_per_bar_mean"] = round(1000 * sum(ts) / max(1, bars), 1)
    return s


def table(rows):
    lines = ["| set | systems | bars | notes | F1 pitch+onset | F1 +dur | F1 +dur+staff | grace F1 | exact bars | "
             "exact (no band artifact) | exact (no artifact, truth ok) | same, ties joined by voice | bar len ok | bar count ok | errors | ms/system (median) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in rows:
        lines.append(f"| {k} | {s['systems']} | {s['bars']} | {s['notes']} | {s['pitch_onset']['F1']:.4f} | "
                     f"{s['pitch_onset_dur']['F1']:.4f} | {s['pitch_onset_dur_staff']['F1']:.4f} | "
                     f"{s['grace_pitch_onset']['F1']:.3f} | {s['exact_bar_rate']:.4f} | "
                     f"{s.get('exact_bar_rate_no_artifact', float('nan')):.4f} | {s.get('exact_bar_rate_clean', float('nan')):.4f} | "
                     f"{s.get('exact_bar_rate_clean_tied', float('nan')):.4f} | "
                     f"{s['bar_len_ok_rate']:.4f} | "
                     f"{s['bar_count_ok_rate']:.4f} | {s.get('errors', '-')} | {s.get('ms_per_system_median', '-')} |")
    return "\n".join(lines)


def breakdown(recs):
    rows = [("all", summarize(recs))]
    for key, name in (("kind", "degradation"), ("source", "source"), ("n_staves", "staves")):
        vals = sorted({r[key] for r in recs}, key=str)
        if len(vals) > 1:
            for v in vals:
                rows.append((f"{name}={v}", summarize([r for r in recs if r[key] == v])))
    return rows


def audiveris_side_by_side(recs):
    p = os.path.join(DATA, "bench", "audiveris_results.json")
    if not os.path.exists(p):
        return None, "no bench/audiveris_results.json yet (train/bench_audiveris.py)"
    with open(p, encoding="utf-8") as f:
        aud = json.load(f)
    per = {r["id"]: r for r in aud.get("per_image", [])}
    mine = [r for r in recs if r["id"] in per]
    if not mine:
        return None, "the Audiveris results cover none of these images"
    rows = []
    for kind in sorted({r["kind"] for r in mine}) + ["all"]:
        ours = [r for r in mine if kind == "all" or r["kind"] == kind]
        theirs = [per[r["id"]]["counts"] for r in ours]
        a, o = scoring.summarize(theirs), scoring.summarize([r["counts"] for r in ours])
        rows.append((kind, len(ours), a, o))
    lines = ["| bench set | systems | Audiveris F1 p+o | ours F1 p+o | Audiveris F1 +dur | ours F1 +dur | "
             "Audiveris exact bars | ours exact bars | Audiveris bar len ok | ours bar len ok |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for kind, n, a, o in rows:
        lines.append(f"| {kind} | {n} | {a['pitch_onset']['F1']:.4f} | {o['pitch_onset']['F1']:.4f} | "
                     f"{a['pitch_onset_dur']['F1']:.4f} | {o['pitch_onset_dur']['F1']:.4f} | "
                     f"{a['exact_bar_rate']:.4f} | {o['exact_bar_rate']:.4f} | {a['bar_len_ok_rate']:.4f} | "
                     f"{o['bar_len_ok_rate']:.4f} |")
    extra = (f"Audiveris: {aud.get('seconds_per_image')} s per image "
             f"({aud.get('parallel')} processes, wall {aud.get('omr_seconds')} s)")
    return rows, "\n".join(lines) + "\n" + extra


# ----------------------------------------------------------------------------- main
def run(split, mode, ctx, man, a, ckpt, noise=None, log=print):
    tag = f"{split}_{mode}{'' if noise is None else f'{noise:g}'}_{ctx}"
    xml_dir = os.path.join(OUT, "xml", tag)
    os.makedirs(xml_dir, exist_ok=True)
    cfg = {"dir": os.path.join(DATA, split), "mode": mode, "ctx": ctx, "xml_dir": xml_dir, "noise": noise,
           "ckpt": ckpt, "threads": a.threads}
    if ctx == "chain":
        g = collections.defaultdict(list)
        for m in man:
            s = m["source"]
            g[(s["kind"], s.get("seed"), s.get("path"))].append(m)
        jobs = [sorted(v, key=lambda m: (m["source"].get("page", 0), m["source"].get("system", 0))) for v in g.values()]
    else:
        jobs = [[m] for m in man]
    t0 = time.time()
    recs = []
    if a.workers <= 1:
        _init(cfg)
        for j in jobs:
            recs += _job(j)
    else:
        with Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
            for k, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1)):
                recs += r
                if (k + 1) % 100 == 0:
                    log(f"  {tag}: {len(recs)}/{len(man)} systems")
    recs.sort(key=lambda r: r["id"])
    wall = time.time() - t0
    rows = breakdown(recs)
    log(f"\n## {tag}  ({len(recs)} systems, {wall:.0f} s wall, {a.workers} workers)")
    log(table(rows))
    errs = [r for r in recs if r.get("error")]
    for r in errs[:10]:
        log(f"  ERROR {r['id']}: {r['error']}")
    if a.verbose:
        for r in recs:
            for b in r["fail"]:
                log(f"  {r['id']} bar t{b.get('t')} p{b.get('p')} art={b.get('art')} len {b.get('len')}"
                    f"{' (read_chunk ties only)' if b.get('m21_tie') else ''}"
                    f"\n      truth-only {b.get('truth_only')}\n      ours-only  {b.get('ours_only')}")
    # (systems whose truth sounds accidentals the image does not show are left out)
    cal = [r for r in recs if r.get("calib") and not r.get("truth_suspect")]
    for name, sub in (("video+scan", [r for r in cal if r["kind"] in ("video", "scan")]),
                      ("clean", [r for r in cal if r["kind"] == "clean"])):
        if not sub:
            continue
        for field, match in (("conf", "onset_staff"), ("pconf", "onset_staff")):
            log(f"\nPitch calibration, {name} ({len(sub)} systems): by {field}, matched by {match}\n"
                + calib_table(sub, field, match))
    side = None
    if split == "bench":
        side, txt = audiveris_side_by_side(recs)
        log("\nAudiveris side by side (same images):\n" + txt)
    os.makedirs(OUT, exist_ok=True)
    out = {"split": split, "mode": mode, "noise": noise, "ctx": ctx, "ckpt": ckpt if mode == "net" else None,
           "wall_seconds": round(wall, 1), "workers": a.workers,
           "summary": {k: v for k, v in rows}, "table": table(rows),
           "audiveris": [{"kind": k, "systems": n, "audiveris": x, "ours": o} for k, n, x, o in side] if side else None,
           "per_image": recs}
    if not a.only:
        with open(os.path.join(OUT, tag + ".json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, default=str)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="val", help="val | bench | val,bench")
    ap.add_argument("--modes", default=None, help="perfect,noisy,net (default: all available)")
    ap.add_argument("--ctx", default="chain,iso", help="chain | iso | chain,iso")
    ap.add_argument("--noise", default="1,2", help="noise levels for the noisy mode")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", default=None, help="comma-separated sample ids")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2, help="torch threads per worker (net mode)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    from sheet2synth import reader as R
    ckpt = a.ckpt or R.model_path()
    modes = (a.modes or ("perfect,noisy,net" if ckpt else "perfect,noisy")).split(",")
    if "net" in modes and not ckpt:
        print("no checkpoint: skipping the net mode")
        modes.remove("net")
    for split in a.split.split(","):
        with open(os.path.join(DATA, split, "manifest.jsonl"), encoding="utf-8") as f:
            man = [json.loads(l) for l in f]
        if a.only:
            ids = set(a.only.split(","))
            man = [m for m in man if m["id"] in ids]
        if a.limit:
            man = man[:a.limit]
        for mode in modes:
            for ctx in a.ctx.split(","):
                if mode == "noisy":
                    for lv in a.noise.split(","):
                        run(split, mode, ctx, man, a, ckpt, noise=float(lv))
                else:
                    run(split, mode, ctx, man, a, ckpt)


if __name__ == "__main__":
    main()
