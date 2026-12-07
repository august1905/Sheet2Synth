"""Semantic ground truth from an MEI file (ours from scoregen, or Verovio's
getMEI() of a corpus piece).

parse(mei) -> {
  "measures": [ {id, index, n, bars, meter:[count, unit, sym], key, len_expected, len,
                 pickup, rep_start, rep_end, ending, left, right} ],
  "notes":    [ {id, kind:"note", measure, staff, stem_staff, layer, pname, oct, oct_ges,
                 accid, accid_ges, midi_calc, onset, dur, dots, wdur, grace, slash, chord,
                 tie_start, tie_stop, tuplet, tuplet_ratio, beam} ],
  "rests":    [ {id, kind:"rest"|"mRest"|"multiRest"|"space", measure, staff, layer, onset,
                 dur, dots, wdur, tuplet, tuplet_ratio, beam, bars} ],
  "clefs":    [ {measure, staff, onset, shape, line, dis, dis_place, visible, initial} ],
  "keys":     [ {measure, fifths} ], "meters": [ {measure, count, unit, sym} ],
  "octaves":  [ {id, measure, staff, startid, endid, dis, dis_place} ],
}
Durations / onsets are exact Fractions of a quarter note, serialized as
strings ("3/2"). Onsets are relative to the start of the measure; grace notes
have dur "0" and the onset of the note they precede.
verify(tk, sem) cross-checks pitches and onsets against Verovio's own
MIDI values / timemap.
"""
import re
from fractions import Fraction as F

from lxml import etree

MEI_NS = "http://www.music-encoding.org/ns/mei"
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
STEPS = "cdefgab"
SEMI = [0, 2, 4, 5, 7, 9, 11]
ALTER = {"s": 1, "f": -1, "n": 0, "x": 2, "ss": 2, "ff": -2, "ts": 3, "tf": -3,
         "su": 1, "sd": 1, "fu": -1, "fd": -1, "nu": 0, "nd": 0, "xs": 3, "sx": 3}
DUR_Q = {"long": F(16), "breve": F(8), "1": F(4), "2": F(2), "4": F(1), "8": F(1, 2),
         "16": F(1, 4), "32": F(1, 8), "64": F(1, 16), "128": F(1, 32), "256": F(1, 64)}


def _ln(el):
    return etree.QName(el).localname


def fs(x):
    """Fraction -> compact string."""
    x = F(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def dur_q(dur, dots):
    q = DUR_Q.get(str(dur), F(1))
    add, d = q, q
    for _ in range(int(dots or 0)):
        d /= 2
        add += d
    return add


def key_fifths(sig):
    if sig is None:
        return None
    sig = str(sig).strip()
    if sig in ("0", "", "none"):
        return 0
    m = re.match(r"(\d+)([sf])", sig)
    if not m:
        return 0
    k = int(m.group(1))
    return k if m.group(2) == "s" else -k


def meter_len(count, unit):
    try:
        c = sum(int(x) for x in str(count).split("+"))
        return F(4 * c, int(unit))
    except (TypeError, ValueError):
        return None


class _State:
    def __init__(self):
        self.meter = (4, 4, None)
        self.key = 0
        self.clef = {}


def _staffdef_info(sd):
    """(n, clef tuple or None, key or None, meter or None) of a staffDef/scoreDef."""
    clef = None
    if sd.get("clef.shape"):
        clef = (sd.get("clef.shape"), int(sd.get("clef.line") or 0), sd.get("clef.dis"),
                sd.get("clef.dis.place"))
    for c in sd:
        if _ln(c) == "clef":
            clef = (c.get("shape"), int(c.get("line") or 0), c.get("dis"), c.get("dis.place"))
    key = sd.get("key.sig") if sd.get("key.sig") is not None else sd.get("keysig")
    for c in sd:
        if _ln(c) == "keySig":
            key = c.get("sig") if c.get("sig") is not None else key
    meter = None
    if sd.get("meter.count"):
        meter = (sd.get("meter.count"), int(sd.get("meter.unit")), sd.get("meter.sym"))
    for c in sd:
        if _ln(c) == "meterSig":
            if c.get("count"):
                meter = (c.get("count"), int(c.get("unit")), c.get("sym"))
            elif c.get("sym"):
                meter = ("2" if c.get("sym") == "cut" else "4", 2 if c.get("sym") == "cut" else 4, c.get("sym"))
    return clef, key_fifths(key) if key is not None else None, meter


def parse(mei):
    root = etree.fromstring(mei.encode("utf-8") if isinstance(mei, str) else mei)
    score = root.find(f".//{{{MEI_NS}}}score")
    st = _State()
    out = {"measures": [], "notes": [], "rests": [], "clefs": [], "keys": [], "meters": [],
           "octaves": [], "ties": []}

    def apply_scoredef(sd, mi):
        clef, key, meter = _staffdef_info(sd)
        if key is not None and key != st.key:
            st.key = key
            out["keys"].append({"measure": mi, "fifths": key})
        if meter is not None and tuple(meter) != tuple(st.meter):
            st.meter = meter
            out["meters"].append({"measure": mi, "count": str(meter[0]), "unit": meter[1], "sym": meter[2]})
        for sdf in sd.iter(f"{{{MEI_NS}}}staffDef"):
            n = int(sdf.get("n"))
            c, k, m = _staffdef_info(sdf)
            if k is not None and k != st.key:
                st.key = k
                out["keys"].append({"measure": mi, "fifths": k})
            if m is not None and tuple(m) != tuple(st.meter):
                st.meter = m
                out["meters"].append({"measure": mi, "count": str(m[0]), "unit": m[1], "sym": m[2]})
            if c is not None and st.clef.get(n) != c:
                st.clef[n] = c
                out["clefs"].append({"measure": mi, "staff": n, "onset": "0", "shape": c[0], "line": c[1],
                                     "dis": c[2], "dis_place": c[3], "visible": True, "initial": True})

    sd0 = score.find(f"{{{MEI_NS}}}scoreDef")
    if sd0 is not None:
        apply_scoredef(sd0, 0)
    tie_start, tie_stop = set(), set()

    def walk(container, ending):
        for el in container:
            ln = _ln(el)
            if ln == "scoreDef":
                apply_scoredef(el, len(out["measures"]))
            elif ln in ("section", "expansion"):
                walk(el, ending)
            elif ln == "ending":
                n = el.get("n") or el.get("label") or "1"
                try:
                    en = int(re.findall(r"\d+", str(n))[0])
                except IndexError:
                    en = 1
                walk(el, en)
            elif ln == "measure":
                do_measure(el, ending)

    def do_measure(m, ending):
        mi = len(out["measures"])
        exp = meter_len(st.meter[0], st.meter[1])
        rec = {"id": m.get(XML_ID), "index": mi, "n": m.get("n"), "bars": 1,
               "meter": [str(st.meter[0]), st.meter[1], st.meter[2]], "key": st.key,
               "len_expected": fs(exp) if exp is not None else None, "len": None,
               "pickup": m.get("metcon") == "false", "rep_start": m.get("left") == "rptstart",
               "rep_end": m.get("right") in ("rptend", "rptboth"), "ending": ending or 0,
               "left": m.get("left"), "right": m.get("right")}
        if m.get("right") == "rptboth":
            rec["rep_start_next"] = True
        lens = []
        for staff in m.iter(f"{{{MEI_NS}}}staff"):
            sn = int(staff.get("n"))
            for layer in staff.iter(f"{{{MEI_NS}}}layer"):
                ln_ = int(layer.get("n") or 1)
                ctx = {"measure": mi, "staff": sn, "layer": ln_, "t": F(0), "exp": exp, "rec": rec}
                layer_items(layer, ctx, F(1), None, None, None)
                lens.append((ctx["t"], ctx.get("mrest")))
        real = [t for t, mr in lens if not mr]
        mlen = max(t for t, _ in lens) if lens else (exp or F(0))
        if rec["pickup"] and real and max(real) > 0:
            # metcon="false" (pickup / final bar): a whole-bar rest fills the
            # bar's actual length, not the meter's
            mlen = max(real)
            for r in out["rests"]:
                if r["measure"] == mi and r["kind"] in ("mRest", "mSpace") and F(r["dur"]) != mlen:
                    r["dur"] = fs(mlen)
        rec["len"] = fs(mlen)
        out["measures"].append(rec)
        # control events
        for c in m:
            ln = _ln(c)
            if ln == "tie":
                a, b = (c.get("startid") or "").lstrip("#"), (c.get("endid") or "").lstrip("#")
                tie_start.add(a)
                tie_stop.add(b)
                out["ties"].append({"id": c.get(XML_ID), "startid": a, "endid": b, "measure": mi})
            elif ln == "octave":
                out["octaves"].append({"id": c.get(XML_ID), "measure": mi, "staff": int(c.get("staff") or 1),
                                       "startid": (c.get("startid") or "").lstrip("#"),
                                       "endid": (c.get("endid") or "").lstrip("#"),
                                       "dis": int(c.get("dis") or 8), "dis_place": c.get("dis.place")})

    def layer_items(parent, ctx, scale, tup, beam, grace_grp):
        pending_graces = []
        for el in parent:
            ln = _ln(el)
            if ln in ("beam", "beamSpan"):
                layer_items(el, ctx, scale, tup, el.get(XML_ID) or "beam", grace_grp)
            elif ln == "tuplet":
                num, nb = int(el.get("num") or 3), int(el.get("numbase") or 2)
                t2 = {"id": el.get(XML_ID), "num": num, "numbase": nb,
                      "outer": tup["id"] if tup else None}
                layer_items(el, ctx, scale * F(nb, num), t2, beam, grace_grp)
            elif ln == "graceGrp":
                layer_items(el, ctx, scale, tup, beam, el.get("grace") or "unacc")
            elif ln in ("bTrem", "fTrem"):
                layer_items(el, ctx, scale, tup, beam, grace_grp)
            elif ln in ("note", "chord"):
                event(el, ctx, scale, tup, beam, grace_grp)
            elif ln in ("rest", "space", "mRest", "multiRest", "mSpace"):
                event(el, ctx, scale, tup, beam, grace_grp)
            elif ln == "clef":
                c = (el.get("shape"), int(el.get("line") or 0), el.get("dis"), el.get("dis.place"))
                vis = el.get("visible") != "false"
                if vis:
                    out["clefs"].append({"measure": ctx["measure"], "staff": ctx["staff"], "onset": fs(ctx["t"]),
                                         "shape": c[0], "line": c[1], "dis": c[2], "dis_place": c[3],
                                         "visible": True, "initial": False, "id": el.get(XML_ID)})
                st.clef[ctx["staff"]] = c

    def event(el, ctx, scale, tup, beam, grace_grp):
        ln = _ln(el)
        mi, sn, lyr = ctx["measure"], ctx["staff"], ctx["layer"]
        grace = el.get("grace") or grace_grp
        tup_info = {"tuplet": tup["id"] if tup else None,
                    "tuplet_ratio": [tup["num"], tup["numbase"]] if tup else None,
                    "tuplet_scale": fs(scale)}
        if ln in ("mRest", "mSpace"):
            d = ctx["exp"] if ctx["exp"] is not None else F(4)
            ctx["mrest"] = True
            rec = {"id": el.get(XML_ID), "kind": ln, "measure": mi, "staff": sn, "layer": lyr,
                   "onset": fs(ctx["t"]), "dur": fs(d), "dots": 0, "wdur": None, "beam": beam, **tup_info}
            ctx["t"] += d
            out["rests"].append(rec)
            return
        if ln == "multiRest":
            k = int(el.get("num") or 1)
            d = ctx["exp"] if ctx["exp"] is not None else F(4)
            ctx["rec"]["bars"] = k
            rec = {"id": el.get(XML_ID), "kind": ln, "measure": mi, "staff": sn, "layer": lyr,
                   "onset": fs(ctx["t"]), "dur": fs(d), "bars": k, "dots": 0, "wdur": None, "beam": beam, **tup_info}
            ctx["t"] += d
            out["rests"].append(rec)
            return
        dur_attr = el.get("dur")
        dots = int(el.get("dots") or 0)
        if ln == "note" and dur_attr is None and el.getparent() is not None and _ln(el.getparent()) == "chord":
            dur_attr = el.getparent().get("dur")
        d_written = dur_q(dur_attr or "4", dots)
        d = F(0) if grace else d_written * scale
        if ln in ("rest", "space"):
            rec = {"id": el.get(XML_ID), "kind": ln, "measure": mi, "staff": sn, "layer": lyr,
                   "onset": fs(ctx["t"]), "dur": fs(d), "dots": dots, "wdur": dur_attr, "beam": beam,
                   "rest_staff": int(el.get("staff")) if el.get("staff") else sn, **tup_info}
            if not grace:
                ctx["t"] += d
            out["rests"].append(rec)
            return
        notes = [el] if ln == "note" else [n for n in el.iter(f"{{{MEI_NS}}}note")]
        chord_id = el.get(XML_ID) if ln == "chord" else None
        stem_staff = int(el.get("staff")) if el.get("staff") else sn
        slash = (grace == "unacc") or ("slash" in (el.get("stem.mod") or "") and bool(grace))
        for n in notes:
            pname = n.get("pname")
            octv = int(n.get("oct")) if n.get("oct") is not None else None
            oct_ges = int(n.get("oct.ges")) if n.get("oct.ges") is not None else octv
            accid = n.get("accid")
            accid_ges = n.get("accid.ges")
            caut = n.get("accid.func") == "caution"
            for a in n:
                if _ln(a) == "accid":
                    accid = a.get("accid") or accid
                    accid_ges = a.get("accid.ges") or accid_ges
                    caut = caut or a.get("func") == "caution"
            if accid_ges is None and accid is not None:
                accid_ges = accid
            midi = None
            if pname and oct_ges is not None:
                alt = ALTER.get(accid_ges, 0) if accid_ges is not None else None
                midi = 12 * (oct_ges + 1) + SEMI[STEPS.index(pname)] + (alt or 0)
            if n.get("tie") in ("i", "m"):
                tie_start.add(n.get(XML_ID))
            if n.get("tie") in ("t", "m"):
                tie_stop.add(n.get(XML_ID))
            out["notes"].append({
                "id": n.get(XML_ID), "kind": "note", "measure": mi,
                "staff": int(n.get("staff")) if n.get("staff") else stem_staff,
                "stem_staff": stem_staff, "layer_staff": sn, "layer": lyr,
                "pname": pname, "oct": octv, "oct_ges": oct_ges, "accid": accid, "accid_ges": accid_ges,
                "accid_caut": bool(caut and accid),
                "midi_calc": midi, "onset": fs(ctx["t"]), "dur": fs(d), "dots": dots, "wdur": dur_attr,
                "grace": grace, "slash": bool(slash) if grace else False, "chord": chord_id,
                "beam": beam, **tup_info})
        if not grace:
            ctx["t"] += d

    walk(score.find(f"{{{MEI_NS}}}section") if score.find(f"{{{MEI_NS}}}section") is not None else score,
         None)
    # loose sections after the first one (rare)
    secs = score.findall(f"{{{MEI_NS}}}section")
    for s in secs[1:]:
        walk(s, None)
    for n in out["notes"]:
        n["tie_start"] = n["id"] in tie_start
        n["tie_stop"] = n["id"] in tie_stop
    # graces take the onset of the next real note of their layer
    _fix_grace_onsets(out)
    return out


def _fix_grace_onsets(out):
    # graces were recorded at ctx["t"] (the time of the following event): already right.
    return out


def ottava_shift(sem):
    """note id -> octave shift (+1 for 8va, -1 for 8vb, +-2 for 15) from octave spans."""
    order = {}
    for i, n in enumerate(sem["notes"]):
        order.setdefault(n["id"], i)
        if n.get("chord"):
            order.setdefault(n["chord"], i)
    shift = {}
    for o in sem["octaves"]:
        a, b = order.get(o["startid"]), order.get(o["endid"])
        if a is None or b is None:
            continue
        k = (1 if o["dis"] == 8 else 2) * (1 if o["dis_place"] == "above" else -1)
        st_ = o["staff"]
        # notes of that staff between start and end (in score order by measure/onset)
        ma, mb = sem["notes"][a]["measure"], sem["notes"][b]["measure"]
        oa, ob = F(sem["notes"][a]["onset"]), F(sem["notes"][b]["onset"])
        # the line lasts until the END of its end note: notes of other layers
        # that start while the end note sounds are under it too
        ee = ob + F(sem["notes"][b]["dur"])
        for n in sem["notes"]:
            if n["staff"] != st_:
                continue
            key = (n["measure"], F(n["onset"]))
            if (ma, oa) <= key and (key < (mb, ee) or key == (mb, ob)):
                shift[n["id"]] = k
    return shift


def verify(tk, sem, check_onsets=True):
    """Compare our semantics with Verovio's MIDI. Returns list of problems."""
    probs = []
    for n in sem["notes"]:
        try:
            mv = tk.getMIDIValuesForElement(n["id"])
        except Exception:
            mv = None
        vp = mv.get("pitch") if mv else None
        n["midi"] = vp if vp not in (None, 0, -1) else n["midi_calc"]
        if n["midi_calc"] is not None and vp not in (None, 0, -1) and n["midi_calc"] != vp:
            probs.append(f"pitch {n['id']}: ours {n['midi_calc']} verovio {vp}")
    if check_onsets:
        try:
            tm = tk.renderToTimemap({"includeMeasures": True})
        except Exception:
            tm = []
        mstart, on = {}, {}
        for e in tm:
            if "measureOn" in e:
                mstart.setdefault(e["measureOn"], e["qstamp"])
            for i in e.get("on", []):
                on.setdefault(i, e["qstamp"])
        mid = {m["index"]: m["id"] for m in sem["measures"]}
        # Verovio's MIDI lets grace notes steal time from the note they precede
        graced = {(n["measure"], n["layer_staff"], n["layer"], n["onset"]) for n in sem["notes"] if n["grace"]}
        for n in sem["notes"]:
            if n["grace"] or n["id"] not in on:
                continue
            if (n["measure"], n["layer_staff"], n["layer"], n["onset"]) in graced:
                continue
            m0 = mstart.get(mid.get(n["measure"]))
            if m0 is None:
                continue
            got = on[n["id"]] - m0
            if abs(got - float(F(n["onset"]))) > 1e-3:
                probs.append(f"onset {n['id']} m{n['measure']}: ours {n['onset']} verovio {got:.4f}")
    return probs
