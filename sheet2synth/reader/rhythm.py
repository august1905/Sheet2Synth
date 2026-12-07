"""The column solver: the durations and onsets of one measure.

In engraved music, events that sound together share an x-column across all
voices and staves, and onsets increase with x. Each event (chord / rest) of
the measure carries candidate written durations with costs (head type, beam
or flag count, dots), its voice chain, and maybe a tuplet group (a detected
number or bracket, or a beam group that could be an unmarked tuplet).

Formulation. Events are visited left to right (x). A state holds, per chain,
the time its next event starts (`cur`) and the onset of its last event. An
event of chain c starts at cur[c] (or, for a chain that enters late, at a
time snapped to another chain's column or interpolated from x); every choice
of its duration (and of its tuplet group's ratio, at the group's first
event) is a branch. Placing it is checked against the last event of every
other chain:

    |dx| <= tight          same column     -> same onset (else heavy cost)
    tight < dx <= loose    near column     -> later onset, or the same one
                                              (a head pushed aside) at a small cost
    dx > loose             later column    -> strictly later onset (else pruned)

Every chain must end at the bar length L (the time signature's, or a short
bar where allowed); a chain that ends early, enters late, or skips time
costs. States with the same future (cur, last onsets, open tuplet choices)
are merged (dynamic programming), keeping a few per key for alternatives,
and the beam keeps the cheapest. The best final state is the reading; the
next distinct ones are alternatives and the gap is the bar's confidence.

Durations are exact integers (TPQ ticks per quarter) so sums never drift.
"""
from __future__ import annotations

import bisect
import math
import time
from fractions import Fraction as F

TPQ = 80640            # ticks per quarter: 128th notes, double dots, tuplets 3/5/7/9 exact

# costs (negative log-likelihood-ish units)
C_COLUMN = 10.0        # same column, different onsets
C_FAR_SAME = 6.0       # far apart, same onset
C_NEAR_SAME = 0.8      # near (pushed-aside head), same onset
C_LATE = 1.5           # a chain that enters after the downbeat (hidden rests)
C_GAP = 3.0            # a chain skipping time (a missed rest)
C_EARLY_END = 2.5      # a chain ending before the barline
C_STAFF_INCOMPLETE = 3.0   # a staff with no chain running the whole bar
C_SHORT = 6.0          # a bar shorter than the time signature (not a pickup)
C_SHORT_PICKUP = 1.0   # a short first bar of the piece (anacrusis)
C_SHORT_EDGE = 2.5     # a short bar at a repeat / end of the system
C_UNKNOWN_L = 0.0
C_PUSHED = 0.3         # reading a pushed-aside head in its partner's column
# search work (states expanded + 4 per lookahead) after which a bar's beam is
# narrowed: ~0.25 s of one core; the largest val bar needs ~90k
WORK_BUDGET = 150_000


def ticks(q):
    """Quarters (Fraction) -> ticks."""
    v = F(q) * TPQ
    return int(v) if v.denominator == 1 else int(round(float(v)))


class GroupOpt:
    """One option for a tuplet group: ratio (sounding/written), tuplet
    (actual, normal) or None, cost."""
    __slots__ = ("ratio", "tuplet", "cost", "num", "den")

    def __init__(self, ratio, tuplet, cost):
        self.ratio = F(ratio)
        self.tuplet = tuplet
        self.cost = cost
        self.num, self.den = self.ratio.numerator, self.ratio.denominator


class SEvent:
    """Solver view of an event."""
    __slots__ = ("idx", "chain", "x", "cands", "group", "staff", "ev", "next_x", "is_rest", "drop_cost", "x_alt")

    def __init__(self, idx, chain, x, cands, group, staff, ev=None, is_rest=False, drop_cost=None, x_alt=None):
        self.idx, self.chain, self.x, self.cands = idx, chain, x, cands   # cands: [(written ticks, cost)]
        self.group, self.staff, self.ev = group, staff, ev
        self.next_x = None
        self.is_rest = is_rest
        self.drop_cost = drop_cost
        # a head pushed aside (a second / unison against another voice's head,
        # maybe past its dot): it may sound in that head's column instead
        self.x_alt = x_alt


class Solution:
    def __init__(self, cost, onsets, durs, choice, ratios, length, details):
        self.cost = cost
        self.onsets = onsets        # per event idx: ticks
        self.durs = durs            # per event idx: sounding ticks (0: dropped)
        self.choice = choice        # per event idx: cand index (-1: dropped)
        self.ratios = ratios        # per group: option index
        self.length = length        # ticks
        self.details = details      # list of str (what was charged)

    def signature(self):
        return (tuple(sorted(self.onsets.items())), tuple(sorted(self.durs.items())))


def solve(events, n_chains, groups, L_nom=None, il=20.0, short_cost=C_SHORT, beam=96, per_key=3,
          n_alt=3, chain_staff=None, anchored=None, max_len=None, time_budget=2.0, beat=None,
          work_budget=WORK_BUDGET):
    """events: [SEvent] (any order); groups: {gid: [GroupOpt]}; L_nom: bar
    length in ticks or None (unknown). anchored[c]: chain c starts on the
    downbeat (else it may enter late). Returns [Solution] best first (may be
    empty only if there are no events)."""
    if not events:
        return []
    order = sorted(events, key=lambda e: (e.x, e.chain))
    by_chain = {}
    for e in order:
        by_chain.setdefault(e.chain, []).append(e)
    for es in by_chain.values():
        for a, b in zip(es, es[1:]):
            a.next_x = b.x
    tight, loose = 0.55 * il, 2.2 * il
    Lmax = L_nom if L_nom else (max_len or 16 * TPQ)
    chain_ids = sorted(by_chain)
    cpos = {c: i for i, c in enumerate(chain_ids)}
    nC = len(chain_ids)
    if anchored is None:
        x_first = order[0].x
        anchored = {c: min(by_chain[c][0].x, by_chain[c][0].x_alt if by_chain[c][0].x_alt is not None else 1e18)
                    <= x_first + tight for c in chain_ids}
    group_last = {}
    for k, e in enumerate(order):
        if e.group is not None:
            group_last[e.group] = k
    grid = _grid(order)
    heur = _Lookahead(order, by_chain, chain_ids, groups, Lmax)

    # state: (cost, cur tuple, lastx tuple, lastt tuple, ratios frozenset-ish tuple, back)
    # back: (parent_back, event idx, onset, dur, cand idx, group option idx or None, charge str)
    states = [(0.0, (None,) * nC, (None,) * nC, (None,) * nC, (), None)]
    t_start = time.perf_counter()
    work = 0
    for k, e in enumerate(order):
        ci = cpos[e.chain]
        new = {}
        hcache = {}
        cands_k = list(enumerate(e.cands))
        if e.drop_cost is not None:
            cands_k.append((-1, (0, e.drop_cost)))
        xs = [(e.x, 0.0)] if e.x_alt is None else [(e.x, 0.0), (e.x_alt, C_PUSHED)]
        for st, (ex, xcost) in ((st, xx) for st in states for xx in xs):
            cost0, cur, lastx, lastt, rat, back = st
            # ---- onset options
            opts = []
            partner = None
            for j in range(nC):
                if j == ci or lastx[j] is None:
                    continue
                if abs(ex - lastx[j]) <= tight:
                    if partner is None or lastt[j] > partner:
                        partner = lastt[j]
            if cur[ci] is not None:
                opts.append((cur[ci], 0.0, ""))
                if partner is not None and partner > cur[ci]:
                    opts.append((partner, C_GAP, "gap"))
                elif partner is None and any(
                        j != ci and lastx[j] is not None and lastt[j] == cur[ci] and ex - lastx[j] > loose
                        for j in range(nC)):
                    # where the chain's time has got to, another voice sits far
                    # left: the voice paused (an unprinted rest); its time from x
                    for t_, c_, _ in _late_options(e, ci, cur, lastx, lastt, by_chain, cpos, grid, Lmax, beat,
                                                  x=ex, tight=tight):
                        if t_ > cur[ci]:
                            opts.append((t_, c_ - C_LATE + C_GAP, "gap"))
                if L_nom and e.group is None and by_chain[e.chain][-1] is e and partner is None:
                    # the voice's last note ending on the barline after an
                    # unprinted rest (rather than the voice ending early)
                    seen_t = {o[0] for o in opts}
                    for w, _cc in e.cands:
                        t_ = L_nom - w
                        if w > 0 and t_ > cur[ci] and t_ not in seen_t and t_ % grid == 0:
                            seen_t.add(t_)
                            opts.append((t_, C_GAP, "gap"))
            elif anchored.get(e.chain, True):
                opts.append((0, 0.0, ""))
                if partner is not None and partner > 0:
                    opts.append((partner, C_LATE, "late"))
            else:
                if partner is not None:
                    opts.append((partner, C_LATE if partner > 0 else 0.0, "late" if partner > 0 else ""))
                else:
                    opts.extend(_late_options(e, ci, cur, lastx, lastt, by_chain, cpos, grid, Lmax, beat,
                                               x=ex, tight=tight))
            for t, oc, why in opts:
                # ---- consistency with the last event of every other chain
                pc = 0.0
                ok = True
                for j in range(nC):
                    if j == ci or lastx[j] is None:
                        continue
                    dx = ex - lastx[j]
                    tf = lastt[j]
                    if abs(dx) <= tight:
                        if t != tf:
                            pc += C_COLUMN
                    elif dx < 0:
                        # (a pushed head read in its partner's column, left of
                        # an event already placed) the event to the right is later
                        if t > tf or (t == tf and dx < -loose):
                            ok = False
                            break
                        if t == tf:
                            pc += C_NEAR_SAME
                    elif dx <= loose:
                        if t < tf:
                            ok = False
                            break
                        if t == tf:
                            pc += C_NEAR_SAME
                    else:
                        if t < tf:
                            ok = False
                            break
                        if t == tf:
                            pc += C_FAR_SAME
                    # a chain whose next event lies right of e must not reach it before t
                if not ok:
                    continue
                # ---- tuplet group ratio
                g = e.group
                gopts = [(None, None, 0.0, rat)]
                if g is not None:
                    have = None
                    for gg, oo in rat:
                        if gg == g:
                            have = oo
                            break
                    if have is None:
                        gopts = [(gi, go, go.cost, tuple(sorted(rat + ((g, gi),), key=lambda t: repr(t[0]))))
                                 for gi, go in enumerate(groups[g])]
                    else:
                        gopts = [(have, groups[g][have], 0.0, rat)]
                for gi, go, gcost, rat2 in gopts:
                    # drop closed groups from the key
                    rkey = tuple((gg, oo) for gg, oo in rat2 if group_last.get(gg, -1) > k)
                    for qi, (w, cc) in cands_k:
                        if qi >= 0 and go is not None:
                            d = w * go.num
                            if d % go.den:
                                continue
                            d //= go.den
                        else:
                            d = w
                        end = t + d
                        if end > Lmax:
                            continue
                        c = cost0 + oc + pc + gcost + cc + xcost
                        if qi < 0:   # dropped (a false detection): the chain does not advance
                            if xcost:
                                continue
                            cur2, lx2, lt2 = cur, lastx, lastt
                        else:
                            cur2 = cur[:ci] + (end,) + cur[ci + 1:]
                            lx2 = lastx[:ci] + (ex,) + lastx[ci + 1:]
                            lt2 = lastt[:ci] + (t,) + lastt[ci + 1:]
                        key = (cur2, lx2, lt2, rkey)
                        b2 = (back, e.idx, t, d if qi >= 0 else 0, qi, (g, gi) if g is not None else None,
                              why)
                        lst = new.get(key)
                        hv = hcache.get(key)
                        if hv is None:
                            hv = hcache[key] = heur.h(k, cur2, rkey)
                            work += 4
                        item = (c, cur2, lx2, lt2, rat2, b2, c + hv)
                        work += 1
                        if lst is None:
                            new[key] = [item]
                        else:
                            lst.append(item)
                            if len(lst) > per_key:
                                lst.sort(key=lambda s: s[0])
                                del lst[per_key:]
        allst = [s for lst in new.values() for s in lst]
        if not allst:
            return []
        allst.sort(key=lambda s: s[6])          # cost + lookahead
        best = allst[0][6]
        states = [s[:6] for s in allst[:beam] if s[6] <= best + 25.0]
        # a very large bar: narrow the beam once its work passes the budget
        # (counted, not timed: the reading must not depend on the machine's
        # load); the clock only guards against a pathological case
        if (work > work_budget or time.perf_counter() - t_start > time_budget) and len(states) > 8:
            states = states[:8]
    # ---- final: bar length and completeness
    finals = []
    for cost0, cur, lastx, lastt, rat, back in states:
        ends = [c for c in cur if c is not None]
        L = max(ends) if ends else 0
        c = cost0
        det = []
        if L_nom:
            if L < L_nom:
                c += short_cost
                det.append("short bar")
            Lb = L
        else:
            Lb = L
        for ci, cend in enumerate(cur):
            if cend is not None and cend < Lb:
                c += C_EARLY_END
                det.append("voice ends early")
        if chain_staff:
            staves = {}
            for ci, cend in enumerate(cur):
                s = chain_staff.get(chain_ids[ci])
                if s is None or cend is None:
                    continue
                staves[s] = staves.get(s, False) or cend == Lb
            for s, okk in staves.items():
                if not okk:
                    c += C_STAFF_INCOMPLETE
                    det.append(f"staff {s} incomplete")
        finals.append((c, Lb, back, rat, det))
    finals.sort(key=lambda f: f[0])
    out, seen = [], set()
    for c, Lb, back, rat, det in finals:
        onsets, durs, choice = {}, {}, {}
        b = back
        whys = []
        while b is not None:
            parent, idx, t, d, qi, gsel, why = b
            onsets[idx], durs[idx], choice[idx] = t, d, qi
            if why:
                whys.append(why)
            b = parent
        sol = Solution(c, onsets, durs, choice, dict(rat), Lb, det + whys)
        sig = sol.signature()
        if sig in seen:
            continue
        seen.add(sig)
        out.append(sol)
        if len(out) > n_alt:
            break
    return out


class _Lookahead:
    """A lower-bound-style estimate of the cost still to pay: a chain whose
    remaining events, read as detected, overrun the bar must be shortened,
    and the cheapest shortening left gains at most `rate` ticks per cost
    unit (a fractional-knapsack relaxation). Keeps the beam from discarding
    a reading that pays early (a tuplet, a dot) for one that pays later."""

    def __init__(self, order, by_chain, chain_ids, groups, Lmax):
        self.Lmax = Lmax
        self.groups = groups
        pos = {id(e): k for k, e in enumerate(order)}
        gtot = {}
        for e in order:
            if e.group is not None:
                gtot[e.group] = gtot.get(e.group, 0) + e.cands[0][0]

        def r0(g):
            return groups[g][0].ratio if g is not None else 1

        self.chains = []
        for c in chain_ids:
            es = by_chain[c]
            ks = [pos[id(e)] for e in es]
            dur, rate = [], []
            for e in es:
                rr = float(r0(e.group))
                w0 = e.cands[0][0] * rr
                best = 0.0
                for w, cc in e.cands[1:]:
                    if cc > 0 and w * rr < w0:
                        best = max(best, (w0 - w * rr) / cc)
                if e.drop_cost:
                    best = max(best, w0 / e.drop_cost)
                if e.group is not None:
                    o0 = groups[e.group][0]
                    for o in groups[e.group][1:]:
                        dc = o.cost - o0.cost
                        if o.ratio < o0.ratio and dc > 0:
                            best = max(best, gtot[e.group] * float(o0.ratio - o.ratio) / dc)
                dur.append(w0)
                rate.append(best)
            n = len(es)
            rem = [0.0] * (n + 1)
            rmax = [0.0] * (n + 1)
            for i in range(n - 1, -1, -1):
                rem[i] = rem[i + 1] + dur[i]
                rmax[i] = max(rmax[i + 1], rate[i])
            self.chains.append((ks, rem, rmax))
        # per group: global indices and suffix sums of written ticks, the
        # ratio change of each option (floats), for open-group corrections
        self.cpos = {c: i for i, c in enumerate(chain_ids)}
        gev = {}
        for k, e in enumerate(order):
            if e.group is not None:
                gev.setdefault(e.group, []).append((k, e.cands[0][0], e.chain))
        self.gks, self.gsuf, self.gci, self.gdr = {}, {}, {}, {}
        for g, evs in gev.items():
            ks = [kk for kk, _, _ in evs]
            suf = [0.0] * (len(evs) + 1)
            for i in range(len(evs) - 1, -1, -1):
                suf[i] = suf[i + 1] + evs[i][1]
            self.gks[g], self.gsuf[g], self.gci[g] = ks, suf, self.cpos[evs[0][2]]
            o0 = float(groups[g][0].ratio)
            self.gdr[g] = [float(o.ratio) - o0 for o in groups[g]]

    def h(self, k, cur, rat):
        if not self.Lmax:
            return 0.0
        extra = {}
        for g, gi in rat:
            ks = self.gks.get(g)
            if not ks or ks[-1] <= k:
                continue
            dr = self.gdr[g][gi]
            if dr:
                w = self.gsuf[g][bisect.bisect_right(ks, k)]
                ci = self.gci[g]
                extra[ci] = extra.get(ci, 0.0) + w * dr
        tot = 0.0
        for ci, (ks, rem, rmax) in enumerate(self.chains):
            i = bisect.bisect_right(ks, k)
            if i >= len(ks):
                continue
            start = cur[ci] if cur[ci] is not None else 0
            over = start + rem[i] + extra.get(ci, 0.0) - self.Lmax
            if over > 0:
                tot += over / rmax[i] if rmax[i] > 0 else 30.0
        return tot


def _grid(order):
    """Smallest written unit in the bar (ticks), for late-entry onsets."""
    u = TPQ
    for e in order:
        for w, c in e.cands:
            if w > 0:
                u = math.gcd(u, w)
    return max(u, TPQ // 32)


def _late_options(e, ci, cur, lastx, lastt, by_chain, cpos, grid, Lmax, beat=None, x=None, tight=None):
    """Onsets for the first event of a chain that enters late, with no event
    of another chain in its column: every metrical position between the
    times of the neighbouring columns (left, right), costed by its distance
    to the time interpolated from x and by its metrical level (a beat is
    likelier than an off-beat sixteenth). x: where the event is read (its
    own x, or the column of the head that pushed it aside); the next event
    of another chain in that column (not placed yet) gives its time."""
    ex = e.x if x is None else x
    pts = []
    same = []
    for c, es in by_chain.items():
        j = cpos[c]
        if j == ci or lastx[j] is None:
            continue
        pts.append((lastx[j], lastt[j]))
        # the next event of chain c starts at cur[j], at its known x
        nxt = None
        for f in es:
            if f.x > lastx[j] + 1e-6:
                nxt = f
                break
        if nxt is not None and cur[j] is not None:
            pts.append((nxt.x, cur[j]))
            if tight is not None and abs(nxt.x - ex) <= tight and cur[j] > 0:
                same.append(cur[j])
    left = [p for p in pts if p[0] < ex]
    right = [p for p in pts if p[0] > ex]
    tl = max((t for x_, t in left), default=0)
    xl = max((x_ for x_, t in left if t == tl), default=ex)
    if right:
        tr, xr = min(((t, x_) for x_, t in right if t > tl), default=(Lmax, ex + 1))
    else:
        tr, xr = Lmax, None
    if xr is not None and xr > xl:
        est = tl + (tr - tl) * (ex - xl) / (xr - xl)
    else:
        est = tl + grid
    step = grid
    while (tr - tl) // step > 24:
        step *= 2
    cands = []
    v = (tl // step + 1) * step
    while v < tr:
        cands.append(v)
        v += step
    head = [(t, C_LATE, "late") for t in sorted(set(same))]
    if not cands:
        return head + [(tl, C_LATE + C_NEAR_SAME, "late")]
    span = max(1, tr - tl)
    b = beat or TPQ
    out = []
    for v in cands:
        if v % b == 0:
            lvl = 0.0
        elif v % (b // 2 if b % 2 == 0 else b) == 0:
            lvl = 0.3
        elif v % max(1, b // 4) == 0:
            lvl = 0.6
        else:
            lvl = 0.9
        out.append((v, C_LATE + 2.0 * abs(v - est) / span + lvl, "late"))
    out.sort(key=lambda t: t[1])
    return head + [o for o in out if o[0] not in same][:8]
