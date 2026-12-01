"""Are group pooling and longer history worth building into the trigger model?

Both are scored like trigger_model_compare: walk-forward by month, Mar-Nov
2026, HLTV's rate as the fixed offset, the model's L2, whole-match bootstrap.

A. LONGER HISTORY (scoreboard targets, every stored scoreboard since 2023):
   Carry, Mister consistent, Cannon fodder, Top / Bottom of scoreboard,
   Stathunter, Noob, Camper (max / small). Base = HLTV's rate rebuilt (187
   days). Shared inputs str + form, then the player's own map and opponent
   tier rates (pmap, popp) built from
     short   only matches since the demo era (2025-11-23), half-life 365 d
             -- what the model has today
     long    every scoreboard since 2023, half-life 365 d / 730 d
B. GROUP POOLING (demo targets, trigger_model.build rows): the player's type
   from his own past rates (AWP, entry, support, stathunter = star) times
     B0  the type alone (no interaction: separates "his own past rates" from pooling)
     B1  + type x opponent strength (log opponent rank)
     B2  + the map (type x map)
   added to the current model (trigger_model.INPUTS).
Usage: python -m backend.services.trigger_pooling_study [A|B]
"""
from __future__ import annotations

import bisect
import datetime as dt
import sys
from collections import defaultdict

import numpy as np

from backend.data.db import connect
from backend.services import trigger_model as tm
from backend.services.swiss_booster_assignment import match_rate
from backend.services.trigger_model_compare import ci_txt, skill_ci

MONTHS = [dt.date(2026, m, 1) for m in range(3, 12)]
DEMO_START = dt.date(2025, 11, 23).toordinal()
MIN_N = 10


def walk(X, y, off, dn, min_ok=None):
    out = np.full(len(y), np.nan)
    ok = ~np.isnan(y) if min_ok is None else (~np.isnan(y) & min_ok)
    for mo in MONTHS:
        a = mo.toordinal(); b = ((mo.replace(day=28) + dt.timedelta(days=4)).replace(day=1)).toordinal()
        tr = ok & (dn < a); te = ok & (dn >= a) & (dn < b)
        if not te.any() or tr.sum() < 300:
            continue
        out[te] = tm.OffsetLogit().fit(X[tr], y[tr], off[tr], tm.L2).predict(X[te], off[te])
    return out


def report(title, labels, Y, base, mids, dn, variants):
    """variants: [(name, P)]; first is the reference the others are scored against."""
    te = dn >= MONTHS[0].toordinal()
    ref_name, ref = variants[0]
    print(title)
    print(f"  {'target':22s} {'n':>6s}  {ref_name + ' vs HLTV':>18s}" + "".join(f"  {n + ' vs ' + ref_name:>30s}" for n, _ in variants[1:]))
    tot = defaultdict(lambda: defaultdict(float)); tot_b = defaultdict(float)
    for ti, lab in enumerate(labels):
        y = Y[:, ti]
        s = te & ~np.isnan(y) & ~np.isnan(ref[:, ti])
        eb = (base[s, ti] - y[s]) ** 2; er = (ref[s, ti] - y[s]) ** 2
        for mid, a in zip(mids[s], eb):
            tot_b[mid] += a
        for mid, a in zip(mids[s], er):
            tot[ref_name][mid] += a
        cells = [f"{100 * (eb.mean() - er.mean()) / eb.mean():+5.1f}%"]
        for name, P in variants[1:]:
            ev = (P[s, ti] - y[s]) ** 2
            for mid, a in zip(mids[s], ev):
                tot[name][mid] += a
            cells.append(f"{100 * (er.mean() - ev.mean()) / er.mean():+5.2f}% {ci_txt(skill_ci(mids[s], er, ev))}")
        print(f"  {lab:22s} {s.sum():6d}  {cells[0]:>18s}" + "".join(f"  {c:>30s}" for c in cells[1:]))
    um = np.array(list(tot_b))
    r = np.array([tot[ref_name][m] for m in um])
    line = f"  {'ALL':22s} {'':6s}  {100 * (np.array([tot_b[m] for m in um]).sum() - r.sum()) / np.array([tot_b[m] for m in um]).sum():+5.1f}%".ljust(52)
    for name, _ in variants[1:]:
        v = np.array([tot[name][m] for m in um])
        line += f"  {100 * (r.sum() - v.sum()) / r.sum():+5.2f}% {ci_txt(skill_ci(um, r, v))}"
    print(line + "\n")


# ---------------------------------------------------------------- A: history
A_LABELS = ["Carry", "Mister consistent", "Cannon fodder", "Top of scoreboard", "Bottom of scoreboard",
            "Stathunter (max)", "Stathunter (small)", "Noob (max)", "Noob (small)", "Camper (max)", "Camper (small)"]
A_NB = 5


def _roles(rating, dpr):
    if rating != rating:
        return [np.nan] * 6
    return [rating > 1.30, rating >= 1.00, rating < 0.85, rating <= 1.12, dpr < 0.55, dpr <= 0.65]


def part_a():
    from backend.services.rating_model_study import _load_matches, _rank_val, match_maps

    conn = connect()
    matches = _load_matches(conn)
    pts = {int(r[0]): (r[1], r[2]) for r in conn.execute("SELECT match_id, hltv_points_1, hltv_points_2 FROM hltv_results")}
    conn.close()
    NT = len(A_LABELS)
    hist_d = defaultdict(list); hist_c = defaultdict(list)
    team_win = defaultdict(lambda: tm.EW(1, 90.0))
    glob = tm.EW(NT, 365.0)
    own = defaultdict(lambda: tm.EW(NT, 180.0))
    V = {"short": 365.0, "long365": 365.0, "long730": 730.0}
    pmap = {v: defaultdict(lambda hl=hl: tm.EW(NT, hl)) for v, hl in V.items()}
    pall = {v: defaultdict(lambda hl=hl: tm.EW(NT, hl)) for v, hl in V.items()}
    ptier = {v: defaultdict(lambda hl=hl: tm.EW(NT, hl)) for v, hl in V.items()}
    F = defaultdict(list)
    for m in matches:
        dn = m["date"].toordinal()
        p1, p2 = pts.get(m["match_id"], (None, None))
        hpts = {m["team1"]: p1, m["team2"]: p2}
        per = defaultdict(lambda: {"y": [], "r": [], "rt": [], "d": [], "maps": []})
        side = {}; wins = []
        for name, sc1, sc2, by_team in match_maps(m):
            R = sc1 + sc2
            if R < 13:
                continue
            nm = tm.norm(name)
            for t, ps in by_team.items():
                wins.append((m["key"][t], float((sc1 > sc2) if t == m["team1"] else (sc2 > sc1))))
                if len(ps) < 5:
                    continue
                order = sorted(ps, key=lambda p: (int(p["kills"] or 0), -int(p["deaths"] or 0)))
                for p in ps:
                    k, d, kast = int(p["kills"] or 0), int(p["deaths"] or 0), p.get("kast")
                    rt = float(p["rating"]) if p.get("rating") is not None else np.nan
                    pid = int(p["player_id"])
                    b = [k >= 20, kast is not None and float(kast) >= 85, R - d <= 5, p is order[-1], p is order[0]]
                    per[pid]["y"].append(np.array(b + _roles(rt, d / R), float))
                    per[pid]["r"].append(R); per[pid]["rt"].append(rt); per[pid]["d"].append(d); per[pid]["maps"].append(nm)
                    side[pid] = t
        gw, gwy = glob.at(dn)
        prior = np.where(gw > 0, (gwy + 0.5) / (gw + 1.0), 0.3)
        pend = []
        for pid, d in per.items():
            t = side[pid]; opp = m["team2"] if t == m["team1"] else m["team1"]
            W = np.array(d["r"], float); rts = np.array(d["rt"])
            ok = ~np.isnan(rts)
            srt = float(np.average(rts[ok], weights=W[ok])) if ok.any() else np.nan
            y = np.concatenate([np.array(d["y"])[:, :A_NB].max(axis=0), _roles(srt, sum(d["d"]) / W.sum())]).astype(float)
            orank = _rank_val(m["rank"].get(opp)); tier = tm.opp_tier(orank)
            ds = hist_d[pid]; lo = bisect.bisect_left(ds, dn - tm.WINDOW); n = len(ds) - lo
            if n >= MIN_N:
                cs = hist_c[pid]
                share = (cs[-1] - (cs[lo - 1] if lo else 0)) / n
                base = np.concatenate([[match_rate(float(x), int(m["bo"])) for x in share[:A_NB]], share[A_NB:]])
                ob = tm.shrink(own[pid], dn, prior, 10.0)
                for v in V:
                    pa = tm.shrink(pall[v][pid], dn, prior, 10.0)
                    pm = np.mean([tm.shrink(pmap[v][(pid, nm)], dn, pa, tm.K_PLAYER) for nm in d["maps"]], axis=0)
                    pt = tm.shrink(ptier[v][(pid, tier)], dn, ob, tm.K_PLAYER)
                    F[f"pmap_{v}"].append(tm.logit(pm) - tm.logit(pa)); F[f"popp_{v}"].append(tm.logit(pt) - tm.logit(ob))
                sw, swy = team_win[m["key"][t]].at(dn); ow, owy = team_win[m["key"][opp]].at(dn)
                F["dn"].append(dn); F["mid"].append(m["match_id"]); F["y"].append(y); F["base"].append(base)
                F["str"].append([np.log(orank), np.log(_rank_val(m["rank"].get(t))), np.log1p(float(hpts.get(opp) or 0)), np.log1p(float(hpts.get(t) or 0))])
                F["form"].append([(swy[0] + 2.5) / (sw[0] + 5), (owy[0] + 2.5) / (ow[0] + 5)])
            pend.append((pid, y, d, tier))
        for pid, y, d, tier in pend:
            w = (~np.isnan(y)).astype(float); y0 = np.nan_to_num(y)
            hist_d[pid].append(dn); hist_c[pid].append((hist_c[pid][-1] if hist_c[pid] else 0) + y0)
            own[pid].add(dn, y0, w); glob.add(dn, y0, w)
            for v in V:
                if v == "short" and dn < DEMO_START:
                    continue
                ptier[v][(pid, tier)].add(dn, y0, w)
                for my, nm in zip(d["y"], d["maps"]):
                    mw = (~np.isnan(my)).astype(float); m0 = np.nan_to_num(my)
                    pmap[v][(pid, nm)].add(dn, m0, mw); pall[v][pid].add(dn, m0, mw)
        for key, won in wins:
            team_win[key].add(dn, np.array([won]), np.ones(1))
    A = {k: np.array(v, float) for k, v in F.items()}
    dn, mids, Y, base = A["dn"], A["mid"].astype(int), A["y"], A["base"]
    print(f"A. rows: {len(dn)} player-matches from {dt.date.fromordinal(int(dn.min()))}; tested {int((dn >= MONTHS[0].toordinal()).sum())}\n")
    shared = np.column_stack([np.ones(len(dn)), A["str"], A["form"]])
    keys = ["shared"] + [f"{v}{x}" for v in V for x in ("", "_map", "_opp")]
    out = {k: np.full(Y.shape, np.nan) for k in keys}
    for ti in range(len(A_LABELS)):
        off = tm.logit(np.clip(base[:, ti], 0.005, 0.995))
        out["shared"][:, ti] = walk(shared, Y[:, ti], off, dn)
        for v in V:
            pm, po = A[f"pmap_{v}"][:, ti], A[f"popp_{v}"][:, ti]
            out[v][:, ti] = walk(np.column_stack([shared, pm, po]), Y[:, ti], off, dn)
            out[f"{v}_map"][:, ti] = walk(np.column_stack([shared, pm]), Y[:, ti], off, dn)
            out[f"{v}_opp"][:, ti] = walk(np.column_stack([shared, po]), Y[:, ti], off, dn)
    report("A. scoreboard targets: shared (str + form) vs HLTV, then each player-input history vs shared  (Brier skill, 95% range)",
           A_LABELS, Y, base, mids, dn, [(k, out[k]) for k in ("shared", "short", "long365", "long730")])
    report("A2. each player input alone vs shared",
           A_LABELS, Y, base, mids, dn, [(k, out[k]) for k in ("shared", "short_map", "short_opp", "long365_map", "long365_opp")])


# ---------------------------------------------------------------- B: groups
def part_b():
    conn = connect()
    A = tm.build(conn)
    conn.close()
    dn, mids = A["dn"], A["mid"]
    ix = {k: i for i, k in enumerate(tm.TARGETS)}
    style = np.column_stack([tm.logit(A["own"][:, ix[k]]) for k in ("awp_small", "entry_small", "support_small", "stathunter_small")])
    style = (style - style.mean(0)) / style.std(0)
    lor = np.log(A["orank"]); lor = lor - lor.mean()
    maps = A["mapmix"]
    g1 = style * lor[:, None]
    g2 = np.column_stack([g1] + [style * maps[:, [j]] for j in range(maps.shape[1])])
    print(f"B. rows: {len(dn)} player-matches; types = own past AWP / entry / support / stathunter rates\n")
    P = {k: np.full(A["y"].shape, np.nan) for k in ("current", "B0", "B1", "B2")}
    for ti in range(tm.NT):
        X0 = tm.design(A, ti)
        off = tm.offset(A, ti)
        ok = A["n"] >= 8
        P["current"][:, ti] = walk(X0, A["y"][:, ti], off, dn, ok)
        P["B0"][:, ti] = walk(np.column_stack([X0, style]), A["y"][:, ti], off, dn, ok)
        P["B1"][:, ti] = walk(np.column_stack([X0, style, g1]), A["y"][:, ti], off, dn, ok)
        P["B2"][:, ti] = walk(np.column_stack([X0, style, g2]), A["y"][:, ti], off, dn, ok)
    report("B. demo targets: current model vs HLTV, then + type x strength (B1), + type x map (B2) vs current  (Brier skill, 95% range)",
           [tm.LABEL[k] for k in tm.TARGETS], A["y"], A["base"], mids, dn, [(k, P[k]) for k in ("current", "B0", "B1", "B2")])


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "AB"
    if "A" in which:
        part_a()
    if "B" in which:
        part_b()
