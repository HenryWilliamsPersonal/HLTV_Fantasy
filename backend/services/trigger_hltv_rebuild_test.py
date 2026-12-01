"""Does the trigger model's adjustment beat HLTV's own rate? A full-year test
for the scoreboard boosters (Carry, Mister consistent, Cannon fodder, Top /
Bottom of scoreboard), on every stored scoreboard, not only demo matches.

HLTV's rate is rebuilt: the player's share of matches the booster triggered
in over the ~6 months (187 days) before the match. Checked against HLTV's
stored event rates (hltv_event_trigger_rates, 677 / 678): within 1-2 points
for Carry / MC / Fodder, ~3 for Top / Bottom (no assist tie-break on the
scoreboards); where the match counts differ, ours miss matches.

Compared per player per match (any map), walk-forward by month:
  hltv       the rebuilt rate, turned into the series length (match_rate)
  adjusted   per-map logistic model with the rebuilt rate as its base input
             plus strength (ranks, HLTV points) and team form; over the
             series' expected number of maps
Usage: python -m backend.services.trigger_hltv_rebuild_test [test months]
"""
from __future__ import annotations

import bisect
import datetime as dt
import sys
from collections import defaultdict

import numpy as np

from backend.data.db import connect
from backend.services.rating_model_study import _load_matches, _rank_val, match_maps
from backend.services.swiss_booster_assignment import EXPECTED_MAPS, match_rate
from backend.services.trigger_model import EW, logit

KEYS = ["carry", "mc", "fodder", "top", "bottom"]
LABEL = {"carry": "Carry", "mc": "Mister consistent", "fodder": "Cannon fodder", "top": "Top of scoreboard", "bottom": "Bottom of scoreboard"}
WINDOW = 187
MIN_MATCHES = 10


def main() -> None:
    test_months = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    conn = connect()
    matches = _load_matches(conn)
    pts = {int(r[0]): (r[1], r[2]) for r in conn.execute("SELECT match_id, hltv_points_1, hltv_points_2 FROM hltv_results")}
    conn.close()

    hist_d = defaultdict(list)   # pid -> [date ordinal] of past matches (sorted as built)
    hist_c = defaultdict(list)   # pid -> cumulative trigger counts (any map) per key
    team_win = defaultdict(lambda: EW(1, 90.0))
    F = defaultdict(list)
    for m in matches:
        dn = m["date"].toordinal()
        p1, p2 = pts.get(m["match_id"], (None, None))
        hpts = {m["team1"]: p1, m["team2"]: p2}
        per = defaultdict(list)  # pid -> [map vectors]
        meta = {}
        maps = match_maps(m)
        wins = []
        for name, sc1, sc2, by_team in maps:
            R = sc1 + sc2
            if R < 13:
                continue
            for t, ps in by_team.items():
                won = (sc1 > sc2) if t == m["team1"] else (sc2 > sc1)
                wins.append((m["key"][t], float(won)))
                order = sorted(ps, key=lambda p: (int(p["kills"] or 0), -int(p["deaths"] or 0)))
                opp = m["team2"] if t == m["team1"] else m["team1"]
                for p in ps:
                    k, d, kast = int(p["kills"] or 0), int(p["deaths"] or 0), p.get("kast")
                    pid = int(p["player_id"])
                    per[pid].append((k >= 20, kast is not None and float(kast) >= 85, R - d <= 5, p is order[-1], p is order[0]))
                    meta[pid] = (t, opp)
        for pid, vs in per.items():
            t, opp = meta[pid]
            ds = hist_d[pid]
            lo = bisect.bisect_left(ds, dn - WINDOW)
            n = len(ds) - lo
            if n >= MIN_MATCHES:
                cs = hist_c[pid]
                tot = cs[-1] - (cs[lo - 1] if lo else 0)
                rate = tot / n
                sw, swy = team_win[m["key"][t]].at(dn); ow, owy = team_win[m["key"][opp]].at(dn)
                F["dn"].append(dn); F["mid"].append(m["match_id"]); F["bo"].append(m["bo"])
                F["rate"].append(rate); F["n"].append(n)
                F["y_map"].append(np.array(vs, float)); F["y"].append(np.array(vs, float).max(axis=0))
                F["orank"].append(_rank_val(m["rank"].get(opp))); F["srank"].append(_rank_val(m["rank"].get(t)))
                F["opts"].append(float(hpts.get(opp) or 0)); F["spts"].append(float(hpts.get(t) or 0))
                F["sform"].append(float((swy[0] + 2.5) / (sw[0] + 5))); F["oform"].append(float((owy[0] + 2.5) / (ow[0] + 5)))
        for pid, vs in per.items():  # after the match: into the history
            v = np.array(vs, float).max(axis=0)
            hist_d[pid].append(dn)
            hist_c[pid].append((hist_c[pid][-1] if hist_c[pid] else 0) + v)
        for key, won in wins:
            team_win[key].add(dn, np.array([won]), np.ones(1))

    dn = np.array(F["dn"]); bo = np.array(F["bo"]); rate = np.array(F["rate"])
    Y = np.array(F["y"])
    em = np.array([EXPECTED_MAPS.get(int(b), 2.4) for b in bo])
    # map-level rows for fitting: each map of a player-match
    row_of = np.repeat(np.arange(len(dn)), [len(v) for v in F["y_map"]])
    Ymap = np.concatenate(F["y_map"])
    X_common = np.column_stack([np.log(F["orank"]), np.log(F["srank"]), np.log1p(F["opts"]), np.log1p(F["spts"]), F["sform"], F["oform"]])

    end = dn.max()
    months, d = [], dt.date.fromordinal(int(end)).replace(day=1)
    for _ in range(test_months):
        months.append(d); d = (d - dt.timedelta(days=1)).replace(day=1)
    months = sorted(months)

    from sklearn.linear_model import LogisticRegression

    P_h = np.full(Y.shape, np.nan); P_a = np.full(Y.shape, np.nan)
    tested = np.zeros(len(dn), bool)
    for ki in range(len(KEYS)):
        r_map = 1 - (1 - np.clip(rate[:, ki], 0, 0.9999)) ** (1 / EXPECTED_MAPS[3])
        X = np.column_stack([logit(r_map), X_common])
        for mo in months:
            a = mo.toordinal(); b = ((mo.replace(day=28) + dt.timedelta(days=4)).replace(day=1)).toordinal()
            tr_rows = dn < a; te = (dn >= a) & (dn < b)
            if not te.any():
                continue
            tested |= te
            trm = tr_rows[row_of]
            model = LogisticRegression(max_iter=2000).fit(X[row_of][trm], Ymap[trm, ki])
            p_map = model.predict_proba(X[te])[:, 1]
            P_a[te, ki] = 1 - (1 - p_map) ** em[te]
            P_h[te, ki] = [match_rate(float(r), int(bb)) for r, bb in zip(rate[te, ki], bo[te])]

    idx = np.where(tested)[0]
    mids = np.array(F["mid"])[idx]
    print(f"held-out: {len(idx)} player-matches, {len(set(mids))} matches, "
          f"{dt.date.fromordinal(int(dn[idx].min()))} – {dt.date.fromordinal(int(dn[idx].max()))}\n")
    print(f"  {'booster':22s} {'hit %':>6s} {'hltv':>7s} {'adjusted':>9s} {'skill':>7s}   95% range (whole matches resampled)")
    um, inv = np.unique(mids, return_inverse=True)
    rng = np.random.default_rng(7)
    boot = rng.integers(0, len(um), size=(1000, len(um)))
    for ki, k in enumerate(KEYS):
        y = Y[idx, ki]
        eh = (P_h[idx, ki] - y) ** 2; ea = (P_a[idx, ki] - y) ** 2
        sh = np.bincount(inv, eh, len(um)); sa = np.bincount(inv, ea, len(um))
        sk = 100 * (sh[boot].sum(1) - sa[boot].sum(1)) / sh[boot].sum(1)
        lo_, hi_ = np.percentile(sk, [2.5, 97.5])
        mark = "  real" if lo_ > 0 else ("  WORSE" if hi_ < 0 else "")
        print(f"  {LABEL[k]:22s} {100 * y.mean():6.1f} {eh.mean():7.4f} {ea.mean():9.4f} {100 * (eh.mean() - ea.mean()) / eh.mean():+6.1f}%   [{lo_:+5.1f}, {hi_:+5.1f}]{mark}")
    # by opponent strength: where the adjustment matters
    print("\n  Mister consistent / Cannon fodder by opponent rank: actual vs HLTV vs adjusted (match trigger %)")
    orank = np.array(F["orank"])[idx]
    for lo_r, hi_r in ((1, 5), (6, 10), (11, 20), (21, 30), (31, 60), (61, 1000)):
        s = (orank >= lo_r) & (orank <= hi_r)
        if s.sum() < 50:
            continue
        cells = []
        for ki in (1, 2):
            cells.append(f"{100 * Y[idx][s, ki].mean():5.1f} / {100 * P_h[idx][s, ki].mean():5.1f} / {100 * P_a[idx][s, ki].mean():5.1f}")
        print(f"    vs rank {lo_r:>3d}-{hi_r if hi_r < 1000 else '':<4} (n {s.sum():5d})   MC {cells[0]}   Fodder {cells[1]}")


if __name__ == "__main__":
    main()
