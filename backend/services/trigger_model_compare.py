"""Trigger model vs the flat per-player rate the app uses today, on held-out
matches (walk-forward: each test month is predicted by a model fitted on
the months before it).

Unit = one player in one match, as HLTV scores it: a booster pays when it
triggers on any map of the match; a role is scored on the series rate.
  flat         the player's share of matches the booster triggered in, last
               180 days (HLTV's published rate is this kind of figure), turned
               into the series length the way the app does (match_rate)
  model        per-map chances from strength / form / opponent, no map
               knowledge, over the series' expected number of maps (a fair
               pre-match forecast)
  model+maps   the same with the maps actually played (what the veto model's
               map odds could add at most)
  hltv         HLTV's own published rate (players.boosters_json), November only:
               it was read late November, so it already contains those matches
Usage: python -m backend.services.trigger_model_compare [test months]
"""
from __future__ import annotations

import datetime as dt
import sys
from collections import defaultdict

import numpy as np

from backend.data.db import connect
from backend.services import trigger_model as tm
from backend.services.swiss_booster_assignment import EXPECTED_MAPS, match_rate

TEST_MONTHS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
NO_MAP = lambda g: tuple(x for x in g if x not in ("map", "pmap"))  # noqa: E731


def months_back(end_dn: int, n: int):
    out, d = [], dt.date.fromordinal(int(end_dn)).replace(day=1)
    for _ in range(n):
        out.append(d); d = (d - dt.timedelta(days=1)).replace(day=1)
    return sorted(out)


def skill_ci(rows, base: str, new: str, keys, n_boot: int = 1000, seed: int = 7) -> tuple:
    """95% range of the Brier improvement of `new` over `base` (summed over
    `keys`), resampling whole MATCHES: the ten players of one match share
    its outcome, so they are not independent draws."""
    mids = sorted({r["mid"] for r in rows})
    pos = {m: i for i, m in enumerate(mids)}
    eb = np.zeros(len(mids)); en = np.zeros(len(mids))
    for r in rows:
        for k in keys:
            if k in r[base] and k in r[new]:
                eb[pos[r["mid"]]] += (r[base][k] - r["y"][k]) ** 2
                en[pos[r["mid"]]] += (r[new][k] - r["y"][k]) ** 2
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(mids), size=(n_boot, len(mids)))
    sk = 100 * (eb[idx].sum(1) - en[idx].sum(1)) / eb[idx].sum(1)
    return float(np.percentile(sk, 2.5)), float(np.percentile(sk, 97.5))


def ci_txt(ci: tuple) -> str:
    lo, hi = ci
    mark = "  real" if lo > 0 else ("  WORSE" if hi < 0 else "")
    return f"[{lo:+5.1f}, {hi:+5.1f}]{mark}"


def main():
    conn = connect()
    A = tm.build(conn)
    hltv = {}
    import json

    for pid, bj in conn.execute("SELECT player_id, boosters_json FROM players WHERE boosters_json LIKE '{%'"):
        hltv[int(pid)] = json.loads(bj)
    conn.close()

    dn = A["dn"]
    months = months_back(dn.max(), TEST_MONTHS)
    nrow = len(dn)
    P = {k: np.full((nrow, tm.NT), np.nan) for k in ("model", "maps", "own")}
    tested = np.zeros(nrow, bool)
    for mo in months:
        a = mo.toordinal(); b = ((mo.replace(day=28) + dt.timedelta(days=4)).replace(day=1)).toordinal()
        train = (dn < a) & (A["n"] >= 10)
        test = (dn >= a) & (dn < b) & (A["n"] >= 10) & (A["flat_n"] >= 5)
        tested |= test
        for ti, t in enumerate(tm.TRIGGERS):
            P["maps"][test, ti] = tm.fit_predict(A, ti, train, test)
            P["model"][test, ti] = tm.fit_predict(A, ti, train, test, NO_MAP(t[3]))
            P["own"][test, ti] = tm.fit_predict(A, ti, train, test, ("own",))

    # per player-match rows
    groups = defaultdict(list)
    for i in np.where(tested)[0]:
        groups[(int(A["mid"][i]), int(A["pid"][i]))].append(i)
    rows = []
    for (mid, pid), idx in groups.items():
        idx = np.array(idx)
        bo = int(A["bo"][idx[0]])
        em = EXPECTED_MAPS.get(bo, 2.4)
        Y = A["y"][idx]; W = A["rounds"][idx].astype(float)
        flat = A["flat"][idx[0]]
        r = {"mid": mid, "pid": pid, "bo": bo, "dn": int(A["dn"][idx[0]]), "y": {}, "flat": {}, "model": {}, "maps": {}, "hltv": {}, "hltv+model": {}, "hltv+maps": {}}
        for ti, (key, bid, kind, _g) in enumerate(tm.TRIGGERS):
            if kind == "b":
                r["y"][key] = float(Y[:, ti].max())
                r["flat"][key] = match_rate(float(flat[ti]), bo)
                pbar = float(np.mean(P["model"][idx, ti]))
                r["model"][key] = 1 - (1 - pbar) ** em
                # the maps actually played, but the series' EXPECTED number of
                # maps (how many were played is not known before the match)
                r["maps"][key] = 1 - (1 - float(np.mean(P["maps"][idx, ti]))) ** em
                if pid in hltv and str(bid) in hltv[pid]:
                    h = float(hltv[pid][str(bid)])
                    r["hltv"][key] = match_rate(h, bo)
                    # the model's adjustment (opponent, form, ...) on top of HLTV's rate
                    h_map = 1 - (1 - min(h, 0.9999)) ** (1 / EXPECTED_MAPS[3])
                    own = tm.logit(P["own"][idx, ti])
                    for k, src in (("hltv+model", "model"), ("hltv+maps", "maps")):
                        adj = np.mean(1 / (1 + np.exp(-(tm.logit(np.array([h_map])) + tm.logit(P[src][idx, ti]) - own))))
                        r[k][key] = 1 - (1 - float(adj)) ** em
            else:
                ok = ~np.isnan(Y[:, ti])
                if not ok.any():
                    continue
                r["y"][key] = float(np.average(Y[ok, ti], weights=W[ok]))
                r["flat"][key] = float(flat[ti])
                r["model"][key] = float(np.average(P["model"][idx[ok], ti], weights=W[ok]))
                r["maps"][key] = float(np.average(P["maps"][idx[ok], ti], weights=W[ok]))
        rows.append(r)

    first, last = dt.date.fromordinal(min(r["dn"] for r in rows)), dt.date.fromordinal(max(r["dn"] for r in rows))
    print(f"held-out sample: {len(rows)} player-matches, {len({r['mid'] for r in rows})} matches, {first} – {last}\n")

    print("BOOSTERS: Brier score per player-match (lower is better); skill = improvement over flat")
    print(f"  {'booster':22s} {'hit %':>6s} {'flat':>7s} {'model':>7s} {'skill':>7s} {'95% range':>15s} {'+maps':>7s} {'skill':>7s}")
    tot = defaultdict(list)
    for key, bid, kind, _g in tm.TRIGGERS:
        if kind != "b":
            continue
        y = np.array([r["y"][key] for r in rows])
        e = {k: np.mean((np.array([r[k][key] for r in rows]) - y) ** 2) for k in ("flat", "model", "maps")}
        for k, v in e.items():
            tot[k].append(v)
        ci = skill_ci(rows, "flat", "model", [key])
        print(f"  {tm.BOOSTER_LABEL[key]:22s} {100 * y.mean():6.1f} {e['flat']:7.4f} {e['model']:7.4f} {100 * (e['flat'] - e['model']) / e['flat']:+6.1f}% {ci_txt(ci):>15s} {e['maps']:7.4f} {100 * (e['flat'] - e['maps']) / e['flat']:+6.1f}%")
    f, mo_, mp = (np.mean(tot[k]) for k in ("flat", "model", "maps"))
    bk = [t[0] for t in tm.TRIGGERS if t[2] == "b"]
    print(f"  {'ALL (mean)':22s} {'':6s} {f:7.4f} {mo_:7.4f} {100 * (f - mo_) / f:+6.1f}% {ci_txt(skill_ci(rows, 'flat', 'model', bk)):>15s} {mp:7.4f} {100 * (f - mp) / f:+6.1f}%")

    # booster choice: each player-match, the booster with the highest chance
    print("\nBOOSTER CHOICE: give each player the booster each method rates highest; how often it triggers")
    bkeys = [t[0] for t in tm.TRIGGERS if t[2] == "b"]
    for k in ("flat", "model", "maps"):
        hits = [r["y"][max(bkeys, key=lambda b: r[k][b])] for r in rows]
        exp = [max(r[k][b] for b in bkeys) for r in rows]
        print(f"  {k:6s} triggers {100 * np.mean(hits):5.1f}%   (it expected {100 * np.mean(exp):5.1f}%)")

    # calibration of the booster chances
    print("\nCALIBRATION (all boosters): predicted vs actual trigger rate per band")
    allp = {k: np.array([r[k][b] for r in rows for b in bkeys]) for k in ("flat", "model")}
    ally = np.array([r["y"][b] for r in rows for b in bkeys])
    print(f"  {'band':>9s} " + "  ".join(f"{k + ' pred/actual (n)':>26s}" for k in allp))
    for lo, hi in ((0, .1), (.1, .2), (.2, .35), (.35, .5), (.5, .7), (.7, 1.01)):
        cells = []
        for k, p in allp.items():
            s = (p >= lo) & (p < hi)
            cells.append(f"{100 * p[s].mean():6.1f} / {100 * ally[s].mean():5.1f} ({s.sum():5d})" if s.any() else f"{'-':>26s}")
        print(f"  {f'{lo:.0%}-{min(hi, 1):.0%}':>9s} " + "  ".join(f"{c:>26s}" for c in cells))

    print("\nROLES: series rate error (RMSE) and how often the predicted points tier (5 / 2 / -2) is right")
    print(f"  {'role':16s} {'flat rmse':>9s} {'model':>8s} {'skill':>7s}   {'flat tier':>9s} {'model':>7s} {'+maps':>7s}")
    tier = lambda v, hi, lo: 5 if v > hi else (2 if v >= lo else -2)  # noqa: E731
    for key, (hi, lo) in tm.ROLE_TIERS.items():
        rs = [r for r in rows if key in r["y"] and not np.isnan(r["flat"][key])]
        y = np.array([r["y"][key] for r in rs])
        rm = {k: np.sqrt(np.mean((np.array([r[k][key] for r in rs]) - y) ** 2)) for k in ("flat", "model", "maps")}
        ta = {k: np.mean([tier(r[k][key], hi, lo) == tier(r["y"][key], hi, lo) for r in rs]) for k in ("flat", "model", "maps")}
        print(f"  {tm.BOOSTER_LABEL[key]:16s} {rm['flat']:9.4f} {rm['model']:8.4f} {100 * (rm['flat'] - rm['model']) / rm['flat']:+6.1f}%   {100 * ta['flat']:8.1f}% {100 * ta['model']:6.1f}% {100 * ta['maps']:6.1f}%")

    nov = [r for r in rows if dt.date.fromordinal(r["dn"]) >= dt.date.fromordinal(int(dn.max())).replace(day=1) and r["hltv"]]
    if nov:
        print(f"\nvs HLTV's OWN published rates, last month only ({len(nov)} player-matches; HLTV's figures already include these matches):")
        tot = defaultdict(list)
        for b in bkeys:
            rs = [r for r in nov if b in r["hltv"]]
            y = np.array([r["y"][b] for r in rs])
            for k in ("hltv", "hltv+model", "hltv+maps", "flat", "model", "maps"):
                tot[k].append(np.mean((np.array([r[k][b] for r in rs]) - y) ** 2))
        print(f"  {'booster':22s} {'n':>5s} {'hltv':>7s} {'+model':>8s} {'+maps':>8s} {'95% range (+maps)':>22s}")
        for i, b in enumerate(bkeys):
            e = {k: tot[k][i] for k in ("hltv", "hltv+model", "hltv+maps")}
            ci = skill_ci(nov, "hltv", "hltv+maps", [b])
            print(f"  {tm.BOOSTER_LABEL[b]:22s} {sum(1 for r in nov if b in r['hltv']):5d} {e['hltv']:7.4f} {100 * (e['hltv'] - e['hltv+model']) / e['hltv']:+7.1f}% {100 * (e['hltv'] - e['hltv+maps']) / e['hltv']:+7.1f}% {ci_txt(ci):>22s}")
        print(f"  {'ALL':22s} {'':5s} {'':7s} {'':8s} {'':8s} {ci_txt(skill_ci(nov, 'hltv', 'hltv+maps', bkeys)):>22s}")
        h = np.mean(tot["hltv"])
        print("  mean Brier  " + "  ".join(f"{k} {np.mean(v):.4f} ({100 * (h - np.mean(v)) / h:+.1f}%)" for k, v in tot.items()))


if __name__ == "__main__":
    main()
