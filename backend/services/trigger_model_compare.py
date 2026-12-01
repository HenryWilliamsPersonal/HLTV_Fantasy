"""The trigger model vs HLTV's rates, for every booster and role.

Every target uses the same inputs (trigger_model.INPUTS); each test month is
fitted on the months before it.
   a. vs HLTV's rate rebuilt from our data (HLTV's own window, 187 days):
      every test month, every target; plus the shared inputs alone (str +
      form) to show what the player's own map / opponent-tier rates add
   b. vs HLTV's PUBLISHED rates (players.boosters_json / roles_json, read in
      the last days of the data): the last test month only, with the model's
      base input swapped for those same published rates -- exactly what the
      app would do. Those rates already contain that month's matches, which
      flatters HLTV.
Ranges: 95%, whole matches resampled (the players of a match share its outcome).
Usage: python -m backend.services.trigger_model_compare
"""
from __future__ import annotations

import datetime as dt
import json
from collections import defaultdict

import numpy as np

from backend.data.db import connect
from backend.services import trigger_model as tm
from backend.services.swiss_booster_assignment import match_rate

TEST_MONTHS = [dt.date(2026, m, 1) for m in range(3, 12)]
SHARED = ("str", "form")


def skill_ci(mids, e_base, e_new, n_boot=1000, seed=7):
    um, inv = np.unique(mids, return_inverse=True)
    sb = np.bincount(inv, e_base, len(um)); sn = np.bincount(inv, e_new, len(um))
    idx = np.random.default_rng(seed).integers(0, len(um), size=(n_boot, len(um)))
    sk = 100 * (sb[idx].sum(1) - sn[idx].sum(1)) / sb[idx].sum(1)
    return float(np.percentile(sk, 2.5)), float(np.percentile(sk, 97.5))


def ci_txt(ci):
    lo, hi = ci
    return f"[{lo:+5.1f}, {hi:+5.1f}]" + ("  better" if lo > 0 else ("  WORSE" if hi < 0 else ""))


def table(title, A, P_base, P_model, rows_mask):
    print(title)
    print(f"  {'target':28s} {'n':>6s} {'rate':>6s} {'hltv':>7s} {'model':>7s} {'skill':>7s}   95% range")
    tot_b = tot_m = 0.0
    eb_all = defaultdict(float); em_all = defaultdict(float)
    for ti, key in enumerate(tm.TARGETS):
        y = A["y"][:, ti]
        s = rows_mask & ~np.isnan(y) & ~np.isnan(P_model[:, ti]) & ~np.isnan(P_base[:, ti])
        if s.sum() < 30:
            continue
        eb = (P_base[s, ti] - y[s]) ** 2; em = (P_model[s, ti] - y[s]) ** 2
        tot_b += eb.mean(); tot_m += em.mean()
        for mid, a, b in zip(A["mid"][s], eb, em):
            eb_all[mid] += a; em_all[mid] += b
        print(f"  {tm.LABEL[key]:28s} {s.sum():6d} {100 * y[s].mean():5.1f}% {eb.mean():7.4f} {em.mean():7.4f} "
              f"{100 * (eb.mean() - em.mean()) / eb.mean():+6.1f}%   {ci_txt(skill_ci(A['mid'][s], eb, em))}")
    mids = np.array(list(eb_all)); ci = skill_ci(mids, np.array([eb_all[m] for m in mids]), np.array([em_all[m] for m in mids]))
    print(f"  {'ALL TARGETS (sum of Brier)':28s} {'':6s} {'':6s} {tot_b:7.3f} {tot_m:7.3f} {100 * (tot_b - tot_m) / tot_b:+6.1f}%   {ci_txt(ci)}\n")


def main():
    conn = connect()
    A = tm.build(conn)
    pub = {int(r[0]): (json.loads(r[1] or "{}"), json.loads(r[2] or "{}"))
           for r in conn.execute("SELECT player_id, boosters_json, roles_json FROM players WHERE boosters_json LIKE '{%'")}
    conn.close()
    dn = A["dn"]
    print(f"rows: {len(dn)} player-matches, {dt.date.fromordinal(int(dn.min()))} – {dt.date.fromordinal(int(dn.max()))}\n")

    in_test = dn >= TEST_MONTHS[0].toordinal()
    P_shared = np.full(A["y"].shape, np.nan); P_model = np.full(A["y"].shape, np.nan)
    for ti in range(tm.NT):
        P_shared[:, ti] = tm.walk_forward(A, ti, TEST_MONTHS, SHARED)
        P_model[:, ti] = tm.walk_forward(A, ti, TEST_MONTHS)
    span = f"{TEST_MONTHS[0]:%b}–{TEST_MONTHS[-1]:%b %Y}"
    table(f"a. HLTV rate + {' + '.join(tm.INPUTS)} vs HLTV's rate rebuilt from our data, {span} (Brier, lower is better)",
          A, A["base"], P_model, in_test)
    table(f"a2. what the player's own inputs add: HLTV + str + form  vs  HLTV + {' + '.join(tm.INPUTS)}, {span}",
          A, P_shared, P_model, in_test)

    # b. published rates, last test month, model's base swapped to them
    last = TEST_MONTHS[-1].toordinal()
    has = np.array([p in pub for p in A["pid"]])
    P_pub = np.full(A["y"].shape, np.nan)
    for i in np.where(has & (dn >= last))[0]:
        b, r = pub[int(A["pid"][i])]
        for j, (_k, bid, _l) in enumerate(tm.BOOSTERS):
            P_pub[i, j] = match_rate(float(b.get(str(bid), 0) or 0), int(A["bo"][i]))
        for j, (_k, ridx, *_rest) in enumerate(tm.ROLES):
            rr = r.get(str(ridx)) or {}
            mx, sm = float(rr.get("major") or 0), float(rr.get("minor") or 0)
            P_pub[i, tm.NB + 2 * j] = mx
            P_pub[i, tm.NB + 2 * j + 1] = min(1.0, mx + sm)
    P_model_pub = np.full(A["y"].shape, np.nan)
    for ti, key in enumerate(tm.TARGETS):
        override = np.where(np.isnan(P_pub[:, ti]), A["base"][:, ti], P_pub[:, ti])
        P_model_pub[:, ti] = tm.walk_forward(A, ti, [TEST_MONTHS[-1]], base_override=override)
    table(f"b. vs HLTV's PUBLISHED rates, {TEST_MONTHS[-1]:%b %Y} only (they already include these matches)",
          A, P_pub, P_model_pub, has & (dn >= last))


if __name__ == "__main__":
    main()
