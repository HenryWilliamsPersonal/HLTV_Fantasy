"""Trigger input study (step 2 of the dynamic trigger model): the demo / stats-page
triggers. Run by hand: python -m backend.services.trigger_input_study [test months].

Per player per map (demo_map_stats joined to the stored scoreboards for
teams, ranks, veto). Walk-forward by month; each row ADDS one input group.

Targets
  boosters (yes/no per map): aim (best HS% on the server), pistol, clutch,
    avenger (trade kills>=4), bait (traded deaths>=4), rambo, flash (f>=4),
    kobe, saver (>=3), assist (dmg assists>=4), quad, farmer (SMG>=3),
    + carry / mc / fodder as a cross-check against step 1
  role stats (per-map rate): awp (AWP kills/rd), support (rds/rd),
    entry (opening kills/rd), hs (HS kills/kill), multi (2k+ rds/rd),
    eco (SMG+shotgun kills/rd)
Inputs
  base player's own rate, half-life 180 d (shrunk to the field)       [baseline]
  A    strength: log rank + log HLTV points, own and opponent
  B    team form: 90-day map win rates
  C    map length: the map's usual rounds + rank gap
  K    opponent tendencies: what this opponent concedes on the target (vs field)
  D1   map: one dummy per map (same effect for every player)
  D2   player on this map: own rate on the map vs own overall (shrunk)
  E    pick: own / opponent / decider
  G    player form: last ~30 days vs long-run
  J    setting: Bo1 / Bo5, tier
"""
import datetime as dt
import json
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from backend.data.db import connect  # noqa: E402
from backend.services.rating_model_study import _load_matches, _rank_val, match_maps  # noqa: E402

BIN = ["aim", "pistol", "clutch", "avenger", "bait", "rambo", "flash", "kobe", "saver", "assist", "quad", "farmer", "carry", "mc", "fodder"]
NUM = ["awp", "support", "entry", "hs", "multi", "eco"]
TARGETS = BIN + NUM
NB, NT = len(BIN), len(TARGETS)
TEST_MONTHS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
MIN_PRIOR_MAPS = 10


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


class EW:
    __slots__ = ("w", "wy", "d", "hl")

    def __init__(self, n, hl):
        self.w = np.zeros(n); self.wy = np.zeros(n); self.d = None; self.hl = hl

    def at(self, dn):
        if self.d is None:
            return self.w * 0, self.wy * 0
        f = 0.5 ** ((dn - self.d) / self.hl)
        return self.w * f, self.wy * f

    def add(self, dn, y, w=None):
        a, b = self.at(dn)
        w = np.ones_like(y) if w is None else w
        self.w, self.wy, self.d = a + w, b + y * w, dn


def shrink(ew, dn, prior, k):
    w, wy = ew.at(dn)
    return (wy + k * prior) / (w + k), w[0]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def targets(s, rounds, aim):
    g = lambda k: float(s.get(k) or 0)  # noqa: E731
    R = max(1.0, float(rounds))
    kills = g("kills")
    y = np.array([
        aim, g("best_pistol") > 0, g("clutches_won_hltv") >= 1, g("trade_kills") >= 4, g("traded_deaths") >= 4,
        g("rambo_kills") >= 1, g("page_flash_assists") >= 4, g("grenade_kills") >= 1, g("saved_lost_rounds") >= 3,
        g("page_damage_assists") >= 4, g("quad_rounds") >= 1, g("smg_kills") >= 3,
        kills >= 20, g("kast_rounds") / R >= 0.85, R - g("deaths") <= 5,
        g("awp_kills") / R, g("support_rounds") / R, g("page_opening_kills") / R,
        g("hs_kills") / kills if kills else np.nan, g("multi_kill_rounds") / R, (g("smg_kills") + g("shotgun_kills")) / R,
    ], float)
    return y


conn = connect()
demo = defaultdict(dict)  # (match_id, norm map) -> {pid: (stats, rounds)}
for r in conn.execute("SELECT match_id, map_name, player_id, rounds, stats_json FROM demo_map_stats WHERE player_id IS NOT NULL"):
    demo[(int(r[0]), norm(r[1]))][int(r[2])] = (json.loads(r[4]), int(r[3] or 0))
matches = _load_matches(conn)
extra = {int(r[0]): (r[1], r[2], r[3]) for r in conn.execute("SELECT match_id, veto_json, hltv_points_1, hltv_points_2 FROM hltv_results")}
conn.close()
demo_mids = {k[0] for k in demo}

base = defaultdict(lambda: EW(NT, 180.0))
form = defaultdict(lambda: EW(NT, 30.0))
pmap = defaultdict(lambda: EW(NT, 365.0))
conc = defaultdict(lambda: EW(NT, 180.0))  # what a team's opponents produce
team_win = defaultdict(lambda: EW(1, 90.0))
map_rounds = defaultdict(lambda: EW(1, 365.0))
glob = EW(NT, 365.0)
MAPS = sorted({norm(n) for m in matches if m["match_id"] in demo_mids for n, *_ in match_maps(m)})

F = defaultdict(list)
for m in matches:
    dn = m["date"].toordinal()
    in_demo = m["match_id"] in demo_mids
    vj, pts1, pts2 = extra.get(m["match_id"], (None, None, None))
    try:
        veto = json.loads(vj or "[]")
    except Exception:
        veto = []
    picker = {}
    for s in veto:
        if s.get("action") == "picked":
            picker[norm(s.get("map"))] = s.get("team")
        elif s.get("action") == "leftover":
            picker[norm(s.get("map"))] = None
    hpts = {m["team1"]: pts1, m["team2"]: pts2}
    pend = []
    for name, sc1, sc2, by_team in match_maps(m):
        nm = norm(name)
        rounds = sc1 + sc2
        if rounds < 13:
            continue
        for tname in by_team:
            won = (sc1 > sc2) if tname == m["team1"] else (sc2 > sc1)
            pend.append(("t", m["key"][tname], float(won)))
        pend.append(("m", nm, float(rounds)))
        dmap = demo.get((m["match_id"], nm))
        if not in_demo or not dmap:
            continue
        hsr = {pid: float(s.get("hs_kills") or 0) / float(s["kills"]) for pid, (s, _) in dmap.items() if s.get("kills")}
        best = max(hsr.values()) if hsr else None
        mr_w, mr_wy = map_rounds[nm].at(dn)
        map_len = float(mr_wy[0] / mr_w[0]) if mr_w[0] > 3 else 21.0
        gw, gwy = glob.at(dn)
        prior = np.where(gw > 0, (gwy + 0.5 * (np.arange(NT) < NB)) / (gw + 1.0), 0.2)
        for tname, ps in by_team.items():
            opp = m["team2"] if tname == m["team1"] else m["team1"]
            orank, srank = _rank_val(m["rank"].get(opp)), _rank_val(m["rank"].get(tname))
            opts, spts = float(hpts.get(opp) or 0), float(hpts.get(tname) or 0)
            tk, okey = m["key"][tname], m["key"][opp]
            sw, swy = team_win[tk].at(dn); ow, owy = team_win[okey].at(dn)
            s_form = float((swy[0] + 2.5) / (sw[0] + 5)); o_form = float((owy[0] + 2.5) / (ow[0] + 5))
            pk = picker.get(nm, "?")
            pick = 0 if pk is None else (1 if pk == tname else (-1 if pk == opp else 9))
            oc, _ = shrink(conc[okey], dn, prior, 30.0)
            for p in ps:
                pid = int(p["player_id"])
                got = dmap.get(pid)
                if not got:
                    continue
                s, rds = got
                y = targets(s, rds or rounds, best is not None and pid in hsr and hsr[pid] == best)
                pb, nmaps = shrink(base[pid], dn, prior, 10.0)
                pf, _ = shrink(form[pid], dn, pb, 8.0)
                pm, _ = shrink(pmap[(pid, nm)], dn, pb, 10.0)
                F["dn"].append(dn); F["n"].append(nmaps); F["y"].append(y)
                F["pb"].append(pb); F["pf"].append(pf); F["pm"].append(pm); F["oc"].append(oc); F["prior"].append(prior)
                F["orank"].append(orank); F["srank"].append(srank); F["opts"].append(opts); F["spts"].append(spts)
                F["sform"].append(s_form); F["oform"].append(o_form); F["maplen"].append(map_len)
                F["bo"].append(m["bo"]); F["pick"].append(pick); F["map"].append(MAPS.index(nm) if nm in MAPS else -1)
                pend.append(("p", pid, nm, okey, tk, y))
    for it in pend:
        if it[0] == "p":
            _, pid, nm, okey, tk, y = it
            w = (~np.isnan(y)).astype(float); y0 = np.nan_to_num(y)
            base[pid].add(dn, y0, w); form[pid].add(dn, y0, w); pmap[(pid, nm)].add(dn, y0, w)
            conc[okey].add(dn, y0, w)  # conc[x] = what players facing x produce
            glob.add(dn, y0, w)
        elif it[0] == "t":
            team_win[it[1]].add(dn, np.array([it[2]]))
        else:
            map_rounds[it[1]].add(dn, np.array([it[2]]))

A = {k: np.array(v) for k, v in F.items()}
dn = A["dn"]
print("player-maps:", len(dn), "maps:", MAPS)
lo, ls = np.log(A["orank"]), np.log(A["srank"])
lop, lsp = np.log1p(A["opts"]), np.log1p(A["spts"])
gap = np.abs(lo - ls)
tier = np.log(np.minimum(A["orank"], A["srank"]))
bo1 = (A["bo"] == 1).astype(float); bo5 = (A["bo"] == 5).astype(float)
pk_own = (A["pick"] == 1).astype(float); pk_opp = (A["pick"] == -1).astype(float); pk_unk = (A["pick"] == 9).astype(float)
mapd = [(A["map"] == i).astype(float) for i in range(len(MAPS))][1:]

end = dn.max()
months, d = [], dt.date.fromordinal(int(end)).replace(day=1)
for _ in range(TEST_MONTHS):
    months.append(d); d = (d - dt.timedelta(days=1)).replace(day=1)
months = sorted(months)

from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402

hdr = ["+A strength", "+B team form", "+C map len", "+K opp tend.", "+D1 map", "+D2 plyr×map", "+E pick", "+G form", "+J setting"]
print(f"\nimprovement over the player's own rate, walk-forward {months[0]:%b %Y}–{months[-1]:%b %Y} (Brier for boosters, squared error for role rates); each column ADDS a group")
print(f"  {'target':8s} {'rate':>6s} " + " ".join(f"{h:>13s}" for h in hdr))
out = {}
for ti, t in enumerate(TARGETS):
    binary = ti < NB
    y = A["y"][:, ti]
    ok = ~np.isnan(y) & (A["n"] >= MIN_PRIOR_MAPS)
    if binary:
        tr_ = lambda v: logit(v)  # noqa: E731
    else:
        tr_ = lambda v: v  # noqa: E731
    b0 = tr_(A["pb"][:, ti])
    groups = [
        [b0],
        [lo, ls, lop, lsp],
        [A["sform"], A["oform"]],
        [A["maplen"], gap],
        [tr_(A["oc"][:, ti]) - tr_(A["prior"][:, ti])],
        mapd,
        [tr_(A["pm"][:, ti]) - b0],
        [pk_own, pk_opp, pk_unk],
        [tr_(A["pf"][:, ti]) - b0],
        [bo1, bo5, tier],
    ]
    errs = []
    for g in range(len(groups)):
        X = np.column_stack([c for grp in groups[: g + 1] for c in grp])
        se = []
        for mo in months:
            a = mo.toordinal(); b = ((mo.replace(day=28) + dt.timedelta(days=4)).replace(day=1)).toordinal()
            tr = ok & (dn < a); te = ok & (dn >= a) & (dn < b)
            if not te.any() or tr.sum() < 500:
                continue
            if binary:
                if len(np.unique(y[tr])) < 2:
                    continue
                p = LogisticRegression(max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            else:
                p = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
            se.append((p - y[te]) ** 2)
        errs.append(float(np.mean(np.concatenate(se))) if se else np.nan)
    rate = float(np.nanmean(y[ok]))
    out[t] = {"rate": rate, "n": int(ok.sum()), "gain": [100 * (errs[0] - e) / errs[0] for e in errs[1:]]}
    print(f"  {t:8s} {rate:6.3f} " + " ".join(f"{100 * (errs[0] - e) / errs[0]:+12.2f}%" for e in errs[1:]))
print(json.dumps(out))
