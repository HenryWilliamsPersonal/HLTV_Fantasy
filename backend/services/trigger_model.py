"""Dynamic booster / role trigger model: one method for every booster and role.

Unit = what HLTV scores: a booster pays when it triggers on any map of the
match; a role pays by its series figure (max bonus / small bonus / penalty).
So every target is a yes/no per player per match:
  17 boosters  (triggered in the match)
  11 roles x 2 (series figure past the max-bonus line; at least the small
                bonus line) -- Leader is the win model's (leader_role.py)
Each target is its own logistic model. Its base input is HLTV's rate:
  training   rebuilt from our data the way HLTV builds it (share of the
             player's matches in the 187 days before; the series length via
             match_rate for boosters)
  the app    HLTV's published rate (players.boosters_json / roles_json)
HLTV's rate is a fixed OFFSET (used as published, never re-weighted); the
model only learns adjustments on top of it. An input group is kept for a
target only if it improves that target's walk-forward Brier score on months
BEFORE the test period (forward selection, select_groups); a target with no
group kept is HLTV's rate exactly.
"""
from __future__ import annotations

import bisect
import json
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

BOOSTERS = [  # (key, engine booster id, label)
    ("pistol", 0, "Best pistol round"), ("bottom", 1, "Bottom of scoreboard"), ("clutch", 2, "Clutch"),
    ("top", 3, "Top of scoreboard"), ("avenger", 4, "Avenger"), ("bait", 5, "Bait"), ("rambo", 6, "Rambo"),
    ("flash", 7, "Flash"), ("mc", 8, "Mister consistent"), ("kobe", 9, "Kobe"), ("saver", 10, "Saver"),
    ("assist", 11, "Assist"), ("aim", 12, "Aim bot"), ("quad", 13, "Quad"), ("carry", 14, "Carry"),
    ("fodder", 15, "Cannon fodder"), ("farmer", 16, "Farmer"),
]
# (key, engine role idx, label, max line, small line, lower is better)
ROLES = [
    ("awp", 0, "Main AWP", 0.35, 0.20, False), ("support", 1, "Support", 0.25, 0.17, False),
    ("attacker", 2, "Attacker", 1.30, 0.90, False), ("stathunter", 4, "Stathunter", 1.30, 1.00, False),
    ("entry", 5, "Entry Fragger", 0.15, 0.08, False), ("camper", 6, "Camper", 0.55, 0.65, True),
    ("defender", 7, "Defender", 1.35, 1.00, False), ("hs", 8, "HS Machine", 0.60, 0.50, False),
    ("noob", 9, "Noob", 0.85, 1.12, True), ("multi", 10, "Multi Fragger", 0.20, 0.14, False),
    ("eco", 11, "Eco Friendly", 0.07, 0.02, False),
]
TARGETS = [b[0] for b in BOOSTERS] + [f"{r[0]}_{t}" for r in ROLES for t in ("max", "small")]
NB = len(BOOSTERS)
NT = len(TARGETS)
WINDOW = 187  # days: HLTV's rate window (recovered from its k/n rates)
# "own" (the player's longer-run rate from our data) is not a candidate: in
# the app HLTV's published rate is the fuller version of the same figure
CANDIDATES = ("pform", "str", "form", "opp", "map", "pmap", "maplen", "setting")
LABEL = {**{b[0]: b[2] for b in BOOSTERS}, **{f"{r[0]}_{t}": f"{r[2]} ({t})" for r in ROLES for t in ("max", "small")}}


def norm(s: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class EW:
    """Exponentially weighted sums per target, decayed by day."""

    __slots__ = ("w", "wy", "d", "hl")

    def __init__(self, n: int, hl: float):
        self.w = np.zeros(n); self.wy = np.zeros(n); self.d = None; self.hl = hl

    def at(self, dn: int):
        if self.d is None:
            return self.w * 0, self.wy * 0
        f = 0.5 ** ((dn - self.d) / self.hl)
        return self.w * f, self.wy * f

    def add(self, dn: int, y, w):
        a, b = self.at(dn)
        self.w, self.wy, self.d = a + w, b + y * w, dn


def shrink(ew: EW, dn: int, prior, k: float):
    w, wy = ew.at(dn)
    return (wy + k * prior) / (w + k)


def role_tiers(values: Dict[str, float]) -> np.ndarray:
    """[max, small-or-better] per role from the series figures (NaN = unknown)."""
    out = []
    for key, _i, _l, hi, lo, lower in ROLES:
        v = values.get(key)
        if v is None or v != v:
            out += [np.nan, np.nan]
        elif lower:
            out += [float(v < hi), float(v <= lo)]
        else:
            out += [float(v > hi), float(v >= lo)]
    return np.array(out, float)


def _map_values(s: Dict[str, Any], rounds: int) -> Dict[str, float]:
    g = lambda k: float(s.get(k) or 0)  # noqa: E731
    R = max(1.0, float(rounds))
    k = g("kills")
    pr = lambda key: float(s[key]) if s.get(key) is not None else np.nan  # noqa: E731
    return {
        "awp": g("awp_kills") / R, "support": g("support_rounds") / R, "entry": g("page_opening_kills") / R,
        "hs": g("hs_kills") / k if k else np.nan, "multi": g("multi_kill_rounds") / R,
        "eco": (g("smg_kills") + g("shotgun_kills")) / R, "camper": g("deaths") / R,
        "stathunter": pr("page_rating"), "noob": pr("page_rating"), "attacker": pr("page_t_rating"), "defender": pr("page_ct_rating"),
    }


def _booster_map(s: Dict[str, Any], rounds: int, aim: bool, top: bool, bottom: bool) -> np.ndarray:
    g = lambda k: float(s.get(k) or 0)  # noqa: E731
    R = max(1.0, float(rounds))
    return np.array([
        g("best_pistol") > 0, bottom, g("clutches_won_hltv") >= 1, top, g("trade_kills") >= 4, g("traded_deaths") >= 4,
        g("rambo_kills") >= 1, g("page_flash_assists") >= 4, g("kast_rounds") / R >= 0.85, g("grenade_kills") >= 1,
        g("saved_lost_rounds") >= 3, g("page_damage_assists") >= 4, aim, g("quad_rounds") >= 1, g("kills") >= 20,
        R - g("deaths") <= 5, g("smg_kills") >= 3,
    ], float)


def _scoreboard_key(s: Dict[str, Any]):
    a = float(s.get("page_damage_assists") or 0) + float(s.get("page_flash_assists") or 0)
    return (float(s.get("kills") or 0), a, -float(s.get("deaths") or 0))


def build(conn) -> Dict[str, Any]:
    """One row per player per demo match (date order) with its outcomes and
    every candidate input, each from data before that day only."""
    from backend.services.rating_model_study import _load_matches, _rank_val, match_maps
    from backend.services.swiss_booster_assignment import match_rate

    demo = defaultdict(dict)  # (match, map) -> {pid: (stats, rounds)}
    for r in conn.execute("SELECT match_id, map_name, player_id, rounds, stats_json FROM demo_map_stats WHERE player_id IS NOT NULL"):
        demo[(int(r[0]), norm(r[1]))][int(r[2])] = (json.loads(r[4]), int(r[3] or 0))
    ratings = {(int(r[0]), int(r[1])): (r[2], r[3], r[4]) for r in conn.execute(
        "SELECT match_id, player_id, total, ct, t FROM demo_match_ratings WHERE player_id IS NOT NULL")}
    matches = _load_matches(conn)
    pts = {int(r[0]): (r[1], r[2]) for r in conn.execute("SELECT match_id, hltv_points_1, hltv_points_2 FROM hltv_results")}
    demo_mids = {k[0] for k in demo}
    maps_all = sorted({k[1] for k in demo})

    hist_d = defaultdict(list); hist_v = defaultdict(list)  # pid -> dates / match target vectors (base window)
    own = defaultdict(lambda: EW(NT, 180.0))
    pform = defaultdict(lambda: EW(NT, 30.0))
    pmap = defaultdict(lambda: EW(NT, 365.0))   # (pid, map) -> MAP-level target values
    pall = defaultdict(lambda: EW(NT, 365.0))   # pid -> map-level, all maps
    conc = defaultdict(lambda: EW(NT, 180.0))   # team -> what players facing it produce
    team_win = defaultdict(lambda: EW(1, 90.0))
    map_rounds = defaultdict(lambda: EW(1, 365.0))
    glob = EW(NT, 365.0)

    F = defaultdict(list)
    for m in matches:
        dn = m["date"].toordinal()
        p1, p2 = pts.get(m["match_id"], (None, None))
        hpts = {m["team1"]: p1, m["team2"]: p2}
        played = [x for x in match_maps(m) if x[1] + x[2] >= 13]
        team_updates = []
        for name, sc1, sc2, by_team in played:
            for t in by_team:
                team_updates.append((m["key"][t], float((sc1 > sc2) if t == m["team1"] else (sc2 > sc1))))
        if m["match_id"] not in demo_mids:
            for k, w in team_updates:
                team_win[k].add(dn, np.array([w]), np.ones(1))
            continue
        # per player: map vectors, map values
        per = defaultdict(lambda: {"bm": [], "vals": [], "rounds": [], "maps": []})
        side = {}
        for name, sc1, sc2, by_team in played:
            nm = norm(name)
            dmap = demo.get((m["match_id"], nm))
            if not dmap:
                continue
            hsr = {pid: float(s.get("hs_kills") or 0) / float(s["kills"]) for pid, (s, _) in dmap.items() if s.get("kills")}
            best = max(hsr.values()) if hsr else None
            for tname, ps in by_team.items():
                mine = {int(p["player_id"]): dmap[int(p["player_id"])] for p in ps if int(p["player_id"]) in dmap}
                if len(mine) < 4:
                    continue
                order = sorted(mine, key=lambda pid: _scoreboard_key(mine[pid][0]))
                topk, botk = _scoreboard_key(mine[order[-1]][0]), _scoreboard_key(mine[order[0]][0])
                for pid, (s, rds) in mine.items():
                    R = rds or (sc1 + sc2)
                    k = _scoreboard_key(s)
                    per[pid]["bm"].append(_booster_map(s, R, best is not None and hsr.get(pid) == best, k == topk, k == botk))
                    per[pid]["vals"].append(_map_values(s, R))
                    per[pid]["rounds"].append(R)
                    per[pid]["maps"].append(nm)
                    side[pid] = tname
        if not per:
            continue
        gw, gwy = glob.at(dn)
        prior = np.where(gw > 0, (gwy + 0.5) / (gw + 1.0), 0.3)
        exp_len = []
        for nm in {x for v in per.values() for x in v["maps"]}:
            w_, wy_ = map_rounds[nm].at(dn)
            exp_len.append(float(wy_[0] / w_[0]) if w_[0] > 3 else 21.0)
        map_len = float(np.mean(exp_len)) if exp_len else 21.0
        pending = []
        for pid, d in per.items():
            t = side[pid]
            opp = m["team2"] if t == m["team1"] else m["team1"]
            W = np.array(d["rounds"], float)
            # series figures
            sv = {}
            for key in ("awp", "support", "entry", "multi", "eco", "camper"):
                sv[key] = float(np.average([v[key] for v in d["vals"]], weights=W))
            hs_k = [(v["hs"], w) for v, w in zip(d["vals"], W) if v["hs"] == v["hs"]]
            sv["hs"] = float(np.average([a for a, _ in hs_k], weights=[b for _, b in hs_k])) if hs_k else np.nan
            rt = ratings.get((m["match_id"], pid))
            sv["stathunter"] = sv["noob"] = float(rt[0]) if rt and rt[0] is not None else np.nan
            sv["attacker"] = float(rt[2]) if rt and rt[2] is not None else np.nan
            sv["defender"] = float(rt[1]) if rt and rt[1] is not None else np.nan
            y = np.concatenate([np.array(d["bm"]).max(axis=0), role_tiers(sv)])
            # map-level target values (for the player-on-map input)
            map_y = [np.concatenate([bm, role_tiers(v)]) for bm, v in zip(d["bm"], d["vals"])]
            # base: HLTV-style share over the window
            ds = hist_d[pid]
            lo = bisect.bisect_left(ds, dn - WINDOW)
            hv = hist_v[pid][lo:]
            n = len(hv)
            share = np.nanmean(np.array(hv), axis=0) if n else np.full(NT, np.nan)
            base = np.where(np.isnan(share), prior, share)
            base_b = np.array([match_rate(float(x), int(m["bo"])) for x in base[:NB]])
            ob = shrink(own[pid], dn, prior, 10.0)
            pf = shrink(pform[pid], dn, ob, 8.0)
            pa = shrink(pall[pid], dn, prior, 10.0)
            pm = np.mean([shrink(pmap[(pid, nm)], dn, pa, 10.0) for nm in d["maps"]], axis=0)
            oc = shrink(conc[m["key"][opp]], dn, prior, 30.0)
            sw, swy = team_win[m["key"][t]].at(dn); ow, owy = team_win[m["key"][opp]].at(dn)
            F["dn"].append(dn); F["mid"].append(m["match_id"]); F["pid"].append(pid); F["bo"].append(int(m["bo"]))
            F["n"].append(n); F["y"].append(y)
            F["base"].append(np.concatenate([base_b, base[NB:]])); F["own"].append(ob); F["pform"].append(pf)
            F["pmap"].append(pm); F["pall"].append(pa); F["opp"].append(oc); F["prior"].append(prior)
            F["orank"].append(_rank_val(m["rank"].get(opp))); F["srank"].append(_rank_val(m["rank"].get(t)))
            F["opts"].append(float(hpts.get(opp) or 0)); F["spts"].append(float(hpts.get(t) or 0))
            F["sform"].append(float((swy[0] + 2.5) / (sw[0] + 5))); F["oform"].append(float((owy[0] + 2.5) / (ow[0] + 5)))
            F["mapmix"].append(np.array([d["maps"].count(x) / len(d["maps"]) for x in maps_all]))
            F["maplen"].append(map_len)
            pending.append((pid, y, map_y, d["maps"], m["key"][opp]))
        for pid, y, map_y, maps_, okey in pending:
            w = (~np.isnan(y)).astype(float); y0 = np.nan_to_num(y)
            hist_d[pid].append(dn); hist_v[pid].append(y)
            own[pid].add(dn, y0, w); pform[pid].add(dn, y0, w); conc[okey].add(dn, y0, w); glob.add(dn, y0, w)
            for my, nm in zip(map_y, maps_):
                mw = (~np.isnan(my)).astype(float); m0 = np.nan_to_num(my)
                pmap[(pid, nm)].add(dn, m0, mw); pall[pid].add(dn, m0, mw)
        for name, sc1, sc2, _bt in played:
            map_rounds[norm(name)].add(dn, np.array([float(sc1 + sc2)]), np.ones(1))
        for k, w in team_updates:
            team_win[k].add(dn, np.array([w]), np.ones(1))
    A = {k: np.array(v) for k, v in F.items()}
    A["maps_all"] = maps_all
    return A


def offset(A: Dict[str, Any], ti: int, base_override: Optional[np.ndarray] = None) -> np.ndarray:
    """HLTV's rate on the logit scale: the model's fixed starting point."""
    base = A["base"][:, ti] if base_override is None else base_override
    return logit(np.clip(base, 0.005, 0.995))


def design(A: Dict[str, Any], ti: int, groups, base_override: Optional[np.ndarray] = None) -> np.ndarray:
    """The adjustment inputs (HLTV's rate itself is the offset, not a column).
    No groups -> no columns -> the prediction is HLTV's rate exactly."""
    b0 = offset(A, ti)
    bo = A["bo"]
    cols = [np.ones(len(bo))] if groups else []  # a shift, only with real inputs
    lg = lambda v: logit(v[:, ti])  # noqa: E731
    g = {
        "own": [lg(A["own"]) - b0],
        "pform": [lg(A["pform"]) - lg(A["own"])],
        "str": [np.log(A["orank"]), np.log(A["srank"]), np.log1p(A["opts"]), np.log1p(A["spts"])],
        "form": [A["sform"], A["oform"]],
        "opp": [lg(A["opp"]) - lg(A["prior"])],
        "map": [A["mapmix"][:, i] for i in range(1, A["mapmix"].shape[1])],
        "pmap": [lg(A["pmap"]) - lg(A["pall"])],
        "maplen": [A["maplen"], np.abs(np.log(A["orank"]) - np.log(A["srank"]))],
        "setting": [(bo == 1).astype(float), (bo == 5).astype(float), np.log(np.minimum(A["orank"], A["srank"]))],
    }
    for name in groups:
        cols += g[name]
    return np.column_stack(cols) if cols else np.zeros((len(bo), 0))


class OffsetLogit:
    """Logistic regression with a fixed offset: p = sigmoid(offset + X w),
    L2 penalty on w (columns standardised). w = 0 gives back the offset."""

    def fit(self, X, y, off, l2: float = 1.0):
        from scipy.optimize import minimize

        self.mu = X.mean(0) if X.shape[1] else np.zeros(0)
        self.sd = X.std(0) if X.shape[1] else np.zeros(0)
        self.sd[self.sd == 0] = 1.0
        if X.shape[1] and np.all(X[:, 0] == 1):  # keep the shift column as is
            self.mu[0], self.sd[0] = 0.0, 1.0
        Z = (X - self.mu) / self.sd

        def f(w):
            z = off + Z @ w
            p = 1 / (1 + np.exp(-z))
            ll = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * l2 * w @ w
            return ll, Z.T @ (p - y) + l2 * w

        self.w = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x if Z.shape[1] else np.zeros(0)
        return self

    def predict(self, X, off):
        z = off + (((X - self.mu) / self.sd) @ self.w if X.shape[1] else 0.0)
        return 1 / (1 + np.exp(-z))


def walk_forward(A, ti: int, groups, months, min_n: int = 8, base_override=None) -> np.ndarray:
    """Predictions for the rows of `months`, each month fitted on the rows before it."""
    import datetime as dt

    dn, y = A["dn"], A["y"][:, ti]
    X = design(A, ti, groups)
    off = offset(A, ti)
    off_te = offset(A, ti, base_override) if base_override is not None else off
    out = np.full(len(dn), np.nan)
    ok = ~np.isnan(y) & (A["n"] >= min_n)
    for mo in months:
        a = mo.toordinal(); b = ((mo.replace(day=28) + dt.timedelta(days=4)).replace(day=1)).toordinal()
        tr = ok & (dn < a); te = ok & (dn >= a) & (dn < b)
        if not te.any() or tr.sum() < 300 or len(np.unique(y[tr])) < 2:
            continue
        out[te] = OffsetLogit().fit(X[tr], y[tr], off[tr]).predict(X[te], off_te[te])
    return out


def select_groups(A, ti: int, months, min_gain: float = 0.001) -> List[str]:
    """Forward selection on `months` (before the test period): add the input
    group that lowers the walk-forward Brier score most, while it lowers it
    by at least `min_gain` (relative)."""
    y = A["y"][:, ti]

    def brier(groups):
        p = walk_forward(A, ti, groups, months)
        s = ~np.isnan(p)
        return float(np.mean((p[s] - y[s]) ** 2)) if s.any() else np.inf

    chosen: List[str] = []
    cur = brier(chosen)
    while True:
        trials = {g: brier(chosen + [g]) for g in CANDIDATES if g not in chosen}
        if not trials:
            break
        g, e = min(trials.items(), key=lambda kv: kv[1])
        if e > cur * (1 - min_gain):
            break
        chosen.append(g); cur = e
    return chosen
