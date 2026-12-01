"""Dynamic booster / role trigger model.

Per player per MAP, the chance each booster triggers (and each role's
per-round rate), from inputs the walk-forward tests kept
(trigger_input_study):
  own    the player's own rate (half-life 180 d, shrunk to the field)
  str    strength: log rank + log HLTV points, own team and opponent
  form   the teams' 90-day map win rates
  opp    what this opponent concedes on the trigger (vs the field)
  map    the map (one effect per map)
  pmap   the player's own rate on this map vs overall (shrunk)
  pform  the player's last ~30 days vs long-run
Triggers that nothing beat the own rate on (luck + identity) use own + str.

Run by hand for the comparison against the flat per-player rate:
  python -m backend.services.trigger_model [test months]
"""
from __future__ import annotations

import datetime as dt
import json
import re
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

# (key, engine booster id or None, kind, feature groups)
LUCK = ("own", "str")
FULL = ("own", "str", "form", "opp", "map", "pmap", "pform")
TRIGGERS = [
    ("pistol", 0, "b", LUCK), ("bottom", 1, "b", LUCK), ("clutch", 2, "b", LUCK), ("top", 3, "b", LUCK),
    ("avenger", 4, "b", LUCK), ("bait", 5, "b", LUCK), ("rambo", 6, "b", LUCK), ("flash", 7, "b", FULL),
    ("mc", 8, "b", FULL), ("kobe", 9, "b", FULL), ("saver", 10, "b", FULL), ("assist", 11, "b", FULL),
    ("aim", 12, "b", LUCK), ("quad", 13, "b", LUCK), ("carry", 14, "b", LUCK), ("fodder", 15, "b", FULL),
    ("farmer", 16, "b", FULL),
    ("awp", None, "r", FULL), ("support", None, "r", FULL), ("entry", None, "r", FULL),
    ("hs", None, "r", FULL), ("multi", None, "r", FULL), ("eco", None, "r", FULL),
]
KEYS = [t[0] for t in TRIGGERS]
NB = sum(1 for t in TRIGGERS if t[2] == "b")
NT = len(TRIGGERS)
# role tiers (HLTV: above hi = 5, from lo = 2, else -2; Camper is not here)
ROLE_TIERS = {"awp": (0.35, 0.20), "support": (0.25, 0.17), "entry": (0.15, 0.08), "hs": (0.60, 0.50), "multi": (0.20, 0.14), "eco": (0.07, 0.02)}
BOOSTER_LABEL = {
    "pistol": "Best pistol round", "bottom": "Bottom of scoreboard", "clutch": "Clutch", "top": "Top of scoreboard",
    "avenger": "Avenger", "bait": "Bait", "rambo": "Rambo", "flash": "Flash", "mc": "Mister consistent", "kobe": "Kobe",
    "saver": "Saver", "assist": "Assist", "aim": "Aim bot", "quad": "Quad", "carry": "Carry", "fodder": "Cannon fodder",
    "farmer": "Farmer", "awp": "Main AWP", "support": "Support", "entry": "Entry Fragger", "hs": "HS Machine",
    "multi": "Multi Fragger", "eco": "Eco Friendly",
}


def norm(s: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


class EW:
    """Exponentially weighted sums (value per trigger), decayed by day."""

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
    return (wy + k * prior) / (w + k), w[0]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def map_targets(s: Dict[str, Any], rounds: int, aim: bool, top: bool, bottom: bool) -> np.ndarray:
    g = lambda k: float(s.get(k) or 0)  # noqa: E731
    R = max(1.0, float(rounds))
    kills = g("kills")
    return np.array([
        g("best_pistol") > 0, bottom, g("clutches_won_hltv") >= 1, top, g("trade_kills") >= 4, g("traded_deaths") >= 4,
        g("rambo_kills") >= 1, g("page_flash_assists") >= 4, g("kast_rounds") / R >= 0.85, g("grenade_kills") >= 1,
        g("saved_lost_rounds") >= 3, g("page_damage_assists") >= 4, aim, g("quad_rounds") >= 1, kills >= 20,
        R - g("deaths") <= 5, g("smg_kills") >= 3,
        g("awp_kills") / R, g("support_rounds") / R, g("page_opening_kills") / R,
        g("hs_kills") / kills if kills else np.nan, g("multi_kill_rounds") / R, (g("smg_kills") + g("shotgun_kills")) / R,
    ], float)


def _scoreboard_key(s: Dict[str, Any]):
    """HLTV's own-team scoreboard order: kills, then assists, then fewer deaths."""
    a = float(s.get("page_damage_assists") or 0) + float(s.get("page_flash_assists") or 0)
    return (float(s.get("kills") or 0), a, -float(s.get("deaths") or 0))


def build(conn) -> Dict[str, Any]:
    """Every demo player-map in date order with its pre-match inputs (from
    data before that day only) and its outcomes, plus the per-match rows the
    comparison needs."""
    from backend.services.rating_model_study import _load_matches, _rank_val, match_maps

    demo = defaultdict(dict)  # (match, map) -> {pid: (stats, rounds)}
    for r in conn.execute("SELECT match_id, map_name, player_id, rounds, stats_json FROM demo_map_stats WHERE player_id IS NOT NULL"):
        demo[(int(r[0]), norm(r[1]))][int(r[2])] = (json.loads(r[4]), int(r[3] or 0))
    matches = _load_matches(conn)
    pts = {int(r[0]): (r[1], r[2]) for r in conn.execute("SELECT match_id, hltv_points_1, hltv_points_2 FROM hltv_results")}
    demo_mids = {k[0] for k in demo}
    maps_all = sorted({k[1] for k in demo})

    base = defaultdict(lambda: EW(NT, 180.0))
    form = defaultdict(lambda: EW(NT, 30.0))
    pmap = defaultdict(lambda: EW(NT, 365.0))
    conc = defaultdict(lambda: EW(NT, 180.0))  # conc[team] = what players facing the team produce
    team_win = defaultdict(lambda: EW(1, 90.0))
    glob = EW(NT, 365.0)
    # the flat rate: per player per match, triggered on any map (boosters) /
    # per-round rate over the series (roles), last 180 days
    flat_hist = defaultdict(list)  # pid -> [(dn, match vector)]

    F = defaultdict(list)
    for m in matches:
        dn = m["date"].toordinal()
        p1, p2 = pts.get(m["match_id"], (None, None))
        hpts = {m["team1"]: p1, m["team2"]: p2}
        pend = []
        series = defaultdict(list)  # pid -> [map target vectors]
        series_rounds = defaultdict(list)
        for name, sc1, sc2, by_team in match_maps(m):
            nm = norm(name)
            rounds = sc1 + sc2
            if rounds < 13:
                continue
            for tname in by_team:
                won = (sc1 > sc2) if tname == m["team1"] else (sc2 > sc1)
                pend.append(("t", m["key"][tname], float(won)))
            dmap = demo.get((m["match_id"], nm)) if m["match_id"] in demo_mids else None
            if not dmap:
                continue
            hsr = {pid: float(s.get("hs_kills") or 0) / float(s["kills"]) for pid, (s, _) in dmap.items() if s.get("kills")}
            best = max(hsr.values()) if hsr else None
            gw, gwy = glob.at(dn)
            prior = np.where(gw > 0, (gwy + 0.5 * (np.arange(NT) < NB)) / (gw + 1.0), 0.2)
            for tname, ps in by_team.items():
                mine = {int(p["player_id"]): dmap[int(p["player_id"])] for p in ps if int(p["player_id"]) in dmap}
                if len(mine) < 4:
                    continue
                order = sorted(mine, key=lambda pid: _scoreboard_key(mine[pid][0]))
                topk, botk = _scoreboard_key(mine[order[-1]][0]), _scoreboard_key(mine[order[0]][0])
                opp = m["team2"] if tname == m["team1"] else m["team1"]
                orank, srank = _rank_val(m["rank"].get(opp)), _rank_val(m["rank"].get(tname))
                opts, spts = float(hpts.get(opp) or 0), float(hpts.get(tname) or 0)
                tk, okey = m["key"][tname], m["key"][opp]
                sw, swy = team_win[tk].at(dn); ow, owy = team_win[okey].at(dn)
                s_form = float((swy[0] + 2.5) / (sw[0] + 5)); o_form = float((owy[0] + 2.5) / (ow[0] + 5))
                oc, _ = shrink(conc[okey], dn, prior, 30.0)
                for pid, (s, rds) in mine.items():
                    k = _scoreboard_key(s)
                    y = map_targets(s, rds or rounds, best is not None and pid in hsr and hsr[pid] == best, k == topk, k == botk)
                    pb, nmaps = shrink(base[pid], dn, prior, 10.0)
                    pf, _ = shrink(form[pid], dn, pb, 8.0)
                    pm, _ = shrink(pmap[(pid, nm)], dn, pb, 10.0)
                    hist = [v for d0, v in flat_hist[pid] if dn - 180 <= d0 < dn]
                    flat = np.nanmean(np.array(hist), axis=0) if len(hist) else np.full(NT, np.nan)
                    F["dn"].append(dn); F["mid"].append(m["match_id"]); F["pid"].append(pid); F["bo"].append(m["bo"])
                    F["n"].append(nmaps); F["y"].append(y); F["rounds"].append(rds or rounds)
                    F["pb"].append(pb); F["pf"].append(pf); F["pm"].append(pm); F["oc"].append(oc); F["prior"].append(prior)
                    F["orank"].append(orank); F["srank"].append(srank); F["opts"].append(opts); F["spts"].append(spts)
                    F["sform"].append(s_form); F["oform"].append(o_form); F["map"].append(maps_all.index(nm))
                    F["flat"].append(flat); F["flat_n"].append(len(hist))
                    series[pid].append(y); series_rounds[pid].append(rds or rounds)
                    pend.append(("p", pid, nm, okey, y))
        for pid, ys in series.items():
            Y = np.array(ys); W = np.array(series_rounds[pid], float)
            v = np.empty(NT)
            v[:NB] = Y[:, :NB].max(axis=0)  # triggered on any map of the match
            for j in range(NB, NT):
                ok = ~np.isnan(Y[:, j])
                v[j] = np.average(Y[ok, j], weights=W[ok]) if ok.any() else np.nan
            flat_hist[pid].append((dn, v))
        for it in pend:
            if it[0] == "p":
                _, pid, nm, okey, y = it
                w = (~np.isnan(y)).astype(float); y0 = np.nan_to_num(y)
                base[pid].add(dn, y0, w); form[pid].add(dn, y0, w); pmap[(pid, nm)].add(dn, y0, w)
                conc[okey].add(dn, y0, w); glob.add(dn, y0, w)
            else:
                team_win[it[1]].add(dn, np.array([it[2]]), np.ones(1))
    A = {k: np.array(v) for k, v in F.items()}
    A["maps_all"] = maps_all
    return A


def design(A: Dict[str, Any], ti: int, groups=None) -> np.ndarray:
    groups = groups or TRIGGERS[ti][3]
    binary = TRIGGERS[ti][2] == "b"
    tr = logit if binary else (lambda v: v)
    b0 = tr(A["pb"][:, ti])
    cols = {
        "own": [b0],
        "str": [np.log(A["orank"]), np.log(A["srank"]), np.log1p(A["opts"]), np.log1p(A["spts"])],
        "form": [A["sform"], A["oform"]],
        "opp": [tr(A["oc"][:, ti]) - tr(A["prior"][:, ti])],
        "map": [(A["map"] == i).astype(float) for i in range(1, len(A["maps_all"]))],
        "pmap": [tr(A["pm"][:, ti]) - b0],
        "pform": [tr(A["pf"][:, ti]) - b0],
    }
    return np.column_stack([c for g in groups for c in cols[g]])


def fit_predict(A: Dict[str, Any], ti: int, train, test, groups=None) -> np.ndarray:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    X = design(A, ti, groups)
    y = A["y"][:, ti]
    tr = train & ~np.isnan(y)
    if TRIGGERS[ti][2] == "b":
        return LogisticRegression(max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[test])[:, 1]
    return np.clip(LinearRegression().fit(X[tr], y[tr]).predict(X[test]), 0, None)
