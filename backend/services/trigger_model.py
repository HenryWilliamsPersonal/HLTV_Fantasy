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
  the app    HLTV's published rate (players.boosters_json / roles_json, or
             the live feed); where the app uses the model: see "production"
HLTV's rate is a fixed OFFSET (used as published, never re-weighted); the
model only learns adjustments on top of it, the SAME inputs for every target:
  str    both teams' HLTV ranks and points        (shared, all players)
  form   both teams' recent map win rate          (shared, all players)
  pmap   the player's own rate on this map vs all his maps
  popp   the player's own rate against this opponent tier vs his overall
Both player inputs are shrunk toward his overall rate by n / (n + K), so a
player with little data sits at the shared effect and his own numbers count
more as his matches build up. All coefficients 0 = HLTV's rate exactly.
"""
from __future__ import annotations

import bisect
import json
import logging
import os
import pickle
import re
import threading
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

log = logging.getLogger(__name__)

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
K_PLAYER = 20.0  # shrinkage of the player's own map / opponent-tier rates (matches)
TIERS = (10, 30)  # opponent rank tiers: 1-10, 11-30, 31+
# penalty on the adjustments (standardised inputs): strong, so an input that
# does not pay its way stays near 0 and the target stays at HLTV's rate
# (swept 1-3000 over Mar-Nov 2026: 1000 = no target worse than HLTV)
L2 = 1000.0
LABEL = {**{b[0]: b[2] for b in BOOSTERS}, **{f"{r[0]}_{t}": f"{r[2]} ({t})" for r in ROLES for t in ("max", "small")}}


def opp_tier(rank: float) -> int:
    return sum(rank > t for t in TIERS)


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


def build(conn, with_state: bool = False):
    """One row per player per demo match (date order) with its outcomes and
    every input, each from data before that day only. with_state: also every
    player's and team's inputs as of today (the production predictor's), as
    (rows, state)."""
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

    hist_d = defaultdict(list); hist_v = defaultdict(list)  # pid -> dates / match target vectors (base window)
    own = defaultdict(lambda: EW(NT, 180.0))
    ptier = defaultdict(lambda: EW(NT, 365.0))  # (pid, opponent tier) -> match-level target values
    pmap = defaultdict(lambda: EW(NT, 365.0))   # (pid, map) -> MAP-level target values
    pall = defaultdict(lambda: EW(NT, 365.0))   # pid -> map-level, all maps
    team_win = defaultdict(lambda: EW(1, 90.0))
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
            pa = shrink(pall[pid], dn, prior, 10.0)
            pm = np.mean([shrink(pmap[(pid, nm)], dn, pa, K_PLAYER) for nm in d["maps"]], axis=0)
            orank = _rank_val(m["rank"].get(opp))
            tier = opp_tier(orank)
            pt = shrink(ptier[(pid, tier)], dn, ob, K_PLAYER)
            sw, swy = team_win[m["key"][t]].at(dn); ow, owy = team_win[m["key"][opp]].at(dn)
            F["dn"].append(dn); F["mid"].append(m["match_id"]); F["pid"].append(pid); F["bo"].append(int(m["bo"]))
            F["n"].append(n); F["y"].append(y)
            F["base"].append(np.concatenate([base_b, base[NB:]])); F["own"].append(ob)
            F["pmap"].append(pm); F["pall"].append(pa); F["popp"].append(pt)
            F["orank"].append(orank); F["srank"].append(_rank_val(m["rank"].get(t)))
            F["opts"].append(float(hpts.get(opp) or 0)); F["spts"].append(float(hpts.get(t) or 0))
            F["sform"].append(float((swy[0] + 2.5) / (sw[0] + 5))); F["oform"].append(float((owy[0] + 2.5) / (ow[0] + 5)))
            pending.append((pid, y, map_y, d["maps"], tier))
        for pid, y, map_y, maps_, tier in pending:
            w = (~np.isnan(y)).astype(float); y0 = np.nan_to_num(y)
            hist_d[pid].append(dn); hist_v[pid].append(y)
            own[pid].add(dn, y0, w); ptier[(pid, tier)].add(dn, y0, w); glob.add(dn, y0, w)
            for my, nm in zip(map_y, maps_):
                mw = (~np.isnan(my)).astype(float); m0 = np.nan_to_num(my)
                pmap[(pid, nm)].add(dn, m0, mw); pall[pid].add(dn, m0, mw)
        for k, w in team_updates:
            team_win[k].add(dn, np.array([w]), np.ones(1))
    A = {k: np.array(v) for k, v in F.items()}
    if not with_state:
        return A
    import datetime as dt

    today = dt.date.today().toordinal()
    gw, gwy = glob.at(today)
    prior = np.where(gw > 0, (gwy + 0.5) / (gw + 1.0), 0.3)
    maps_of = defaultdict(list)
    for (pid, nm) in pmap:
        maps_of[pid].append(nm)
    players: Dict[int, Dict[str, np.ndarray]] = {}
    for pid in own:
        ob = shrink(own[pid], today, prior, 10.0)
        pa = shrink(pall[pid], today, prior, 10.0)
        # the map is not known before the match: his deviation over his own map mix
        dev, wsum = np.zeros(NT), np.zeros(NT)
        for nm in maps_of.get(pid, []):
            w, _wy = pmap[(pid, nm)].at(today)
            dev += w * (logit(shrink(pmap[(pid, nm)], today, pa, K_PLAYER)) - logit(pa)); wsum += w
        tiers = np.array([logit(shrink(ptier[(pid, t)], today, ob, K_PLAYER)) - logit(ob) if (pid, t) in ptier else np.zeros(NT)
                          for t in range(len(TIERS) + 1)])
        players[int(pid)] = {"pmap": np.where(wsum > 0, dev / np.maximum(wsum, 1e-9), 0.0), "popp": tiers}
    teams = {}
    for key, ew in team_win.items():
        w, wy = ew.at(today)
        teams[key] = float((wy[0] + 2.5) / (w[0] + 5))
    return A, {"players": players, "teams": teams}


def offset(A: Dict[str, Any], ti: int, base_override: Optional[np.ndarray] = None) -> np.ndarray:
    """HLTV's rate on the logit scale: the model's fixed starting point."""
    base = A["base"][:, ti] if base_override is None else base_override
    return logit(np.clip(base, 0.005, 0.995))


def design(A: Dict[str, Any], ti: int) -> np.ndarray:
    """The adjustment inputs (HLTV's rate itself is the offset, not a column):
    a shift, str (4), form (2), pmap, popp -- _predict builds the same row."""
    lg = lambda v: logit(v[:, ti])  # noqa: E731
    return np.column_stack([
        np.ones(len(A["dn"])),
        np.log(A["orank"]), np.log(A["srank"]), np.log1p(A["opts"]), np.log1p(A["spts"]),
        A["sform"], A["oform"],
        lg(A["pmap"]) - lg(A["pall"]),
        lg(A["popp"]) - lg(A["own"]),
    ])


class OffsetLogit:
    """Logistic regression with a fixed offset: p = sigmoid(offset + X w),
    L2 penalty on w (columns standardised). w = 0 gives back the offset."""

    def fit(self, X, y, off, l2: float = L2):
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


def walk_forward(A, ti: int, months, min_n: int = 8, base_override=None) -> np.ndarray:
    """Predictions for the rows of `months`, each month fitted on the rows before it."""
    import datetime as dt

    dn, y = A["dn"], A["y"][:, ti]
    X = design(A, ti)
    off = offset(A, ti)
    off_te = offset(A, ti, base_override) if base_override is not None else off
    out = np.full(len(dn), np.nan)
    ok = ~np.isnan(y) & (A["n"] >= min_n)
    for mo in months:
        a = mo.toordinal(); b = ((mo.replace(day=28) + dt.timedelta(days=4)).replace(day=1)).toordinal()
        tr = ok & (dn < a); te = ok & (dn >= a) & (dn < b)
        if not te.any() or tr.sum() < 300 or len(np.unique(y[tr])) < 2:
            continue
        out[te] = OffsetLogit().fit(X[tr], y[tr], off[tr], L2).predict(X[te], off_te[te])
    return out


# ------------------------------------------------------------------ production
# Trained nightly on every row (scheduler, after the rating model) and kept in
# memory and in .runtime/trigger_model.pkl, keyed by the data it saw. The app
# never calls it match by match: a bake's player rows get the model's rates
# against the event's field (attach_event_rates, frozen with the input
# snapshot; HLTV's own rates stay on the row as hltv_boosters_json /
# hltv_roles_json), and the engine's player states read those rows
# (event_overrides). A known opponent (My Team's next match) uses pair_row;
# HLTV's live feed (booster advisor) uses adjust_rates.
MODEL_VERSION = 1
_LOCK = threading.RLock()
_STATE: Dict[str, Any] = {}
_ROLE_IDX = [r[1] for r in ROLES]


def _runtime_path() -> str:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, ".runtime", "trigger_model.pkl")


def signature(conn=None) -> Dict[str, int]:
    from backend.data.db import connect

    own = conn is None
    conn = conn or connect()
    try:
        d = conn.execute("SELECT COUNT(*), COALESCE(MAX(match_id), 0) FROM demo_map_stats").fetchone()
        r = conn.execute("SELECT COUNT(*), COALESCE(MAX(match_id), 0) FROM hltv_results WHERE map_player_stats_json IS NOT NULL").fetchone()
    finally:
        if own:
            conn.close()
    return {"demo_rows": int(d[0] or 0), "demo_last": int(d[1] or 0), "scoreboards": int(r[0] or 0), "last_match": int(r[1] or 0), "version": MODEL_VERSION}


def train(conn=None) -> Dict[str, Any]:
    """Fit every target on every row, keep each player's and team's inputs as
    of today, store it in memory and on disk."""
    from backend.data.db import connect

    t0 = time.time()
    own = conn is None
    conn = conn or connect()
    try:
        sig = signature(conn)
        A, state = build(conn, with_state=True)
    finally:
        if own:
            conn.close()
    fits = []
    ok_n = A["n"] >= 8
    for ti in range(NT):
        y = A["y"][:, ti]
        ok = ok_n & ~np.isnan(y)
        m = OffsetLogit().fit(design(A, ti)[ok], y[ok], offset(A, ti)[ok], L2)
        fits.append((m.mu, m.sd, m.w))
    state.update({"fits": fits, "signature": sig, "trained_at": time.time(), "rows": int(ok_n.sum()), "elapsed": round(time.time() - t0, 1)})
    with _LOCK:
        _STATE.clear()
        _STATE.update(state)
    try:
        path = _runtime_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(state, fh, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:  # noqa: BLE001 - the in-memory model still serves
        log.warning("Could not store the trigger model", exc_info=True)
    return summary()


def summary() -> Dict[str, Any]:
    with _LOCK:
        if not _STATE.get("fits"):
            return {"loaded": False}
        return {"loaded": True, "trained_at": _STATE.get("trained_at"), "rows": _STATE.get("rows"),
                "players": len(_STATE.get("players") or {}), "signature": dict(_STATE.get("signature") or {}), "elapsed": _STATE.get("elapsed")}


def ensure(force: bool = False) -> Dict[str, Any]:
    """Load the stored model, or train when there is none, the data changed
    since, or on request."""
    with _LOCK:
        now = signature()
        if not force:
            if not _STATE.get("fits"):
                try:
                    with open(_runtime_path(), "rb") as fh:
                        _STATE.update(pickle.load(fh))
                except Exception:  # noqa: BLE001 - none stored yet
                    pass
            then = dict(_STATE.get("signature") or {})
            if _STATE.get("fits") and all(int(then.get(k, -1)) == int(v) for k, v in now.items()):
                return {"trained": False, **summary()}
        return {"trained": True, **train()}


def loaded() -> bool:
    with _LOCK:
        return bool(_STATE.get("fits"))


_TEAM_CACHE: Dict[int, tuple] = {}
_TEAM_TTL_S = 300.0


def _team(tid: int, rank: Any = None) -> Dict[str, Any]:
    """Key, rank and HLTV points of a team as the predictor needs them (the
    given rank, e.g. a snapshot's, else the team's current one)."""
    from backend.services.rating_model_study import UNRANKED

    hit = _TEAM_CACHE.get(int(tid))
    if not hit or time.time() - hit[0] > _TEAM_TTL_S:
        from backend.data.db import connect
        from backend.services import team_strength

        try:
            prof = team_strength._team_profile(int(tid))
        except Exception:  # noqa: BLE001
            prof = {}
        conn = connect()
        try:
            row = conn.execute("SELECT hltv_points FROM teams WHERE team_id = ?", (int(tid),)).fetchone()
        finally:
            conn.close()
        hit = (time.time(), str(prof.get("key") or ""), prof.get("hltv_rank"), float((row[0] if row else 0) or 0))
        _TEAM_CACHE[int(tid)] = hit
    _t, key, own_rank, points = hit
    r = rank if rank is not None else own_rank
    try:
        r = float(r)
    except (TypeError, ValueError):
        r = UNRANKED
    if not 0 < r < 300:
        r = UNRANKED
    return {"key": key, "rank": r, "points": points}


def _base(boosters: Dict[int, float], roles: Dict[str, Any]) -> np.ndarray:
    """HLTV's rates as the targets' base (NaN where HLTV gives none)."""
    out = np.full(NT, np.nan)
    for j, (_k, bid, _l) in enumerate(BOOSTERS):
        if bid in boosters:
            out[j] = float(boosters[bid])
    for j, ridx in enumerate(_ROLE_IDX):
        rr = roles.get(str(ridx))
        if isinstance(rr, dict):
            mx, sm = float(rr.get("major") or 0), float(rr.get("minor") or 0)
            out[NB + 2 * j], out[NB + 2 * j + 1] = mx, min(1.0, mx + sm)
    return out


def _predict(pid: int, own: Dict[str, Any], opp: Dict[str, Any], base: np.ndarray) -> np.ndarray:
    """Per target: the booster's chance in a best-of-three / the role line's
    chance in the series, against this opponent; NaN where the base is NaN."""
    st = _STATE
    pl = st["players"].get(int(pid))
    tier = opp_tier(opp["rank"])
    shared = [1.0, np.log(opp["rank"]), np.log(own["rank"]), np.log1p(opp["points"]), np.log1p(own["points"]),
              st["teams"].get(own["key"], 0.5), st["teams"].get(opp["key"], 0.5)]
    out = np.full(NT, np.nan)
    for ti in range(NT):
        if base[ti] != base[ti]:
            continue
        mu, sd, w = st["fits"][ti]
        x = np.array(shared + ([float(pl["pmap"][ti]), float(pl["popp"][tier][ti])] if pl else [0.0, 0.0]))
        z = float(logit(np.clip(base[ti], 0.005, 0.995))) + float(((x - mu) / sd) @ w)
        out[ti] = 1.0 / (1.0 + np.exp(-z))
    return out


def _apply(boosters: Dict[int, float], roles: Dict[str, Any], p: np.ndarray) -> tuple:
    b2 = dict(boosters)
    for j, (_k, bid, _l) in enumerate(BOOSTERS):
        if p[j] == p[j]:
            b2[bid] = round(float(p[j]), 4)
    r2 = {k: (dict(v) if isinstance(v, dict) else v) for k, v in roles.items()}
    for j, ridx in enumerate(_ROLE_IDX):
        mx, sm = p[NB + 2 * j], p[NB + 2 * j + 1]
        if mx == mx and isinstance(r2.get(str(ridx)), dict):
            r2[str(ridx)].update({"major": round(float(mx), 4), "minor": round(max(0.0, float(sm) - float(mx)), 4)})
    return b2, r2


def _hltv_rates(row: Dict[str, Any]) -> tuple:
    """HLTV's own rates of a player row (kept apart once the model adjusted it)."""
    def load(v):
        try:
            return json.loads(v) if isinstance(v, str) else (v or {})
        except ValueError:
            return {}

    b = load(row.get("hltv_boosters_json", row.get("boosters_json")))
    r = load(row.get("hltv_roles_json", row.get("roles_json")))
    boosters = {}
    for k, v in (b if isinstance(b, dict) else {}).items():
        try:
            boosters[int(k)] = float(v)
        except (TypeError, ValueError):
            continue
    return boosters, (r if isinstance(r, dict) else {})


def _set(row: Dict[str, Any], boosters: Dict[int, float], roles: Dict[str, Any]) -> None:
    row.setdefault("hltv_boosters_json", row.get("boosters_json"))
    row.setdefault("hltv_roles_json", row.get("roles_json"))
    row["boosters_json"] = json.dumps({str(k): v for k, v in boosters.items()})
    row["roles_json"] = json.dumps(roles)


def attach_event_rates(player_rows_by_id: Dict[int, dict], team_of_player: Dict[int, int], team_rank_by_id: Dict[int, int]) -> int:
    """Give every player row the model's rates against the event's field (the
    mean over the other teams of team_rank_by_id). Returns how many rows."""
    if not loaded():
        try:
            ensure()
        except Exception:  # noqa: BLE001
            log.warning("Trigger model unavailable; valuations keep HLTV's rates", exc_info=True)
            return 0
        if not loaded():
            return 0
    teams = {int(t): _team(int(t), r) for t, r in team_rank_by_id.items()}
    done = 0
    with _LOCK:
        for pid, row in player_rows_by_id.items():
            own = team_of_player.get(int(pid))
            if own is None or int(own) not in teams:
                continue
            boosters, roles = _hltv_rates(row)
            base = _base(boosters, roles)
            opps = [t for t in teams if t != int(own)]
            if np.isnan(base).all() or not opps:
                continue
            p = np.mean([_predict(int(pid), teams[int(own)], teams[o], base) for o in opps], axis=0)
            _set(row, *_apply(boosters, roles, p))
            done += 1
    return done


def pair_row(row: Dict[str, Any], own_tid: int, opp_tid: int, ranks: Optional[Dict[int, int]] = None) -> Dict[str, Any]:
    """A copy of the player row with the model's rates against one opponent."""
    if not row or not loaded():
        return row
    try:
        boosters, roles = _hltv_rates(row)
        base = _base(boosters, roles)
        if np.isnan(base).all():
            return row
        ranks = ranks or {}
        own, opp = _team(own_tid, ranks.get(int(own_tid))), _team(opp_tid, ranks.get(int(opp_tid)))
        with _LOCK:
            p = _predict(int(row["player_id"]), own, opp, base)
        out = dict(row)
        _set(out, *_apply(boosters, roles, p))
        return out
    except Exception:  # noqa: BLE001 - HLTV's rates still serve
        log.warning("Trigger model pair rates failed", exc_info=True)
        return row


def adjust_rates(pid: int, own_tid: int, opp_tids: List[int], boosters: Dict[int, float]) -> Dict[int, float]:
    """HLTV booster rates (the live feed's) against the field of opp_tids."""
    opps = [int(o) for o in opp_tids if int(o) != int(own_tid)]
    if not boosters or not opps or not loaded():
        return boosters
    try:
        base = _base(boosters, {})
        own = _team(own_tid)
        teams = [_team(o) for o in opps]
        with _LOCK:
            p = np.mean([_predict(int(pid), own, t, base) for t in teams], axis=0)
        return _apply(boosters, {}, p)[0]
    except Exception:  # noqa: BLE001
        log.warning("Trigger model live rates failed", exc_info=True)
        return boosters


# The engine builds player states from the players table; inside a bake for
# an event (event_rosters.for_event) they take the event's snapshot rows'
# model rates instead, so states, roles and booster plans agree.
_EVENT_CACHE: Dict[int, tuple] = {}
_EVENT_TTL_S = 30.0


def forget(event_id: int) -> None:
    _EVENT_CACHE.pop(int(event_id), None)


def event_overrides(event_id: Optional[int]) -> Dict[int, tuple]:
    """{player id: (boosters obj, roles obj)} from the event's input snapshot
    rows the model adjusted; {} when there are none."""
    if event_id is None:
        return {}
    hit = _EVENT_CACHE.get(int(event_id))
    if hit and time.time() - hit[0] < _EVENT_TTL_S:
        return hit[1]
    out: Dict[int, tuple] = {}
    try:
        from backend.routes.groups import _INPUT_SNAPSHOT

        snap = _INPUT_SNAPSHOT.load(key=int(event_id))
        for pid, row in (((snap or {}).get("result") or {}).get("players") or {}).items():
            if row and "hltv_boosters_json" in row:
                out[int(pid)] = (json.loads(row.get("boosters_json") or "{}"), json.loads(row.get("roles_json") or "{}"))
    except Exception:  # noqa: BLE001
        log.warning("Could not read the event's model rates", exc_info=True)
    _EVENT_CACHE[int(event_id)] = (time.time(), out)
    return out
