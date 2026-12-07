"""HLTV Top 20 players of the year: predict the list and pick the entry that
scores the most in HLTV's prediction game.

The game: an ordered list of 20 players; a player in the exact position
scores 5, one within two positions of it scores 3, anything else 0
(max 100). Only the top three of ~25k entries win.

The model: HLTV's committee ranks on statistics at tiered events (rating
in context: big matches, best opponents, biggest events), MVP/EVP awards,
placements and sample size. Each player's year is reduced to a few
event-weighted numbers from the stored per-map scoreboards, and a
Plackett-Luce ranking model (score + Gumbel noise = a sampled ranking) is
fitted on HLTV's published 2024 and 2025 lists. Sampled rankings give each
player's chance of every position, and the entry is the assignment of 20
players to positions with the most expected points (exact: 5 x P(pos),
near: 3 x P(within 2)).

Ratings are taken relative to the field at the same event, which keeps
HLTV's switch from Rating 2.1 to 3.0 (August 2025) out of the numbers.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------- events
# HLTV's own tier lists (published with each year's final list). 2026's is
# not out yet: it follows 2025's pattern (Majors on top, Katowice's slot =
# Krakow, Cologne itself is a Major this year).
TIERS = ("major", "super", "elite", "big", "medium")

EVENT_TIERS: Dict[int, Dict[str, str]] = {
    2024: {
        "pgl-cs2-major-copenhagen-2024": "major",
        "perfect-world-shanghai-major-2024": "major",
        "iem-katowice-2024": "super",
        "iem-cologne-2024": "super",
        "blast-premier-spring-final-2024": "elite",
        "blast-premier-fall-final-2024": "elite",
        "blast-premier-world-final-2024": "elite",
        "iem-chengdu-2024": "big",
        "esl-pro-league-season-19": "big",
        "iem-dallas-2024": "big",
        "esports-world-cup-2024": "big",
        "esl-pro-league-season-20": "big",
        "iem-rio-2024": "big",
        "betboom-dacha-belgrade-2024": "medium",
        "yalla-compass-2024": "medium",
        "betboom-dacha-belgrade-season-2": "medium",
    },
    2025: {
        "blasttv-austin-major-2025": "major",
        "starladder-budapest-major-2025": "major",
        "iem-katowice-2025": "super",
        "iem-cologne-2025": "super",
        "iem-chengdu-2025": "elite",
        "blast-open-lisbon-2025": "elite",
        "esports-world-cup-2025": "big",
        "esl-pro-league-season-22": "big",
        "esl-pro-league-season-21": "big",
        "iem-melbourne-2025": "big",
        "iem-dallas-2025": "big",
        "blast-rivals-2025-season-2": "big",
        "blast-rivals-2025-season-1": "big",
        "blast-open-london-2025": "big",
        "blast-bounty-2025-season-1": "big",
        "blast-bounty-2025-season-1-finals": "big",
        "blast-bounty-2025-season-2": "big",
        "blast-bounty-2025-season-2-finals": "big",
        "fissure-playground-2": "big",
        "pgl-astana-2025": "big",
        "pgl-cluj-napoca-2025": "big",
        "pgl-bucharest-2025": "big",
        "thunderpick-world-championship-2025": "medium",
        "fissure-playground-1": "medium",
        "pgl-masters-bucharest-2025": "medium",
        "cs-asia-championships-2025": "medium",
    },
    2026: {
        "iem-cologne-major-2026": "major",
        "pgl-major-singapore-2026": "major",
        "iem-krakw-2026": "super",
        "blast-open-rotterdam-2026": "elite",
        "blast-open-porto-2026": "elite",
        "iem-beijing-2026": "elite",
        "esports-world-cup-2026": "big",
        "pgl-cluj-napoca-2026": "big",
        "esl-pro-league-season-23-stage-2": "big",
        "esl-pro-league-season-23-finals": "big",
        "esl-pro-league-season-24": "big",
        "iem-rio-2026": "big",
        "iem-atlanta-2026": "big",
        "pgl-astana-2026": "big",
        "pgl-bucharest-2026": "big",
        "blast-rivals-2026-season-1": "big",
        "blast-rivals-2026-season-2": "big",
        "blast-bounty-2026-season-1": "big",
        "blast-bounty-2026-season-1-finals": "big",
        "blast-bounty-2026-season-2": "big",
        "blast-bounty-2026-season-2-finals": "big",
        "fissure-playground-3": "big",
        "pgl-masters-bucharest-2026": "medium",
        "thunderpick-world-championship-2026": "medium",
        "cs-asia-championships-2026": "medium",
        "starladder-starseries-fall-2026": "medium",
    },
}

# Event-slug groups that are one event for placements (a finals sub-event
# continues its season's event).
def _event_key(slug: str) -> str:
    return slug[:-len("-finals")] if slug.endswith("-finals") else slug


# ---------------------------------------------------------------- lists
# HLTV's published lists (nicknames as on the scoreboards).
LISTS: Dict[int, List[str]] = {
    2024: ["donk", "m0NESY", "ZywOo", "NiKo", "jL", "sh1ro", "flameZ", "broky", "b1t", "frozen",
           "w0nderful", "malbsMd", "Spinx", "xertioN", "XANTARES", "iM", "Jimpphat", "ropz", "EliGE", "torzsi"],
    2025: ["ZywOo", "donk", "ropz", "m0NESY", "sh1ro", "molodoy", "flameZ", "frozen", "KSCERATO", "Spinx",
           "Twistzz", "mezii", "Senzu", "XANTARES", "YEKINDAR", "xertioN", "torzsi", "NiKo", "iM", "b1t"],
}

EXACT, NEAR, NEAR_RANGE = 5, 3, 2


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (s or "").lower()).strip("-")


def event_slug(url: str, team2: str) -> Optional[str]:
    tail = (url or "").rsplit("/", 1)[-1]
    if "-vs-" not in tail:
        return None
    rest = tail.split("-vs-", 1)[1]
    s2 = _slug(team2)
    if s2 and rest.startswith(s2 + "-"):
        return rest[len(s2) + 1:]
    # team slug differs from the stored name: find a known event suffix
    return rest


def _tier_of(slug: str, year: int) -> Optional[Tuple[str, str]]:
    tiers = EVENT_TIERS.get(year, {})
    if slug in tiers:
        return slug, tiers[slug]
    for ev, t in tiers.items():  # stored team name != URL team slug
        if slug.endswith("-" + ev):
            return ev, t
    return None


# ---------------------------------------------------------------- data
def load_maps(conn, year: int) -> List[dict]:
    """Every map of the year's tiered events: event, tier, date, teams,
    opponent ranks and each player's map rating."""
    out = []
    rows = conn.execute(
        "SELECT match_id, match_url, match_date, team1, team2, winner, hltv_rank_1, hltv_rank_2,"
        " map_player_stats_json FROM hltv_results WHERE substr(match_date,1,4)=?"
        " AND map_player_stats_json IS NOT NULL", (str(year),)).fetchall()
    for mid, url, d, t1, t2, win, r1, r2, mps in rows:
        slug = event_slug(url, t2)
        hit = _tier_of(slug, year) if slug else None
        if not hit:
            continue
        ev, tier = hit
        try:
            maps = json.loads(mps) or {}
        except Exception:
            continue
        for mname, players in maps.items():
            if not players:
                continue
            out.append({"match_id": mid, "date": d, "event": _event_key(ev), "tier": tier,
                        "team1": t1, "team2": t2, "winner": win,
                        "rank": {t1: r1, t2: r2}, "players": players})
    return out


def placements(maps: List[dict]) -> Dict[Tuple[str, str], float]:
    """(event, team) -> estimated final place from the match calendar: the
    final is the event's last match; other teams are placed by the date of
    their last match (later = deeper)."""
    by_ev = defaultdict(dict)  # event -> match_id -> (date, t1, t2, winner)
    for m in maps:
        by_ev[m["event"]][m["match_id"]] = (m["date"], m["team1"], m["team2"], m["winner"])
    place = {}
    for ev, matches in by_ev.items():
        last = {}
        for mid, (d, t1, t2, w) in matches.items():
            for t in (t1, t2):
                if t not in last or (d, mid) > last[t]:
                    last[t] = (d, mid)
        final_mid = max(matches, key=lambda k: (matches[k][0], k))
        fd, f1, f2, fw = matches[final_mid]
        order = sorted(last, key=lambda t: last[t], reverse=True)
        for t in order:
            if t in (f1, f2):
                place[(ev, t)] = 1.0 if t == fw else 2.0
        rest = [t for t in order if t not in (f1, f2)]
        # teams sharing a last-match date share the averaged place
        i = 0
        while i < len(rest):
            j = i
            while j < len(rest) and last[rest[j]][0] == last[rest[i]][0]:
                j += 1
            avg = 3 + (i + j - 1) / 2.0
            for t in rest[i:j]:
                place[(ev, t)] = avg
            i = j
    return place


# ---------------------------------------------------------------- features
FEATURES = ("rating", "rating_top", "rating_deep", "mvp", "evp", "place", "volume")


def player_features(maps: List[dict], tier_w: Dict[str, float], k_shrink: float = 25.0,
                    min_maps: int = 40, top_rank: int = 5) -> Tuple[List[int], Dict[int, str], np.ndarray]:
    """One row per player with min_maps maps at the tiered events.

    rating      tier-weighted mean of (map rating - event field mean)
    rating_top  same, maps against top-5 teams only
    rating_deep same, maps of teams that placed top 4 at that event,
                from the event's last two days (playoff/deciding matches)
    mvp / evp   tier-weighted count of awards by proxy: the best-rated
                player (8+ maps) of the event's top-2 teams / top-5 rated
                of the event's top-4 teams
    place       tier-weighted placement points (1st 1, 2nd .6, 3-4 .35, 5-8 .12)
    volume      log of the tier-weighted map count
    """
    place = placements(maps)
    ev_mean = defaultdict(lambda: [0.0, 0])
    ev_last = {}
    for m in maps:
        for p in m["players"]:
            r = p.get("rating")
            if r is None:
                continue
            ev_mean[m["event"]][0] += float(r)
            ev_mean[m["event"]][1] += 1
        ev_last[m["event"]] = max(ev_last.get(m["event"], ""), m["date"])
    mean = {e: s / max(n, 1) for e, (s, n) in ev_mean.items()}
    deep_dates = {}
    for e in ev_last:
        ds = sorted({m["date"] for m in maps if m["event"] == e})
        deep_dates[e] = set(ds[-2:])

    acc = defaultdict(lambda: defaultdict(float))
    names = {}
    per_ev = defaultdict(lambda: defaultdict(lambda: [0.0, 0, None]))  # ev -> pid -> [sum dev, n, team]
    tier_of_ev = {}
    for m in maps:
        e, w = m["event"], tier_w[m["tier"]]
        tier_of_ev[e] = m["tier"]
        for p in m["players"]:
            pid, r, team = p.get("player_id"), p.get("rating"), p.get("team")
            if pid is None or r is None:
                continue
            pid = int(pid)
            names[pid] = p.get("player") or names.get(pid, "")
            dev = float(r) - mean[e]
            opp = m["team2"] if team == m["team1"] else m["team1"]
            orank = m["rank"].get(opp) or 999
            a = acc[pid]
            a["n"] += 1
            a["wn"] += w
            a["wdev"] += w * dev
            if orank <= top_rank:
                a["wn_top"] += w
                a["wdev_top"] += w * dev
            if m["date"] in deep_dates[e] and place.get((e, team), 99) <= 4:
                a["wn_deep"] += w
                a["wdev_deep"] += w * dev
            pe = per_ev[e][pid]
            pe[0] += dev
            pe[1] += 1
            pe[2] = team

    for e, players in per_ev.items():
        w = tier_w[tier_of_ev[e]]
        ranked = sorted(((v[0] / v[1], pid, v[2]) for pid, v in players.items() if v[1] >= 8), reverse=True)
        top2 = [x for x in ranked if place.get((e, x[2]), 99) <= 2]
        top4 = [x for x in ranked if place.get((e, x[2]), 99) <= 4]
        if top2:
            acc[top2[0][1]]["mvp"] += w
        for x in top4[:5]:
            acc[x[1]]["evp"] += w
        seen = set()
        for pid, v in players.items():
            if pid in seen:
                continue
            seen.add(pid)
            pl = place.get((e, v[2]), 99)
            pts = 1.0 if pl <= 1 else .6 if pl <= 2 else .35 if pl <= 4.5 else .12 if pl <= 8.5 else 0.0
            acc[pid]["place"] += w * pts

    pids, rows = [], []
    for pid, a in acc.items():
        if a["n"] < min_maps:
            continue
        pids.append(pid)
        rows.append([
            a["wdev"] / (a["wn"] + k_shrink),
            a["wdev_top"] / (a["wn_top"] + k_shrink),
            a["wdev_deep"] / (a["wn_deep"] + k_shrink),
            a["mvp"], a["evp"], a["place"],
            math.log1p(a["wn"]),
        ])
    return pids, names, np.array(rows, dtype=float)


# picked by out-of-sample fit (2024 -> 2025 and back): a mild tier slope,
# rating against top-5 teams, shrinkage of 25 weighted maps
DEFAULT_TIER_W = {"major": 2.0, "super": 1.7, "elite": 1.4, "big": 1.1, "medium": 0.7}
TOP_RANK, K_SHRINK, L2 = 5, 25.0, 1.0


def build_year(conn, year: int, tier_w=None, **kw):
    tier_w = tier_w or DEFAULT_TIER_W
    maps = load_maps(conn, year)
    kw.setdefault("k_shrink", K_SHRINK)
    kw.setdefault("top_rank", TOP_RANK)
    pids, names, X = player_features(maps, tier_w, **kw)
    return pids, names, X


def label_positions(pids, names, year) -> Dict[int, int]:
    """player id -> published position (1-based) for the year's list."""
    lst = LISTS.get(year) or []
    by_name = {}
    for pid in pids:
        by_name.setdefault((names.get(pid) or "").lower(), pid)
    out = {}
    for pos, nick in enumerate(lst, 1):
        pid = by_name.get(nick.lower())
        if pid is not None:
            out[pid] = pos
    return out


# ---------------------------------------------------------------- model
def _pl_negloglik(beta, Z, order, l2):
    """Plackett-Luce: the top-20 chosen in order from the whole pool."""
    s = Z @ beta
    alive = np.ones(len(s), bool)
    nll = 0.0
    grad = np.zeros_like(beta)
    for i in order:
        si = s[alive]
        mx = si.max()
        e = np.exp(si - mx)
        den = e.sum()
        nll -= s[i] - (mx + math.log(den))
        p = e / den
        grad -= Z[i] - p @ Z[alive]
        alive[i] = False
    nll += l2 * beta @ beta
    grad += 2 * l2 * beta
    return nll, grad


def fit(years_data, l2=0.5):
    """years_data: list of (Z standardized, order of row indexes). Returns beta."""
    from scipy.optimize import minimize
    k = years_data[0][0].shape[1]

    def f(b):
        tot, g = 0.0, np.zeros(k)
        for Z, order in years_data:
            a, ga = _pl_negloglik(b, Z, order, 0.0)
            tot += a
            g += ga
        return tot + l2 * b @ b, g + 2 * l2 * b

    res = minimize(f, np.zeros(k), jac=True, method="L-BFGS-B")
    return res.x


def standardize(X, ref=None):
    mu, sd = (ref if ref is not None else (X.mean(0), X.std(0) + 1e-9))
    return (X - mu) / sd, (mu, sd)


def position_probs(scores, n_sims=20000, seed=0, size=20):
    """P(player i finishes at position k), k = 1..size, from Gumbel-perturbed
    scores (exact sampling of the Plackett-Luce model)."""
    rng = np.random.default_rng(seed)
    n = len(scores)
    P = np.zeros((n, size))
    for _ in range(max(1, n_sims // 2000)):
        g = scores[None, :] + rng.gumbel(size=(2000, n))
        top = np.argsort(-g, axis=1)[:, :size]
        for k in range(size):
            np.add.at(P[:, k], top[:, k], 1.0)
    return P / (max(1, n_sims // 2000) * 2000)


def best_entry(P) -> Tuple[List[int], float]:
    """The 20-player ordered entry with the most expected points: value of
    putting player i at slot k = 5 P(i at k) + 3 P(i within 2 of k, not k);
    an exact assignment over players x slots."""
    from scipy.optimize import linear_sum_assignment
    n, size = P.shape
    V = np.zeros((n, size))
    for k in range(size):
        lo, hi = max(0, k - NEAR_RANGE), min(size, k + NEAR_RANGE + 1)
        near = P[:, lo:hi].sum(1) - P[:, k]
        V[:, k] = EXACT * P[:, k] + NEAR * near
    rows, cols = linear_sum_assignment(-V)
    entry = [None] * size
    for r, c in zip(rows, cols):
        entry[c] = r
    return entry, float(V[rows, cols].sum())


def contest_score(entry_names: List[str], actual: List[str]) -> int:
    pos = {n.lower(): i for i, n in enumerate(actual)}
    pts = 0
    for k, n in enumerate(entry_names):
        a = pos.get((n or "").lower())
        if a is None:
            continue
        d = abs(a - k)
        pts += EXACT if d == 0 else NEAR if d <= NEAR_RANGE else 0
    return pts


# ---------------------------------------------------------------- prediction
TRAIN_YEARS = (2024, 2025)


def predict(conn, year: int, n_sims: int = 40000) -> dict:
    """The year's prediction: model fitted on every published list before it,
    each player's position odds, and the entry with the most expected points."""
    train = [y for y in TRAIN_YEARS if y < year and y in LISTS]
    built = {y: build_year(conn, y) for y in train + [year]}
    Xall = np.vstack([built[y][2] for y in train])
    _, ref = standardize(Xall)
    data = []
    for y in train:
        pids, names, X = built[y]
        Z, _ = standardize(X, ref)
        idx = {p: i for i, p in enumerate(pids)}
        lab = label_positions(pids, names, y)
        data.append((Z, [idx[p] for p, _ in sorted(lab.items(), key=lambda kv: kv[1])]))
    beta = fit(data, L2)
    pids, names, X = built[year]
    Z, _ = standardize(X, ref)
    s = Z @ beta
    P = position_probs(s, n_sims)
    entry, ev = best_entry(P)
    in20 = P.sum(1)
    players = []
    for i in np.argsort(-s):
        players.append({
            "player_id": int(pids[i]), "name": names[pids[i]], "score": float(s[i]),
            "p_top20": float(in20[i]),
            "p_pos": [round(float(x), 4) for x in P[i]],
            "features": {f: round(float(v), 4) for f, v in zip(FEATURES, X[i])},
        })
    pick = []
    for k, i in enumerate(entry):
        lo, hi = max(0, k - NEAR_RANGE), min(20, k + NEAR_RANGE + 1)
        pick.append({"position": k + 1, "player_id": int(pids[i]), "name": names[pids[i]],
                     "p_exact": float(P[i, k]), "p_near": float(P[i, lo:hi].sum() - P[i, k]),
                     "expected": float(EXACT * P[i, k] + NEAR * (P[i, lo:hi].sum() - P[i, k]))})
    return {"year": year, "trained_on": train, "weights": dict(zip(FEATURES, [round(float(b), 3) for b in beta])),
            "expected_points": ev, "entry": pick, "players": players[:60]}
