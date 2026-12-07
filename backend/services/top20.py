"""HLTV Top 20 players of the year: predict the list and pick the entry for
HLTV's prediction game.

The game: an ordered list of 20 players; a player in the exact position
scores 5, one within two positions of it scores 3, anything else 0
(max 100). ~25k entries, only the top three win (2025: 74, 74, 71), ties
drawn at random.

The model: HLTV's committee ranks players on their numbers at the year's
notable events (the events it gives MVP/EVP awards at), weighted by event
importance, with the awards themselves, placements and sample size. From
each year's award events (services/top20_history: HLTV's award lists, each
event's player table, its table against top-5 teams and its placements)
every player gets a handful of event-weighted numbers, and a
Plackett-Luce ranking model (score + Gumbel noise = a sampled ranking) is
fitted on HLTV's published lists. Ratings are taken relative to the event's
field, which keeps HLTV's rating versions (2.0, 2.1, 3.0) comparable.

The entry: sampled rankings are scenarios; the entry is the 20-player order
with the best chance of a winning total (WIN_SCORE or more), found by local
search over swaps and replacements, started from the expected-points
optimum (an exact players x positions assignment).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

EXACT, NEAR, NEAR_RANGE, SIZE = 5, 3, 2, 20
WIN_SCORE = 71  # 2025's third place

# HLTV's published lists (nicknames as HLTV writes them).
LISTS: Dict[int, List[str]] = {
    2018: ["s1mple", "device", "NiKo", "electronic", "dupreeh", "NAF", "Magisk", "gla1ve", "KRIMZ", "coldzera",
           "GuardiaN", "Twistzz", "Xyp9x", "oskar", "EliGE", "suNny", "autimatic", "rain", "ropz", "valde"],
    2019: ["ZywOo", "s1mple", "device", "EliGE", "Magisk", "electronic", "NAF", "Brehze", "Twistzz", "ropz",
           "NiKo", "woxic", "sergej", "Xyp9x", "jks", "dupreeh", "KRIMZ", "CeRq", "Brollan", "Ethan"],
    2020: ["ZywOo", "s1mple", "device", "NiKo", "electronic", "blameF", "ropz", "EliGE", "dupreeh", "syrsoN",
           "Magisk", "stavn", "huNter-", "yuurih", "Brollan", "HEN1", "KRIMZ", "KSCERATO", "jks", "Brehze"],
    2021: ["s1mple", "ZywOo", "NiKo", "sh1ro", "Ax1Le", "HObbit", "electronic", "YEKINDAR", "b1t", "Jame",
           "device", "huNter-", "blameF", "NAF", "KSCERATO", "stavn", "Twistzz", "ropz", "EliGE", "broky"],
    2022: ["s1mple", "ZywOo", "sh1ro", "Ax1Le", "NiKo", "broky", "m0NESY", "ropz", "KSCERATO", "stavn",
           "Twistzz", "blameF", "rain", "huNter-", "YEKINDAR", "b1t", "frozen", "Spinx", "yuurih", "Jame"],
    2023: ["ZywOo", "NiKo", "ropz", "m0NESY", "Spinx", "SunPayus", "s1mple", "sh1ro", "stavn", "broky",
           "device", "frozen", "huNter-", "NertZ", "jabbi", "blameF", "Magisk", "cadiaN", "KSCERATO", "Twistzz"],
    2024: ["donk", "m0NESY", "ZywOo", "NiKo", "jL", "sh1ro", "flameZ", "broky", "b1t", "frozen",
           "w0nderful", "malbsMd", "Spinx", "xertioN", "XANTARES", "iM", "Jimpphat", "ropz", "EliGE", "torzsi"],
    2025: ["ZywOo", "donk", "ropz", "m0NESY", "sh1ro", "molodoy", "flameZ", "frozen", "KSCERATO", "Spinx",
           "Twistzz", "mezii", "Senzu", "XANTARES", "YEKINDAR", "xertioN", "torzsi", "NiKo", "iM", "b1t"],
}

FEATURES = ("rating", "rating_top", "mvp", "evp", "place", "volume")
# chosen by leave-one-year-out fit over 2018-2025 (see evaluate())
TIER_W = {1: 2.0, 2: 1.2, 3: 0.6}
K_SHRINK, MIN_MAPS, L2 = 25.0, 25, 1.0


def _place_pts(place: Optional[float]) -> float:
    if place is None:
        return 0.0
    return 1.0 if place <= 1 else .6 if place <= 2 else .35 if place <= 4.5 else .12 if place <= 8.5 else 0.0


def _field_mean(rows: List[dict]) -> float:
    w = sum(r["maps"] for r in rows)
    return sum(r["rating"] * r["maps"] for r in rows) / w if w else 1.0


def year_features(events: List[dict], awards: List[dict], tier_w=None, k_shrink=K_SHRINK,
                  min_maps=MIN_MAPS) -> Tuple[List[int], Dict[int, str], np.ndarray]:
    """One row per player with min_maps maps at the year's award events.

    rating      event-weighted mean of (player rating - event field mean), by maps
    rating_top  the same from the events' tables against top-5 teams
    mvp / evp   event-weighted award counts
    place       event-weighted placement points (1st 1, 2nd .6, 3-4 .35, 5-8 .12)
    volume      log of the event-weighted map count
    """
    tier_w = tier_w or TIER_W
    acc = defaultdict(lambda: defaultdict(float))
    names: Dict[int, str] = {}
    for ev in events:
        w = tier_w.get(int(ev["hltv_tier"] or 3), 0.6)
        places = {p["team_id"]: p["place"] for p in ev.get("places") or []}
        mean = _field_mean(ev["stats"])
        for r in ev["stats"]:
            pid = r["player_id"]
            names[pid] = r["player"]
            a = acc[pid]
            a["n"] += r["maps"]
            a["wn"] += w * r["maps"]
            a["wdev"] += w * r["maps"] * (r["rating"] - mean)
            a["place"] += w * _place_pts(places.get(r.get("team_id")))
        top = ev.get("top5") or []
        tmean = _field_mean(top)
        for r in top:
            a = acc[r["player_id"]]
            a["wn_top"] += w * r["maps"]
            a["wdev_top"] += w * r["maps"] * (r["rating"] - tmean)
    tier_of = {ev["event_id"]: int(ev["hltv_tier"] or 3) for ev in events}
    for aw in awards:
        if aw["event_id"] in tier_of:
            acc[aw["player_id"]][aw["kind"]] += tier_w.get(tier_of[aw["event_id"]], 0.6)
    pids, rows = [], []
    for pid, a in acc.items():
        if a["n"] < min_maps:
            continue
        pids.append(pid)
        rows.append([a["wdev"] / (a["wn"] + k_shrink), a["wdev_top"] / (a["wn_top"] + k_shrink),
                     a["mvp"], a["evp"], a["place"], math.log1p(a["wn"])])
    return pids, names, np.array(rows, dtype=float).reshape(-1, len(FEATURES))


def load_history(conn) -> Tuple[Dict[int, List[dict]], Dict[int, List[dict]]]:
    """year -> award events with their pages; year -> awards."""
    from backend.services import top20_history as H
    evs = H.stored_events(conn)
    awards = H.stored_awards(conn)
    by_year_ev, by_year_aw = defaultdict(list), defaultdict(list)
    for e in evs.values():
        by_year_ev[e["year"]].append(e)
    for a in awards:
        by_year_aw[a["year"]].append(a)
    return by_year_ev, by_year_aw


def label_order(pids, names, year) -> List[int]:
    """Row indexes of the published list, in order (players found in the pool)."""
    idx = {}
    for i, pid in enumerate(pids):
        idx.setdefault((names.get(pid) or "").lower(), i)
    return [idx[n.lower()] for n in LISTS.get(year, []) if n.lower() in idx]


# ---------------------------------------------------------------- model
def _pl_negloglik(beta, Z, order):
    """Plackett-Luce: the listed players chosen in order from the whole pool."""
    s = Z @ beta
    alive = np.ones(len(s), bool)
    nll, grad = 0.0, np.zeros_like(beta)
    for i in order:
        si = s[alive]
        mx = si.max()
        e = np.exp(si - mx)
        den = e.sum()
        nll -= s[i] - (mx + math.log(den))
        grad -= Z[i] - (e / den) @ Z[alive]
        alive[i] = False
    return nll, grad


def fit(years_data, l2=L2):
    """years_data: [(Z standardized, order)]. Returns the score weights."""
    from scipy.optimize import minimize
    k = years_data[0][0].shape[1]

    def f(b):
        tot, g = 0.0, np.zeros(k)
        for Z, order in years_data:
            a, ga = _pl_negloglik(b, Z, order)
            tot, g = tot + a, g + ga
        return tot + l2 * b @ b, g + 2 * l2 * b

    return minimize(f, np.zeros(k), jac=True, method="L-BFGS-B").x


def standardize(X, ref=None):
    mu, sd = ref if ref is not None else (X.mean(0), X.std(0) + 1e-9)
    return (X - mu) / sd, (mu, sd)


def sample_positions(scores, n_sims=20000, seed=0) -> np.ndarray:
    """Sampled rankings: pos[s, i] = player i's place in scenario s (1-based;
    SIZE+1 for everyone outside the list). Gumbel-perturbed scores sample the
    Plackett-Luce model exactly."""
    rng = np.random.default_rng(seed)
    n = len(scores)
    pos = np.full((n_sims, n), SIZE + 1, dtype=np.int16)
    for a in range(0, n_sims, 2000):
        b = min(n_sims, a + 2000)
        g = scores[None, :] + rng.gumbel(size=(b - a, n))
        top = np.argsort(-g, axis=1)[:, :SIZE]
        rows = np.arange(b - a)[:, None]
        pos[a:b][rows, top] = np.arange(1, SIZE + 1, dtype=np.int16)[None, :]
    return pos


def position_probs(pos) -> np.ndarray:
    P = np.zeros((pos.shape[1], SIZE))
    for k in range(SIZE):
        P[:, k] = (pos == k + 1).mean(0)
    return P


def ev_entry(P) -> List[int]:
    """The 20-player order with the most expected points: an exact
    assignment over players x slots."""
    from scipy.optimize import linear_sum_assignment
    V = np.zeros((P.shape[0], SIZE))
    for k in range(SIZE):
        lo, hi = max(0, k - NEAR_RANGE), min(SIZE, k + NEAR_RANGE + 1)
        V[:, k] = EXACT * P[:, k] + NEAR * (P[:, lo:hi].sum(1) - P[:, k])
    rows, cols = linear_sum_assignment(-V)
    entry = [0] * SIZE
    for r, c in zip(rows, cols):
        entry[c] = int(r)
    return entry


def _slot_points(pos, cand) -> np.ndarray:
    """C[j, k, s]: points candidate j earns at slot k in scenario s."""
    p = pos[:, cand].T.astype(np.int16)  # (n_cand, S)
    d = np.abs(p[:, None, :] - np.arange(1, SIZE + 1, dtype=np.int16)[None, :, None])
    inlist = (p <= SIZE)[:, None, :]
    return np.where(inlist & (d == 0), EXACT, np.where(inlist & (d <= NEAR_RANGE), NEAR, 0)).astype(np.int8)


def win_entry(pos, start: List[int], target=WIN_SCORE, n_cand=45, scores=None) -> Tuple[List[int], np.ndarray]:
    """Local search for the entry with the best chance of `target` points:
    swaps of two slots and replacements from the bench, best move first, until
    no move helps. The chance is smoothed (sigmoid of the margin, width 1.5
    points) so the search can climb while hits are rare."""
    n = pos.shape[1]
    order = [int(i) for i in np.argsort(-scores)] if scores is not None else list(range(n))
    cand = list(dict.fromkeys(list(start) + order))[:max(n_cand, SIZE)]
    cidx = {p: j for j, p in enumerate(cand)}
    C = _slot_points(pos, cand).astype(np.float32)
    ent = [cidx[p] for p in start]

    def obj(t):
        return float((1.0 / (1.0 + np.exp(-(t - target + 0.5) / 1.5))).mean())

    cur = sum(C[j, k] for k, j in enumerate(ent))
    best = obj(cur)
    while True:
        move, mval, mt = None, best, None
        used = set(ent)
        for a in range(SIZE):
            ja = ent[a]
            for b in range(a + 1, SIZE):
                jb = ent[b]
                t = cur - C[ja, a] - C[jb, b] + C[ja, b] + C[jb, a]
                v = obj(t)
                if v > mval + 1e-9:
                    move, mval, mt = ("swap", a, b), v, t
            for j in range(len(cand)):
                if j in used:
                    continue
                t = cur - C[ja, a] + C[j, a]
                v = obj(t)
                if v > mval + 1e-9:
                    move, mval, mt = ("put", a, j), v, t
        if move is None:
            break
        if move[0] == "swap":
            _, a, b = move
            ent[a], ent[b] = ent[b], ent[a]
        else:
            _, a, j = move
            ent[a] = j
        cur, best = mt, mval
    return [cand[j] for j in ent], cur


def entry_scores(pos, entry) -> np.ndarray:
    C = _slot_points(pos, list(entry))
    return C[np.arange(SIZE), np.arange(SIZE)].astype(np.int32).sum(0)


def contest_score(entry_names: List[str], actual: List[str]) -> int:
    where = {n.lower(): i for i, n in enumerate(actual)}
    pts = 0
    for k, n in enumerate(entry_names):
        a = where.get((n or "").lower())
        if a is not None:
            d = abs(a - k)
            pts += EXACT if d == 0 else NEAR if d <= NEAR_RANGE else 0
    return pts


# ---------------------------------------------------------------- prediction
def _built(conn, tier_w=None, k_shrink=K_SHRINK):
    ev_by_year, aw_by_year = load_history(conn)
    return {y: year_features(ev_by_year[y], aw_by_year[y], tier_w, k_shrink)
            for y in sorted(ev_by_year) if ev_by_year[y]}


def train_years(built, year) -> List[int]:
    return [y for y in sorted(LISTS) if y != year and y in built and len(label_order(*built[y][:2], y)) >= 15]


def _fit_on(built, years):
    _, ref = standardize(np.vstack([built[y][2] for y in years]))
    data = []
    for y in years:
        pids, names, X = built[y]
        data.append((standardize(X, ref)[0], label_order(pids, names, y)))
    return fit(data), ref


def predict(conn, year: int, n_sims: int = 20000, target: int = WIN_SCORE) -> dict:
    ev_by_year, aw_by_year = load_history(conn)
    built = _built(conn)
    if year not in built:
        return {"year": year, "missing": True}
    years = train_years(built, year)
    beta, ref = _fit_on(built, years)
    pids, names, X = built[year]
    s = standardize(X, ref)[0] @ beta
    pos = sample_positions(s, n_sims)
    P = position_probs(pos)
    ev = ev_entry(P)
    win, _ = win_entry(pos, ev, target, scores=s)
    ev_tot, win_tot = entry_scores(pos, ev), entry_scores(pos, win)

    def entry_rows(entry):
        out = []
        for k, i in enumerate(entry):
            lo, hi = max(0, k - NEAR_RANGE), min(SIZE, k + NEAR_RANGE + 1)
            pe, pn = float(P[i, k]), float(P[i, lo:hi].sum() - P[i, k])
            out.append({"position": k + 1, "player_id": int(pids[i]), "name": names[pids[i]],
                        "p_exact": pe, "p_near": pn, "expected": EXACT * pe + NEAR * pn})
        return out

    def stats(t):
        return {"expected": float(t.mean()), "p_target": float((t >= target).mean()), "p90": float(np.percentile(t, 90))}

    counts = defaultdict(lambda: {"mvp": 0, "evp": 0})
    for a in aw_by_year.get(year, []):
        counts[a["player_id"]][a["kind"]] += 1
    order = np.argsort(-s)
    return {
        "year": year, "trained_on": years, "target": target, "events": len(ev_by_year.get(year, [])),
        "weights": dict(zip(FEATURES, [round(float(b), 3) for b in beta])),
        "entry": entry_rows(win), "entry_stats": stats(win_tot), "ev_entry_stats": stats(ev_tot),
        "players": [{"player_id": int(pids[i]), "name": names[pids[i]], "score": float(s[i]),
                     "p_top20": float(P[i].sum()), "p_pos": [round(float(x), 4) for x in P[i]],
                     "features": {f: round(float(v), 4) for f, v in zip(FEATURES, X[i])},
                     "awards": counts[int(pids[i])]}
                    for i in order[:60]],
    }


def evaluate(conn, tier_w=None, k_shrink=K_SHRINK, n_sims=10000, target=WIN_SCORE, with_win=True) -> dict:
    """Leave one year out over the published lists: fit on the others,
    score that year's entries against its real list."""
    built = _built(conn, tier_w, k_shrink)
    out = {}
    for y in sorted(LISTS):
        if y not in built:
            continue
        years = train_years(built, y)
        if not years:
            continue
        beta, ref = _fit_on(built, years)
        pids, names, X = built[y]
        Z = standardize(X, ref)[0]
        s = Z @ beta
        pos = sample_positions(s, n_sims)
        ev = ev_entry(position_probs(pos))
        row = {"nll": _pl_negloglik(beta, Z, label_order(pids, names, y))[0],
               "ev": contest_score([names[pids[i]] for i in ev], LISTS[y]),
               "ev_expected": float(entry_scores(pos, ev).mean()),
               "found": len(label_order(pids, names, y))}
        if with_win:
            win, _ = win_entry(pos, ev, target, scores=s)
            row["win"] = contest_score([names[pids[i]] for i in win], LISTS[y])
            row["win_p"] = float((entry_scores(pos, win) >= target).mean())
        out[y] = row
    return out
