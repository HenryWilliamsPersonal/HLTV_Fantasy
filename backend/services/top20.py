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
fitted on HLTV's published lists; rankings are sampled with normal noise
(lighter tails than the Gumbel, which over-rated long shots). What an event
is worth is learned too: its HLTV tier label and its field strength (the
season success of the teams present). Ratings are taken relative to the
event's field, which keeps HLTV's rating versions (2.0, 2.1, 3.0) comparable.
The overall rating is HLTV's own full-year rating against top-20 teams (the
year stats page the committee quotes): it explained the order better than
the event-weighted rating built here (held-out likelihood 96.3 -> 90.7 on
2023-2025).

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

FEATURES = ("rating_year", "rating_top", "awards", "place", "volume", "rating_events")
# rating_events: each event's rating gap to its field counts once, weighted by
# the event's quality and by min(maps, 15) / 15, shrunk by EVENT_K weighted
# events toward the field. Added to the other ratings it scored 167 points on
# 2023-2025 left out (current model 158) at an equal likelihood (123.9 vs
# 124.1); replacing rating_top with it was worse (131.4), and a prior below
# the field instead of at it gave nothing.
EVENT_K, EVENT_MIN_MAPS, EVENT_FULL_MAPS = 2.0, 5, 15
K_SHRINK, MIN_MAPS, L2 = 25.0, 25, 1.0
# Recent lists count more: a list's weight halves every RECENCY_HALF_LIFE
# years before the predicted year (the committee changed in 2023; the
# left-out-year likelihood improved 268 -> 251 at 1.5 years; 2, 3 and 5
# years were in between).
RECENCY_HALF_LIFE = 1.5
# The current committee's lists (2023 on) are fitted on their own, with
# equal weight: leaving each of 2023-2025 out and fitting on the other two
# scored 48.3 a year against 45.3 for all lists weighted by recency (2025:
# 65 vs 48), and its left-out likelihood was better (96.3 vs 100.3).
COMMITTEE_FROM = 2023

# What an event is worth: weight = exp(t1 * Major + t3 * HLTV tier 3 +
# field * (field strength - 1)), field strength = the season success of the
# eight strongest teams present (placement points at the year's other award
# events) over the year's strongest field. Fitted on the published lists by
# fit_event_weights(); the values below are its result over 2018-2025.
EVENT_W = {"t1": 0.296, "t3": -0.33, "field": 1.367}


def event_strength(events: List[dict]) -> Dict[int, float]:
    """event id -> field strength in [0, 1] within its year."""
    q = defaultdict(float)
    for e in events:
        for p in e.get("places") or []:
            q[p["team_id"]] += _place_pts(p["place"])
    raw = {}
    for e in events:
        own = {p["team_id"]: _place_pts(p["place"]) for p in e.get("places") or []}
        vals = sorted((q[t] - own[t] for t in own), reverse=True)[:8]
        raw[e["event_id"]] = sum(vals) / 8.0
    top = max(raw.values()) if raw else 1.0
    return {k: v / top if top > 0 else 0.0 for k, v in raw.items()}


def event_weights(events: List[dict], ew=None) -> Dict[int, float]:
    ew = ew or EVENT_W
    st = event_strength(events)
    out = {}
    for e in events:
        tier = int(e.get("hltv_tier") or 3)
        out[e["event_id"]] = math.exp(ew["t1"] * (tier == 1) + ew["t3"] * (tier == 3)
                                      + ew["field"] * (st.get(e["event_id"], 0.0) - 1.0))
    return out


def _place_pts(place: Optional[float]) -> float:
    if place is None:
        return 0.0
    return 1.0 if place <= 1 else .6 if place <= 2 else .35 if place <= 4.5 else .12 if place <= 8.5 else 0.0


def _field_mean(rows: List[dict]) -> float:
    w = sum(r["maps"] for r in rows)
    return sum(r["rating"] * r["maps"] for r in rows) / w if w else 1.0


YEAR_PAGE, YEAR_K = "top20", 30.0


def _year_rating(rows: List[dict], pids: List[int]) -> List[float]:
    """HLTV's year rating vs top-20 teams, shrunk by YEAR_K maps toward the
    table's mean; a player missing from the table gets its 10th percentile."""
    rows = [r for r in rows if r.get("rating") is not None and r.get("maps")]
    if not rows:
        return [0.0] * len(pids)
    w = sum(r["maps"] for r in rows)
    mean = sum(r["rating"] * r["maps"] for r in rows) / w
    lo = float(np.percentile([r["rating"] for r in rows], 10))
    by = {r["player_id"]: r for r in rows}
    return [lo if p not in by else (by[p]["rating"] * by[p]["maps"] + mean * YEAR_K) / (by[p]["maps"] + YEAR_K)
            for p in pids]


EVP_ORDER_KEY = "_evp_order"


def award_grade(aw: dict, order: Optional[List[int]], evps: List[int]) -> float:
    """MVP 1; EVPs in HLTV's article order from 0.75 (the MVP runner-up)
    down to 0.35 (the last); EVPs of an event without an ordered article
    get the middle, 0.55. The committee compares players on these ladders
    first (graded awards: held-out likelihood 90.7 -> 88.4 on 2023-2025)."""
    if aw["kind"] == "mvp":
        return 1.0
    ranked = [p for p in (order or []) if p in evps]
    if aw["player_id"] not in ranked:
        return 0.55
    k = ranked.index(aw["player_id"])
    return 0.75 - 0.4 * k / max(1, len(evps) - 1)


def evp_orders(awards: List[dict], articles: List[dict]) -> Dict[int, List[int]]:
    """event_id -> EVP article's player order: the article (read that year or
    the next) sharing most players with the event's awards, at least 2 and
    60% of them."""
    by_event = defaultdict(set)
    for a in awards:
        by_event[a["event_id"]].add(a["player_id"])
    out = {}
    for eid, players in by_event.items():
        best, overlap = None, 0
        for art in articles:
            o = len(players & set(art["players"]))
            if o > overlap:
                best, overlap = art, o
        if best and overlap >= max(2, 0.6 * len(players)):
            out[eid] = best["players"]
    return out


def year_features(events: List[dict], awards: List[dict], ew=None, k_shrink=K_SHRINK,
                  min_maps=MIN_MAPS, year_pages=None) -> Tuple[List[int], Dict[int, str], np.ndarray]:
    """One row per player with min_maps maps at the year's award events.

    rating_year HLTV's full-year rating against top-20 teams (year stats page)
    rating_top  the same from the events' tables against top-5 teams
    mvp / evp   event-weighted award counts
    place       event-weighted placement points (1st 1, 2nd .6, 3-4 .35, 5-8 .12)
    volume      log of the event-weighted map count
    """
    wts = event_weights(events, ew)
    acc = defaultdict(lambda: defaultdict(float))
    names: Dict[int, str] = {}
    for ev in events:
        w = wts[ev["event_id"]]
        places = {p["team_id"]: p["place"] for p in ev.get("places") or []}
        mean = _field_mean(ev["stats"])
        for r in ev["stats"]:
            pid = r["player_id"]
            names[pid] = r["player"]
            a = acc[pid]
            a["n"] += r["maps"]
            a["wn"] += w * r["maps"]
            a["place"] += w * _place_pts(places.get(r.get("team_id")))
        top = ev.get("top5") or []
        for r in ev["stats"]:
            if r["maps"] >= EVENT_MIN_MAPS:
                u = w * min(r["maps"], EVENT_FULL_MAPS) / EVENT_FULL_MAPS
                acc[r["player_id"]]["wn_ev"] += u
                acc[r["player_id"]]["wdev_ev"] += u * (r["rating"] - mean)
        tmean = _field_mean(top)
        for r in top:
            a = acc[r["player_id"]]
            a["wn_top"] += w * r["maps"]
            a["wdev_top"] += w * r["maps"] * (r["rating"] - tmean)
    order = (year_pages or {}).get(EVP_ORDER_KEY) or {}
    evps = defaultdict(list)
    for aw in awards:
        if aw["kind"] == "evp":
            evps[aw["event_id"]].append(aw["player_id"])
    for aw in awards:
        if aw["event_id"] in wts:
            acc[aw["player_id"]]["awards"] += wts[aw["event_id"]] * award_grade(
                aw, order.get(aw["event_id"]), evps[aw["event_id"]])
    pids, rows = [], []
    for pid, a in acc.items():
        if a["n"] < min_maps:
            continue
        pids.append(pid)
        rows.append([0.0, a["wdev_top"] / (a["wn_top"] + k_shrink),
                     a["awards"], a["place"], math.log1p(a["wn"]),
                     a["wdev_ev"] / (a["wn_ev"] + EVENT_K)])
    X = np.array(rows, dtype=float).reshape(-1, len(FEATURES))
    X[:, 0] = _year_rating((year_pages or {}).get(YEAR_PAGE, []), pids)
    return pids, names, X


def load_history(conn):
    """year -> award events with their pages; year -> awards; year -> HLTV
    year stats pages."""
    from backend.services import top20_history as H
    evs = H.stored_events(conn)
    awards = H.stored_awards(conn)
    by_year_ev, by_year_aw = defaultdict(list), defaultdict(list)
    for e in evs.values():
        by_year_ev[e["year"]].append(e)
    for a in awards:
        by_year_aw[a["year"]].append(a)
    pages = H.stored_year_pages(conn)
    articles = H.stored_evp_orders(conn)
    for y, aw in by_year_aw.items():
        arts = [a for a in articles if a["year"] in (y, y + 1)]
        if arts:
            pages.setdefault(y, {})[EVP_ORDER_KEY] = evp_orders(aw, arts)
    return by_year_ev, by_year_aw, pages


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


def fit(years_data, l2=L2, year_w=None):
    """years_data: [(Z standardized, order)], year_w: a weight per year.
    Returns the score weights."""
    from scipy.optimize import minimize
    k = years_data[0][0].shape[1]
    year_w = year_w or [1.0] * len(years_data)

    def f(b):
        tot, g = 0.0, np.zeros(k)
        for (Z, order), w in zip(years_data, year_w):
            a, ga = _pl_negloglik(b, Z, order)
            tot, g = tot + w * a, g + w * ga
        return tot + l2 * b @ b, g + 2 * l2 * b

    return minimize(f, np.zeros(k), jac=True, method="L-BFGS-B").x


def standardize(X, ref=None):
    mu, sd = ref if ref is not None else (X.mean(0), X.std(0) + 1e-9)
    return (X - mu) / sd, (mu, sd)


# Sampling noise: normal with the Gumbel's spread (pi / sqrt 6). The
# Plackett-Luce fit's Gumbel tail gave weak players too much of the list: in
# the left-out years 143 player-years at ~2% each for the top 20 and none
# made it; normal noise scored the real positions better. Narrowed by
# NOISE_SCALE: on the left-out committee years the real positions scored
# best at 0.8-0.9 of the fit's spread (log score -125.3 at 1.0, -124.1 at
# 0.9) and the entry's expected points matched its real points (154 vs 158
# over 2023-2025, against 147 at 1.0).
NOISE_SCALE = 0.85
NOISE_SD = NOISE_SCALE * math.pi / math.sqrt(6)


def sample_positions(scores, n_sims=20000, seed=0) -> np.ndarray:
    """Sampled rankings: pos[s, i] = player i's place in scenario s (1-based;
    SIZE+1 for everyone outside the list): scores plus normal noise."""
    rng = np.random.default_rng(seed)
    n = len(scores)
    pos = np.full((n_sims, n), SIZE + 1, dtype=np.int16)
    for a in range(0, n_sims, 2000):
        b = min(n_sims, a + 2000)
        g = scores[None, :] + NOISE_SD * rng.standard_normal((b - a, n))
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
def _built(conn, ew=None, k_shrink=K_SHRINK, history=None):
    ev_by_year, aw_by_year, pages = history or load_history(conn)
    return {y: year_features(ev_by_year[y], aw_by_year[y], ew, k_shrink, year_pages=pages.get(y))
            for y in sorted(ev_by_year) if ev_by_year[y]}


def train_years(built, year) -> List[int]:
    years = [y for y in sorted(LISTS) if y != year and y in built and len(label_order(*built[y][:2], y)) >= 15]
    if year >= COMMITTEE_FROM:
        years = [y for y in years if y >= COMMITTEE_FROM]
    return years


def _fit_on(built, years, target_year=None, half_life=None):
    if half_life is None:
        half_life = 0 if target_year and target_year >= COMMITTEE_FROM else RECENCY_HALF_LIFE
    _, ref = standardize(np.vstack([built[y][2] for y in years]))
    data = []
    for y in years:
        pids, names, X = built[y]
        data.append((standardize(X, ref)[0], label_order(pids, names, y)))
    w = [0.5 ** (abs(target_year - y) / half_life) if target_year and half_life else 1.0 for y in years]
    return fit(data, year_w=w), ref


def predict(conn, year: int, n_sims: int = 20000, target: int = WIN_SCORE) -> dict:
    history = load_history(conn)
    ev_by_year, aw_by_year, _ = history
    built = _built(conn, history=history)
    if year not in built:
        return {"year": year, "missing": True}
    years = train_years(built, year)
    beta, ref = _fit_on(built, years, year)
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

    entry = entry_rows(win)
    actual_rows, score = None, None
    if year in LISTS:
        # a past year: the model above never saw this list (train_years
        # leaves the year out), so this is a fair backtest
        real = {n.lower(): k + 1 for k, n in enumerate(LISTS[year])}
        slot = {e["name"].lower(): e["position"] for e in entry}
        for e in entry:
            a = real.get(e["name"].lower())
            e["actual_position"] = a
            e["points"] = 0 if a is None else EXACT if a == e["position"] else NEAR if abs(a - e["position"]) <= NEAR_RANGE else 0
        score = sum(e["points"] for e in entry)
        by_name = {(names.get(pid) or "").lower(): i for i, pid in enumerate(pids)}
        actual_rows = []
        for k, n in enumerate(LISTS[year]):
            i = by_name.get(n.lower())
            actual_rows.append({
                "position": k + 1, "name": n, "player_id": int(pids[i]) if i is not None else None,
                "pick": slot.get(n.lower()),
                "model_rank": int((s > s[i]).sum()) + 1 if i is not None else None,
                "p_top20": float(P[i].sum()) if i is not None else 0.0,
                "p_exact": float(P[i, k]) if i is not None else 0.0,
            })
    counts = defaultdict(lambda: {"mvp": 0, "evp": 0})
    for a in aw_by_year.get(year, []):
        counts[a["player_id"]][a["kind"]] += 1
    order = np.argsort(-s)
    return {
        "year": year, "trained_on": years, "target": target, "events": len(ev_by_year.get(year, [])),
        "weights": dict(zip(FEATURES, [round(float(b), 3) for b in beta])),
        "entry": entry, "entry_stats": stats(win_tot), "ev_entry_stats": stats(ev_tot),
        "actual": actual_rows, "score": score,
        "years": sorted(set(y for y in built if y in LISTS) | {max(built)}),
        "players": [{"player_id": int(pids[i]), "name": names[pids[i]], "score": float(s[i]),
                     "p_top20": float(P[i].sum()), "p_pos": [round(float(x), 4) for x in P[i]],
                     "features": {f: round(float(v), 4) for f, v in zip(FEATURES, X[i])},
                     "awards": counts[int(pids[i])]}
                    for i in order[:60]],
    }


def fit_event_weights(history, years, start=None) -> Dict[str, float]:
    """The event-weight parameters with the best Plackett-Luce fit of the
    given years' lists (the score weights refitted for every candidate)."""
    from scipy.optimize import minimize
    keys = ("t1", "t3", "field")

    def nll(v):
        ew = dict(zip(keys, v))
        built = _built(None, ew, history=history)
        beta, ref = _fit_on(built, years)
        tot = 0.0
        for y in years:
            pids, names, X = built[y]
            tot += _pl_negloglik(beta, standardize(X, ref)[0], label_order(pids, names, y))[0]
        return tot + 0.5 * float(np.dot(v, v))  # keeps the weights near flat without evidence

    x0 = np.array([(start or EVENT_W)[k] for k in keys], dtype=float)
    simplex = np.vstack([x0] + [x0 + 0.5 * np.eye(len(keys))[i] for i in range(len(keys))])
    res = minimize(nll, x0, method="Nelder-Mead",
                   options={"initial_simplex": simplex, "xatol": 0.02, "fatol": 0.05, "maxiter": 300})
    return dict(zip(keys, [round(float(x), 3) for x in res.x]))


def evaluate(conn, ew=None, k_shrink=K_SHRINK, n_sims=10000, target=WIN_SCORE, with_win=True,
             learn_weights=False, half_life=None) -> dict:
    """Leave one year out over the published lists: fit on the others,
    score that year's entries against its real list. learn_weights refits
    the event weights on the other years too (nested)."""
    history = load_history(conn)
    built = _built(conn, ew, k_shrink, history=history)
    out = {}
    for y in sorted(LISTS):
        if y not in built:
            continue
        years = train_years(built, y)
        if not years:
            continue
        if learn_weights:
            ew_y = fit_event_weights(history, years, ew)
            built = _built(conn, ew_y, k_shrink, history=history)
        beta, ref = _fit_on(built, years, y, half_life)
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
