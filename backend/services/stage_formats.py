"""The stage formats the path engine values, each as paths + a stage list.

  swiss   16 teams, top 8, three wins / three losses: sampled stages
          (services/swiss_engine), five rounds plus a padding stage.
  single  a 2/4/8/16-team single-elimination bracket, optional third-place
          decider, a longer final: every outcome enumerated.
  single6 the 6-team byes bracket (two group winners straight into the semis;
          slots [bye1, qf1a, qf1b, qf2a, qf2b, bye2]), the bye padded +6.
  double  the 8-team double-elimination bracket (HLTV's routing, the two
          round byes padded with the real games' average): every outcome
          enumerated.
  double16 the 16-team double-elimination bracket of one event (EVENT_DE16:
          more priced teams than slots, the seeding unknown): sampled with a
          random draw per sample, every team valued as if it qualified.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional

from backend.services.paths_engine import Paths, Stage, bracket_paths

SINGLE_SIZES = (2, 4, 8, 16)
_ROUND_LABEL = {"round_of_32": "R32", "round_of_16": "R16", "quarters": "QF", "semis": "SF", "final": "Final", "third_place": "3rd"}
_ROUND_FULL = {
    "round_of_32": "Round of 32", "round_of_16": "Round of 16", "quarters": "Quarter-final", "semis": "Semi-final",
    "final": "Final", "third_place": "Third-place decider",
}
_DOUBLE_LABEL = {
    "ub_r1": "UB R1", "ub_sf": "UB SF", "lb_r1": "LB R1", "bye_r3": "Bye", "lb_sf": "LB SF", "ub_final": "UB Final",
    "lb_final": "LB Final", "bye_r5": "Bye", "cons_final": "Cons. Final", "grand_final": "Grand Final",
}


def win_matrices(team_ids: List[int], series: Iterable[int], prob_cache: Dict) -> Dict[str, List[List[float]]]:
    """P(row beats column) per series type, through the shared canonical-
    direction cache (the match scorer reads the same odds)."""
    from backend.routes.playoff import cached_win_prob

    return {
        f"bo{s}": [[cached_win_prob(prob_cache, a, b, f"bo{s}") if a != b else 0.5 for b in team_ids] for a in team_ids]
        for s in sorted(set(int(x) for x in series))
    }


def matrices_by_series(win_probs: Dict[str, List[List[float]]]) -> Dict[int, Any]:
    import numpy as np

    return {int(k[2:]): np.asarray(v, dtype=np.float64) for k, v in (win_probs or {}).items()}


# ------------------------------------------------------------------ swiss


def swiss_paths(samples, team_ids: List[int], probs_by_series: Dict[int, Any]) -> Paths:
    """A sampled Swiss stage as paths: five rounds and a padding stage; a
    team out at three losses is charged −3 per match it misses, a team
    through at three wins is credited its missing matches (the constant
    rule: base rating, +6, its role)."""
    import numpy as np

    from backend.services.swiss_engine import ROUNDS, TARGET

    n, T = samples.played.shape
    S = ROUNDS + 1
    stages = [Stage(key=f"r{r + 1}", label=f"R{r + 1}", full=f"Round {r + 1}", section="playoff", section_title="Swiss Stage") for r in range(ROUNDS)]
    stages.append(Stage(key="padding", label="Padding", full="Padding", section="playoff", section_title="Swiss Stage", pad=True))
    opp = np.full((n, T, S), -1, dtype=np.int16)
    won = np.full((n, T, S), -1, dtype=np.int8)
    bo = np.zeros((n, T, S), dtype=np.int8)
    opp[:, :, :ROUNDS] = samples.opp
    won[:, :, :ROUNDS] = samples.won
    bo[:, :, :ROUNDS] = samples.bo
    mask = opp >= 0
    match_no = (np.cumsum(mask, axis=2) * mask).astype(np.int16)
    played = samples.played.astype(np.int64)
    wins = samples.wins.astype(np.int64)
    missing = np.clip(ROUNDS - played, 0, None)
    qualified = wins >= TARGET
    eliminated = (played - wins) >= TARGET
    pad = np.zeros((n, T, S), dtype=np.int8)
    pad[:, :, ROUNDS] = (missing * qualified).astype(np.int8)
    pen = (-3.0 * missing * eliminated).astype(np.float64)
    elim_stage = np.where(eliminated & (missing > 0), played - 1, -1).astype(np.int8)
    idle_done = np.zeros((n, T, S), dtype=bool)
    for r in range(ROUNDS):
        idle_done[:, :, r] = (played <= r) & qualified
    # the exact probability of each sampled stage: every match once
    prob = np.ones(n, dtype=np.float64)
    for t in range(T):
        for r in range(ROUNDS):
            o = samples.opp[:, t, r].astype(np.int64)
            hit = (o > t)
            if not hit.any():
                continue
            series = samples.bo[hit, t, r].astype(np.int64)
            p = np.empty(hit.sum(), dtype=np.float64)
            for s_val in np.unique(series):
                m_s = series == s_val
                p[m_s] = probs_by_series[int(s_val)][t, o[hit][m_s]]
            w_t = samples.won[hit, t, r] == 1
            prob[hit] *= np.where(w_t, p, 1.0 - p)
    missed = {r: list(range(r + 1, ROUNDS)) for r in range(ROUNDS)}
    return Paths(
        team_ids=list(team_ids), stages=stages, opp=opp, won=won, bo=bo, match_no=match_no, pad=pad, pen=pen,
        elim_stage=elim_stage, advance=qualified, idle_done=idle_done, weight=np.full(n, 1.0 / n, dtype=np.float64),
        outcome_prob=prob, missed_after=missed, pad_rule="hltv", kind="swiss",
    )


# ---------------------------------------------------------------- brackets


def single_elim_spec(team_slots: List[int], third_place: bool, final_bo: int) -> Dict[str, Any]:
    """Matches (key, stage, feeders), stages, rules of a single-elimination
    bracket in the stored playoff codes' play order: round by round, slot
    pairs (0 v 1, 2 v 3, …), the decider last between the semi-final losers."""
    from backend.routes.playoff import _ROUND_NAME_BY_TEAMS

    n = len(team_slots)
    rounds_total = int(round(math.log2(n)))
    if n not in SINGLE_SIZES or 2 ** rounds_total != n:
        raise ValueError(f"single-elimination needs 2, 4, 8 or 16 teams, got {n}")
    final_bo = int(final_bo) if int(final_bo or 3) in (1, 3, 5) else 3
    matches: List[tuple] = []
    stages: List[Stage] = []
    rem_by_stage: Dict[str, int] = {}
    prev_keys: List[str] = []
    alive = n
    r = 0
    while alive > 1:
        name = _ROUND_NAME_BY_TEAMS.get(alive, f"round_of_{alive}")
        keys = []
        for i in range(alive // 2):
            key = f"{name}_{i + 1}"
            fa = ("seed", 2 * i) if r == 0 else ("win", prev_keys[2 * i])
            fb = ("seed", 2 * i + 1) if r == 0 else ("win", prev_keys[2 * i + 1])
            matches.append((key, name, fa, fb))
            keys.append(key)
        stages.append(Stage(key=name, label=_ROUND_LABEL.get(name, name), full=_ROUND_FULL.get(name, name), series=final_bo if alive == 2 else 3))
        rem_by_stage[name] = rounds_total - r - 1
        prev_keys = keys
        alive //= 2
        r += 1
    advance_match = prev_keys[0]
    if third_place and n >= 4:
        semis = [k for k, st, _a, _b in matches if st == "semis"]
        matches.append(("third_place_1", "third_place", ("lose", semis[0]), ("lose", semis[1])))
        stages.append(Stage(key="third_place", label="3rd", full="Third-place decider", series=3))
        rem_by_stage["third_place"] = 0
        rem_by_stage["semis"] = 0  # a semi-final loser plays the decider: no match missed
    return {
        "kind": "single", "matches": matches, "stages": stages, "rem_by_stage": rem_by_stage, "pad_after": {},
        "advance_match": advance_match, "missed_after": None, "pad_rule": "average", "rounds": rounds_total,
    }


# A bye: HLTV credits the skipped quarter-final as a padded match; with no
# earlier game in the stage to average it carries the win points only (the
# rule the 6-team playoff engine has always used).
BYE_PAD_POINTS = (0.0, 6.0, 0.0)


def single6_spec(team_slots: List[int], third_place: bool, final_bo: int) -> Dict[str, Any]:
    """The 6-team byes bracket: QF1 = slots 1 v 2, QF2 = 3 v 4, SF1 = bye 1
    (slot 0) v QF1 winner, SF2 = bye 2 (slot 5) v QF2 winner, the final, the
    decider between the semi losers; the byes padded at the quarter-finals."""
    if len(team_slots) != 6:
        raise ValueError(f"the byes bracket needs 6 teams, got {len(team_slots)}")
    final_bo = int(final_bo) if int(final_bo or 3) in (1, 3, 5) else 3
    matches = [
        ("quarters_1", "quarters", ("seed", 1), ("seed", 2)),
        ("quarters_2", "quarters", ("seed", 3), ("seed", 4)),
        ("semis_1", "semis", ("seed", 0), ("win", "quarters_1")),
        ("semis_2", "semis", ("seed", 5), ("win", "quarters_2")),
        ("final_1", "final", ("win", "semis_1"), ("win", "semis_2")),
    ]
    stages = [
        Stage(key="quarters", label="QF", full="Quarter-final", series=3),
        Stage(key="bye", label="Bye", full="Quarter-final bye", pad=True, pad_points=BYE_PAD_POINTS),
        Stage(key="semis", label="SF", full="Semi-final", series=3),
        Stage(key="final", label="Final", full="Final", series=final_bo),
    ]
    rem_by_stage = {"quarters": 2, "semis": 1, "final": 0}
    if third_place:
        matches.append(("third_place_1", "third_place", ("lose", "semis_1"), ("lose", "semis_2")))
        stages.append(Stage(key="third_place", label="3rd", full="Third-place decider", series=3))
        rem_by_stage["third_place"] = 0
        rem_by_stage["semis"] = 0  # a semi-final loser plays the decider: no match missed
    return {
        "kind": "single6", "matches": matches, "stages": stages, "rem_by_stage": rem_by_stage, "pad_after": {},
        "advance_match": "final_1", "missed_after": None, "pad_rule": "average", "rounds": 3,
        "bye_pads": [(0, "bye"), (5, "bye")],
    }


def double_elim_spec(team_slots: List[int], grand_final_bo: int) -> Dict[str, Any]:
    from backend.routes import playoff as P

    if len(team_slots) != 8:
        raise ValueError(f"the double-elimination bracket needs 8 teams, got {len(team_slots)}")
    grand_final_bo = int(grand_final_bo) if int(grand_final_bo or 3) in (1, 3, 5) else 3
    layout = {x["key"]: x for x in P._DOUBLE8_LAYOUT}
    stages = []
    for key in P._DOUBLE8_STAGES:
        lo = layout.get(key, {})
        stages.append(Stage(
            key=key, label=_DOUBLE_LABEL.get(key, key), full=str(lo.get("full") or key), section=str(lo.get("section") or "playoff"),
            section_title=str(lo.get("section_title") or "Playoffs"), bracket=str(lo.get("bracket") or "playoff"),
            opener=bool(lo.get("opener")), pad=bool(lo.get("pad")), series=grand_final_bo if key == "grand_final" else 3,
        ))
    return {
        "kind": "double", "matches": list(P._DOUBLE8_MATCHES), "stages": stages, "rem_by_stage": dict(P._DOUBLE8_REM),
        "pad_after": {k: v[0] for k, v in P._DOUBLE8_PAD_AFTER.items()}, "advance_match": "grand_final",
        "missed_after": {k: list(v) for k, v in P._DOUBLE8_MISSED_AFTER.items()}, "pad_rule": "average", "rounds": P._DOUBLE8_ROUNDS_TOTAL,
    }


# Events valued as a 16-team double-elimination bracket although the fantasy
# game prices more teams than it has slots (DraculaN S8: eight small groups
# feed it, the draw unknown). `shared` = the teams competing for fewer slots
# than their number; each sample leaves the extra team(s) out at random and
# plays the one left out in a twin of the sample (same draw and match dice,
# in place of a random other shared team), so every team is valued as if it
# qualified.
EVENT_DE16: Dict[int, Dict[str, Any]] = {
    681: {"shared": [1735, 64, 12]},  # Luminosity, INFINITE, Monte (Group H, two places)
}
DE16_SAMPLES = 20000
DE16_SEED = 681

_DE16_STAGES = [
    Stage(key="ub_r16", label="UB R1", full="Upper round 1", section="upper", section_title="Upper bracket", bracket="upper", opener=True),
    Stage(key="ub_qf", label="UB QF", full="Upper quarter-final", section="upper", section_title="Upper bracket", bracket="upper"),
    Stage(key="bye_r3", label="Bye", full="Round 3 bye", section="upper", section_title="Upper bracket", bracket="upper", pad=True),
    Stage(key="ub_sf", label="UB SF", full="Upper semi-final", section="upper", section_title="Upper bracket", bracket="upper"),
    Stage(key="bye_r5", label="Bye", full="Round 5 bye", section="upper", section_title="Upper bracket", bracket="upper", pad=True),
    Stage(key="ub_final", label="UB Final", full="Upper final", section="upper", section_title="Upper bracket", bracket="upper"),
    Stage(key="bye_r7", label="Bye", full="Round 7 bye", section="upper", section_title="Upper bracket", bracket="upper", pad=True),
    Stage(key="lb_r1", label="LB R1", full="Lower round 1", section="lower", section_title="Lower bracket", bracket="lower"),
    Stage(key="lb_r2", label="LB R2", full="Lower round 2", section="lower", section_title="Lower bracket", bracket="lower"),
    Stage(key="lb_r3", label="LB R3", full="Lower round 3", section="lower", section_title="Lower bracket", bracket="lower"),
    Stage(key="lb_sf", label="LB SF", full="Lower semi-final", section="lower", section_title="Lower bracket", bracket="lower"),
    Stage(key="lb_final", label="LB Final", full="Lower final", section="lower", section_title="Lower bracket", bracket="lower"),
    Stage(key="cons_final", label="Cons. Final", full="Consolidation final", section="lower", section_title="Lower bracket", bracket="lower"),
    Stage(key="grand_final", label="Grand Final", full="Grand final", section="upper", section_title="Upper bracket", bracket="upper"),
]


def _de16_matches() -> List[tuple]:
    """HLTV's doubleElimination16 routing: opening round 1v2 .. 15v16, the
    upper quarter-final losers into lower round 2 in reverse order, the upper
    semi losers into the lower semis, the upper-final loser into the
    consolidation final."""
    m: List[tuple] = []
    for i in range(8):
        m.append((f"ub_r16_{i + 1}", "ub_r16", ("seed", 2 * i), ("seed", 2 * i + 1)))
    for i in range(4):
        m.append((f"ub_qf_{i + 1}", "ub_qf", ("win", f"ub_r16_{2 * i + 1}"), ("win", f"ub_r16_{2 * i + 2}")))
    for i in range(4):
        m.append((f"lb_r1_{i + 1}", "lb_r1", ("lose", f"ub_r16_{2 * i + 1}"), ("lose", f"ub_r16_{2 * i + 2}")))
    for i in range(4):
        m.append((f"lb_r2_{i + 1}", "lb_r2", ("lose", f"ub_qf_{4 - i}"), ("win", f"lb_r1_{i + 1}")))
    m += [("ub_sf_1", "ub_sf", ("win", "ub_qf_1"), ("win", "ub_qf_2")), ("ub_sf_2", "ub_sf", ("win", "ub_qf_3"), ("win", "ub_qf_4"))]
    m += [("lb_r3_1", "lb_r3", ("win", "lb_r2_1"), ("win", "lb_r2_2")), ("lb_r3_2", "lb_r3", ("win", "lb_r2_3"), ("win", "lb_r2_4"))]
    m += [("lb_sf_1", "lb_sf", ("lose", "ub_sf_1"), ("win", "lb_r3_1")), ("lb_sf_2", "lb_sf", ("lose", "ub_sf_2"), ("win", "lb_r3_2"))]
    m += [("ub_final", "ub_final", ("win", "ub_sf_1"), ("win", "ub_sf_2")), ("lb_final", "lb_final", ("win", "lb_sf_1"), ("win", "lb_sf_2"))]
    m += [("cons_final", "cons_final", ("lose", "ub_final"), ("win", "lb_final"))]
    m += [("grand_final", "grand_final", ("win", "ub_final"), ("win", "cons_final"))]
    return m


# Eight scheduled rounds: UB R1 · UB QF + LB R1 · LB R2 · UB SF + LB R3 ·
# LB SF · UB final + LB final · consolidation final · grand final. Upper
# winners sit out rounds 3, 5 and 7 (padded with their real games' average);
# a team knocked out in round r is charged -3 for each of the 8 - r rounds left.
_DE16_REM = {"lb_r1": 6, "lb_r2": 5, "lb_r3": 4, "lb_sf": 3, "lb_final": 2, "cons_final": 1}
_DE16_PAD_AFTER = {"ub_qf": "bye_r3", "ub_sf": "bye_r5", "ub_final": "bye_r7"}
_DE16_LOWER = ["lb_r1", "lb_r2", "lb_r3", "lb_sf", "lb_final", "cons_final", "grand_final"]


def double16_spec(team_ids: List[int], grand_final_bo: int, shared: List[int]) -> Dict[str, Any]:
    if len(team_ids) < 16:
        raise ValueError(f"the 16-team double elimination needs 16+ teams, got {len(team_ids)}")
    extra = len(team_ids) - 16
    shared = [int(t) for t in shared or [] if int(t) in {int(x) for x in team_ids}]
    if extra and (extra != 1 or len(shared) < 2):
        raise ValueError(f"{len(team_ids)} teams for 16 slots: one extra team in a shared pool of 2+ is modelled")
    grand_final_bo = int(grand_final_bo) if int(grand_final_bo or 3) in (1, 3, 5) else 3
    stages = [Stage(**{**st.__dict__, "series": grand_final_bo if st.key == "grand_final" else 3}) for st in _DE16_STAGES]
    return {
        "kind": "double16", "matches": _de16_matches(), "stages": stages, "rem_by_stage": dict(_DE16_REM),
        "pad_after": dict(_DE16_PAD_AFTER), "advance_match": "grand_final",
        "missed_after": {k: _DE16_LOWER[i + 1:] for i, k in enumerate(_DE16_LOWER[:-1])}, "pad_rule": "average",
        "rounds": 8, "shared": shared, "sampled": True,
    }


def double16_paths(spec: Dict[str, Any], team_ids: List[int], probs_by_series: Dict[int, Any],
                   n: int = DE16_SAMPLES, seed: int = DE16_SEED) -> Paths:
    """The sampled 16-team double elimination: a random draw of the present
    teams into the 16 slots per sample, the match dice shared with the twin
    run that plays the left-out shared team (its rows replace the absent
    team's). Weights are uniform; outcome_prob is the bracket's own odds."""
    import numpy as np

    rng = np.random.default_rng(int(seed))
    T = len(team_ids)
    stages = spec["stages"]
    S = len(stages)
    pos = {st.key: i for i, st in enumerate(stages)}
    matches = spec["matches"]
    Mn = len(matches)
    rows = np.arange(n)
    U = rng.random((n, Mn))
    keys = rng.random((n, T))
    out = np.full(n, -1, dtype=np.int64)
    perm2 = None
    if T > 16:
        others = np.asarray([team_ids.index(int(t)) for t in spec["shared"]], dtype=np.int64)
        out = others[rng.integers(0, len(others), n)]
        keys[rows, out] = np.inf
    perm = np.argsort(keys, axis=1)[:, :16]
    if T > 16:
        # the twin: the left-out team takes the slot of another shared team
        pick = rng.random((n, len(others)))
        pick[others[None, :] == out[:, None]] = -1.0
        swap = others[np.argmax(pick, axis=1)]
        perm2 = np.where(perm == swap[:, None], out[:, None], perm)

    def run(slot_team):
        opp = np.full((n, T, S), -1, np.int16)
        won = np.full((n, T, S), -1, np.int8)
        bo = np.zeros((n, T, S), np.int8)
        mno = np.zeros((n, T, S), np.int16)
        pad = np.zeros((n, T, S), np.int8)
        pen = np.zeros((n, T))
        elim = np.full((n, T), -1, np.int8)
        adv = np.zeros((n, T), bool)
        played = np.zeros((n, T), np.int64)
        prob = np.ones(n)
        W: Dict[str, Any] = {}
        L: Dict[str, Any] = {}
        ma = np.zeros((n, Mn), np.int16)
        mb = np.zeros((n, Mn), np.int16)
        mw = np.zeros((n, Mn), np.int16)
        for m_i, (key, sk, fa, fb) in enumerate(matches):
            s = pos[sk]
            series = int(stages[s].series)
            a = slot_team[:, int(fa[1])] if fa[0] == "seed" else (W if fa[0] == "win" else L)[str(fa[1])]
            b = slot_team[:, int(fb[1])] if fb[0] == "seed" else (W if fb[0] == "win" else L)[str(fb[1])]
            p_a = probs_by_series[series][a, b]
            b_wins = U[:, m_i] >= p_a
            w_ = np.where(b_wins, b, a)
            l_ = np.where(b_wins, a, b)
            prob *= np.where(b_wins, 1.0 - p_a, p_a)
            played[rows, a] += 1
            played[rows, b] += 1
            opp[rows, a, s] = b
            opp[rows, b, s] = a
            won[rows, w_, s] = 1
            won[rows, l_, s] = 0
            bo[rows, a, s] = series
            bo[rows, b, s] = series
            mno[rows, a, s] = played[rows, a]
            mno[rows, b, s] = played[rows, b]
            rem = int(spec["rem_by_stage"].get(sk, 0))
            if rem > 0:
                pen[rows, l_] += -3.0 * rem
                elim[rows, l_] = s
            if sk in spec["pad_after"]:
                pad[rows, w_, pos[spec["pad_after"][sk]]] = 1
            W[key], L[key] = w_, l_
            ma[:, m_i], mb[:, m_i], mw[:, m_i] = a, b, w_
            if key == spec["advance_match"]:
                adv[rows, w_] = True
        return opp, won, bo, mno, pad, pen, elim, adv, prob, ma, mb, mw

    opp, won, bo, mno, pad, pen, elim, adv, prob, ma, mb, mw = run(perm)
    if perm2 is not None:
        t_opp, t_won, t_bo, t_mno, t_pad, t_pen, t_elim, t_adv = run(perm2)[:8]
        opp[rows, out], won[rows, out], bo[rows, out] = t_opp[rows, out], t_won[rows, out], t_bo[rows, out]
        mno[rows, out], pad[rows, out], pen[rows, out] = t_mno[rows, out], t_pad[rows, out], t_pen[rows, out]
        elim[rows, out], adv[rows, out] = t_elim[rows, out], t_adv[rows, out]
    missed = {pos[k]: [pos[x] for x in v] for k, v in spec["missed_after"].items()}
    return Paths(
        team_ids=[int(t) for t in team_ids], stages=list(stages), opp=opp, won=won, bo=bo, match_no=mno, pad=pad, pen=pen,
        elim_stage=elim, advance=adv, idle_done=np.zeros((n, T, S), dtype=bool), weight=np.full(n, 1.0 / n),
        outcome_prob=prob, missed_after=missed, pad_rule=spec["pad_rule"], kind="double16",
        extra={"matches": [list(x) for x in matches], "n_matches": Mn, "match_a": ma, "match_b": mb, "match_w": mw},
    )


def bracket_spec(kind: str, team_slots: List[int], third_place: bool, final_bo: int, shared: Optional[List[int]] = None) -> Dict[str, Any]:
    if str(kind) == "double16":
        return double16_spec(team_slots, final_bo, shared or [])
    if str(kind) == "double":
        return double_elim_spec(team_slots, final_bo)
    if str(kind) == "single6":
        return single6_spec(team_slots, third_place, final_bo)
    return single_elim_spec(team_slots, third_place, final_bo)


def bracket_series(spec: Dict[str, Any]) -> List[int]:
    return sorted({int(st.series) for st in spec["stages"] if not st.pad})


def bracket_paths_for(spec: Dict[str, Any], team_slots: List[int], probs_by_series: Dict[int, Any]) -> Paths:
    if spec.get("kind") == "double16":
        return double16_paths(spec, team_slots, probs_by_series)
    return bracket_paths(
        [int(t) for t in team_slots], spec["matches"], spec["stages"], spec["rem_by_stage"], spec["pad_after"],
        spec["advance_match"], probs_by_series, pad_rule=spec["pad_rule"], missed_after=spec["missed_after"], kind=spec["kind"],
        bye_pads=spec.get("bye_pads"),
    )


def picks_to_code(spec: Dict[str, Any], picks: Dict[str, int], team_slots: List[int]) -> Optional[int]:
    """The outcome code of a complete set of winner picks (match key ->
    winning team id), None while any match is unresolved."""
    winners: Dict[str, int] = {}
    losers: Dict[str, int] = {}
    code = 0
    for key, _stage, fa, fb in spec["matches"]:
        a = int(team_slots[int(fa[1])]) if fa[0] == "seed" else (winners if fa[0] == "win" else losers).get(str(fa[1]))
        b = int(team_slots[int(fb[1])]) if fb[0] == "seed" else (winners if fb[0] == "win" else losers).get(str(fb[1]))
        if a is None or b is None:
            return None
        w = picks.get(str(key))
        if w is None or int(w) not in (a, b):
            return None
        bit = 1 if int(w) == b else 0
        code = (code << 1) | bit
        winners[str(key)] = int(w)
        losers[str(key)] = b if int(w) == a else a
    return code
