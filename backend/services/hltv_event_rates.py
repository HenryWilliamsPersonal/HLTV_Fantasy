"""HLTV's own per-player booster / role trigger rates, kept PER EVENT.

players.boosters_json holds only the latest rates, and HLTV empties an
event's triggerrates feed once the event is over, so without this table the
rates a past event was played with are gone (and the trigger model cannot be
tested against them without a leak).

Sources:
  - the import's trigger back-fill (rates read before the event, through the
    app's own lineup) -> store()
  - capture(): while an event is live, any team's
    /overview/{team}/draft/{event}/triggerrates/json gives that team's five
    players; the field read's lineups pick the fewest teams that cover every
    priced player of the event.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, Iterable, List, Optional

from backend.data.db import connect

logger = logging.getLogger(__name__)

# HLTV's booster / role ids, in the engine's index order
BOOSTER_SOURCE_IDS = [2, 3, 5, 8, 9, 13, 16, 18, 19, 20, 21, 22, 23, 26, 27, 28, 29, 33]
ROLE_SOURCE_IDS = [0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13]
FEEDS_PER_SESSION = 40
RECAPTURE_AFTER_S = 6 * 3600.0
MIN_COVERAGE = 0.9

_READY = False
_LAST_TRY: Dict[int, float] = {}


def _ensure() -> None:
    global _READY
    if _READY:
        return
    conn = connect()
    try:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS hltv_event_trigger_rates (
                   event_id      INTEGER NOT NULL,
                   player_id     INTEGER NOT NULL,
                   boosters_json TEXT,
                   roles_json    TEXT,
                   source        TEXT,
                   read_at       REAL,
                   PRIMARY KEY (event_id, player_id))"""
        )
        conn.commit()
    finally:
        conn.close()
    _READY = True


def parse_entry(entry: Dict[str, Any]) -> Optional[tuple]:
    """(player id, {engine booster idx: rate}, {engine role idx: {major, minor}})
    from one playerTriggerRates entry; empty dicts when HLTV sent none."""
    pid = (entry.get("playerId") or {}).get("playerId")
    if pid is None:
        return None
    braw = entry.get("boosterIdToTriggerRate") or {}
    rraw = entry.get("roleIdToTriggerRate") or {}
    boosters = {str(i): float(((braw.get(str(s)) or {}).get("value")) or 0.0) for i, s in enumerate(BOOSTER_SOURCE_IDS)} if braw else {}
    roles = {}
    if rraw:
        for i, s in enumerate(ROLE_SOURCE_IDS):
            r = rraw.get(str(s)) or {}
            roles[str(i)] = {
                "major": float(((r.get("maxPoints") or {}).get("value")) or 0.0),
                "minor": float(((r.get("smallPoints") or {}).get("value")) or 0.0),
            }
    return int(pid), boosters, roles


def store(event_id: int, ptr_list: Iterable[Dict[str, Any]], source: str) -> int:
    """Keep these playerTriggerRates entries as the event's rates. A player
    already stored keeps the FIRST rates read (the ones the event started with)."""
    _ensure()
    rows = []
    now = time.time()
    for entry in ptr_list or []:
        got = parse_entry(entry)
        if got and got[1]:
            pid, b, r = got
            rows.append((int(event_id), pid, json.dumps(b), json.dumps(r), source, now))
    if not rows:
        return 0
    conn = connect()
    try:
        conn.executemany("INSERT OR IGNORE INTO hltv_event_trigger_rates VALUES (?, ?, ?, ?, ?, ?)", rows)
        conn.commit()
    finally:
        conn.close()
    return len(rows)


def stored(event_id: int) -> Dict[int, Dict[str, Any]]:
    _ensure()
    conn = connect()
    try:
        return {
            int(r[0]): {"boosters": json.loads(r[1] or "{}"), "roles": json.loads(r[2] or "{}"), "source": r[3], "read_at": r[4]}
            for r in conn.execute("SELECT player_id, boosters_json, roles_json, source, read_at FROM hltv_event_trigger_rates WHERE event_id = ?", (int(event_id),))
        }
    finally:
        conn.close()


def _cover(players: set, lineups: Dict[int, set]) -> List[int]:
    """Greedy set cover: teams in the order that adds the most uncovered players."""
    left, picked = set(players), []
    pool = {t: p & left for t, p in lineups.items() if p & left}
    while left and pool:
        t = max(pool, key=lambda k: (len(pool[k]), -k))
        picked.append(t)
        left -= pool.pop(t)
        pool = {k: p & left for k, p in pool.items() if p & left}
    return picked


def capture(event_id: int) -> Dict[str, Any]:
    """Read the rates of every priced player of a LIVE event through the
    field's teams (HLTV empties the feed when the event ends)."""
    from backend.data.event_db import get_event_price_map
    from backend.services import fantasy_field
    from backend.services.fantasy_field import _fetch_feeds
    from backend.services.hltv_browser import run_hltv_browser_session
    from backend.services.my_team import ENTRY_URL

    eid = int(event_id)
    players = {int(p) for p in (get_event_price_map(eid) or {})}
    have = set(stored(eid))
    want = players - have
    if not want:
        return {"event_id": eid, "players": len(players), "stored": len(have), "read": 0}
    teams = fantasy_field.teams(eid)
    if not teams:
        return {"event_id": eid, "error": "no field read for this event"}
    league = int(teams[0]["league_id"])
    lineups = {}
    for t in teams:
        ids = {int(p["player_id"]) for p in (t.get("players") or []) if isinstance(p, dict) and p.get("player_id")}
        if ids:
            lineups[int(t["team_id"])] = ids
    picks = _cover(want, lineups)
    base = f"https://www.hltv.org/fantasy/{eid}/league/{league}/overview/"
    got = 0
    for i in range(0, len(picks), FEEDS_PER_SESSION):
        urls = [f"{base}{t}/draft/{eid}/triggerrates/json" for t in picks[i:i + FEEDS_PER_SESSION]]
        answers = run_hltv_browser_session(ENTRY_URL, lambda d, u=urls: _fetch_feeds(d, u), wait_text=None, timeout_ms=60000) or []
        for ans in answers:
            if int((ans or {}).get("status") or 0) != 200:
                continue
            try:
                ptr = json.loads(str(ans.get("text") or "{}")).get("playerTriggerRates") or []
            except Exception:  # noqa: BLE001
                continue
            got += store(eid, ptr, "field")
    now_have = set(stored(eid))
    out = {"event_id": eid, "players": len(players), "stored": len(now_have & players), "teams_read": len(picks), "uncoverable": len(want - set().union(*lineups.values()) if lineups else want)}
    logger.info("HLTV event rates: %s", out)
    return out


def auto_capture(entries: List[Dict[str, Any]], now: Optional[float] = None) -> Optional[str]:
    """For a live event whose rates are not yet stored for most players:
    capture once its field is read (retried every RECAPTURE_AFTER_S)."""
    from backend.data.event_db import get_event_price_map
    from backend.services import fantasy_field

    now = float(now or time.time())
    for e in entries or []:
        if e.get("status") != "live":
            continue
        eid = int(e["event_id"])
        if now - _LAST_TRY.get(eid, 0.0) < RECAPTURE_AFTER_S:
            continue
        players = {int(p) for p in (get_event_price_map(eid) or {})}
        if not players or len(set(stored(eid)) & players) >= MIN_COVERAGE * len(players):
            continue
        st = fantasy_field.status(eid)
        if st.get("running") or not st.get("teams_stored"):
            continue
        _LAST_TRY[eid] = now
        res = capture(eid)
        return f"rates captured for {eid}: {res.get('stored')}/{res.get('players')}"
    return None
