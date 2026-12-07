"""HLTV Top 20 players of the year: the predicted list and the prediction-game
entry with the most expected points (services/top20.py)."""
from __future__ import annotations

import threading

from fastapi import APIRouter, HTTPException

from backend.data.db import connect
from backend.services import top20

router = APIRouter()
_LOCK = threading.Lock()
_CACHE: dict = {}  # year -> (signature, result)


def _signature(conn, year: int):
    return conn.execute(
        "SELECT count(*), max(imported_at) FROM hltv_results WHERE substr(match_date,1,4)=?",
        (str(year),)).fetchone()


@router.get("/{year}")
def prediction(year: int):
    if year not in top20.EVENT_TIERS:
        raise HTTPException(status_code=404, detail="No event tiers for that year")
    with _LOCK:
        conn = connect()
        try:
            sig = tuple(_signature(conn, year))
            hit = _CACHE.get(year)
            if hit and hit[0] == sig:
                return hit[1]
            result = top20.predict(conn, year)
        finally:
            conn.close()
        result["actual"] = top20.LISTS.get(year)
        _CACHE[year] = (sig, result)
        return result
