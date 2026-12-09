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
    from backend.services import top20_history
    top20_history.ensure_schema(conn)
    return conn.execute(
        "SELECT (SELECT count(*) FROM top20_awards), (SELECT count(*) FROM top20_events),"
        " (SELECT max(read_at) FROM top20_events), (SELECT max(read_at) FROM top20_year_pages), (SELECT max(read_at) FROM top20_evp_articles)").fetchone()


@router.get("/{year}")
def prediction(year: int):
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
        if result.get("missing"):
            raise HTTPException(status_code=404, detail=f"No award events read for {year} yet")
        _CACHE[year] = (sig, result)
        return result
