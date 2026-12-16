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


@router.get("/crowd/status")
def crowd_status():
    from backend.services import top20_crowd
    return top20_crowd.status()


@router.post("/{year}/crowd/read")
def crowd_read(year: int, sample: int = 1500):
    """Read a random sample of the prediction game's entrants' lists."""
    from backend.services import top20_crowd
    return {"status": top20_crowd.start(year, max(10, min(int(sample), 20000)))}


@router.get("/{year}")
def prediction(year: int):
    from backend.services import top20_crowd

    with _LOCK:
        conn = connect()
        try:
            sig = tuple(_signature(conn, year))
            hit = _CACHE.get(year)
            if hit and hit[0] == sig:
                result = hit[1]
            else:
                result = top20.predict(conn, year)
                if not result.get("missing"):
                    _CACHE[year] = (sig, result)
            crowd = top20_crowd.crowd(conn, year)
        finally:
            conn.close()
        if result.get("missing"):
            raise HTTPException(status_code=404, detail=f"No award events read for {year} yet")
        return {**result, "crowd": crowd}
