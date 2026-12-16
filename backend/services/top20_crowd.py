"""The HLTV Top 20 prediction game's crowd: other entrants' lists, read from
the game's public pages and averaged.

The game page of any entrant (/top20/predictions/{year}/{userId}) carries that
entrant's 20 picks in its data-top20-predictions-json attribute, plus one page
of the game's leaderboard; /top20/json?top20Id={year}&offset=N serves any
leaderboard page (10 entrants). A read samples random leaderboard pages for
entrant ids, then reads each entrant's picks. Pages are
fetched inside one loaded HLTV page and parsed there, so only the ids travel
back. Stored per year and entrant (top20_crowd); a later read adds entrants.
"""
from __future__ import annotations

import json
import logging
import random
import threading
import time
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

SAMPLE = 1500   # entrants per read
CHUNK = 3       # fetches at once
PAUSE = 0.6     # seconds between chunks
PER_SESSION = 60  # fetches per browser session (the browser is free between)

_STATE: Dict[str, Any] = {"running": False, "done": 0, "total": 0, "message": "", "started_at": None}
_LOCK = threading.Lock()

# fetch each page, pull the predictions JSON out of its attribute, return
# {status, total, standing: [userId], picks: [playerId|null] (or null)}
_FETCH_JS = """
const [urls, done] = arguments;
const pick = (text) => {
  if (text.trim().startsWith('{')) {
    const j = JSON.parse(text);
    return {standing: (j.standing || []).map((x) => x.userId)};
  }
  const m = text.match(/data-top20-predictions-json="([^"]*)"/);
  if (!m) return null;
  const ta = document.createElement('textarea');
  ta.innerHTML = m[1];
  const d = JSON.parse(ta.value);
  const res = (d.results || []).map((r) => (r && r.predictedPlayer && r.predictedPlayer.id) ? r.predictedPlayer.id.playerId : null);
  const cur = ((d.currentPredictions || {}).predictedPlayers || []).map((p) => (p && p.id) ? p.id.playerId : null);
  return {total: d.totalPlayers || null, picks: res.length ? res : cur};
};
Promise.all(urls.map((u) => fetch(u, {credentials: 'same-origin'})
  .then((r) => r.text().then((t) => {
    try { return Object.assign({status: r.status}, pick(t) || {}); }
    catch (e) { return {status: -1, error: String(e)}; }
  }))
  .catch((e) => ({status: 0, error: String(e)}))))
  .then(done);
"""


def _conn():
    from backend.data.db import connect
    conn = connect()
    ensure_schema(conn)
    return conn


def ensure_schema(conn) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS top20_crowd (
        year INTEGER, user_id INTEGER, picks_json TEXT, read_at REAL, PRIMARY KEY (year, user_id))""")
    conn.commit()


def _fetch(paths: List[str]) -> Dict[str, dict]:
    from backend.services.hltv_browser import run_hltv_browser_session

    def session(driver):
        driver.set_script_timeout(120)
        out: Dict[str, dict] = {}
        for i in range(0, len(paths), CHUNK):
            part = paths[i:i + CHUNK]
            backoff = 15.0
            for attempt in range(4):
                res = driver.execute_async_script(_FETCH_JS, part) or []
                codes = [int((r or {}).get("status") or 0) for r in res]
                if any(c == 429 for c in codes) and attempt < 3:
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                out.update({u: (r or {}) for u, r in zip(part, res)})
                break
            time.sleep(PAUSE)
        return out

    return run_hltv_browser_session("https://www.hltv.org/news", session, timeout_ms=60000) or {}


def _fetch_all(paths: List[str]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for i in range(0, len(paths), PER_SESSION):
        out.update(_fetch(paths[i:i + PER_SESSION]))
    return out


def read(year: int, sample: int = SAMPLE, seed_user: Optional[int] = None) -> str:
    if not _LOCK.acquire(blocking=False):
        return "already running"
    try:
        _STATE.update(running=True, done=0, total=0, message="leaderboard", started_at=time.time())
        conn = _conn()
        have = {r[0] for r in conn.execute("SELECT user_id FROM top20_crowd WHERE year = ?", (year,))}
        base = f"/top20/predictions/{year}/{int(seed_user or 1057)}"
        first = _fetch([base]).get(base) or {}
        if int(first.get("status") or 0) != 200:
            raise RuntimeError(f"game page: status {first.get('status')} {first.get('error') or ''}")
        total = int(first.get("total") or 0)
        if not total:
            raise RuntimeError("no leaderboard on the game page")
        pages = list(range(0, total, 10))
        random.shuffle(pages)
        pages = pages[: max(1, (int(sample) + 9) // 10)]
        _STATE.update(message=f"{len(pages)} leaderboard pages of {total} entrants", total=len(pages))
        users: List[int] = []
        bad: Dict[int, int] = {}
        for i in range(0, len(pages), PER_SESSION):
            got = _fetch([f"/top20/json?top20Id={year}&offset={o}" for o in pages[i:i + PER_SESSION]])
            for r in got.values():
                code = int(r.get("status") or 0)
                if code != 200:
                    bad[code] = bad.get(code, 0) + 1
                    continue
                users += [int(u) for u in r.get("standing") or [] if u]
            _STATE.update(done=min(len(pages), i + PER_SESSION))
        if not users:
            first_err = next((r.get("error") for r in got.values() if r.get("error")), None)
            raise RuntimeError(f"no entrants on the leaderboard pages (statuses {bad or 'all 200'}, {first_err or 'no table found'})")
        todo = [u for u in dict.fromkeys(users) if u not in have][: int(sample)]
        _STATE.update(message=f"{len(todo)} entrants", done=0, total=len(todo))
        n = 0
        for i in range(0, len(todo), PER_SESSION):
            part = todo[i:i + PER_SESSION]
            got = _fetch([f"/top20/predictions/{year}/{u}" for u in part])
            with conn:
                for u in part:
                    r = got.get(f"/top20/predictions/{year}/{u}")
                    if r is None or int(r.get("status") or 0) != 200:
                        continue
                    picks = [int(p) if p else None for p in (r.get("picks") or [])]
                    conn.execute("INSERT OR REPLACE INTO top20_crowd VALUES (?,?,?,?)", (year, u, json.dumps(picks), time.time()))
                    n += 1
            _STATE.update(done=min(len(todo), i + PER_SESSION))
        conn.close()
        note = f"{n} entrants read ({total} in the game)"
        _STATE.update(message=note)
        log.info("Top 20 crowd %s: %s", year, note)
        return note
    except Exception as exc:  # noqa: BLE001
        log.warning("Top 20 crowd read failed", exc_info=True)
        _STATE.update(message=f"failed: {exc}")
        return f"failed: {exc}"
    finally:
        _STATE.update(running=False)
        _LOCK.release()


def start(year: int, sample: int = SAMPLE) -> str:
    if _STATE.get("running"):
        return "already running"
    threading.Thread(target=read, args=(int(year), int(sample)), name="top20-crowd", daemon=True).start()
    return "started"


def status() -> Dict[str, Any]:
    return dict(_STATE)


def crowd(conn, year: int) -> Optional[Dict[str, Any]]:
    """The averaged lists: per player the share of lists naming him, his
    average position where named, and his Borda points (21 - position, 0 when
    left out) per list; the consensus order = Borda points. Lists with fewer
    than 20 picks are left out."""
    ensure_schema(conn)
    lists = []
    for (js,) in conn.execute("SELECT picks_json FROM top20_crowd WHERE year = ?", (year,)):
        picks = json.loads(js or "[]")
        if len(picks) == 20 and all(picks):
            lists.append([int(p) for p in picks])
    if not lists:
        return None
    n = len(lists)
    named: Dict[int, int] = {}
    pos_sum: Dict[int, int] = {}
    borda: Dict[int, float] = {}
    at: Dict[int, List[int]] = {}
    for picks in lists:
        for i, pid in enumerate(picks):
            named[pid] = named.get(pid, 0) + 1
            pos_sum[pid] = pos_sum.get(pid, 0) + i + 1
            borda[pid] = borda.get(pid, 0.0) + (20 - i)
            at.setdefault(pid, [0] * 20)[i] += 1
    order = sorted(borda, key=lambda p: -borda[p])
    players = {
        str(pid): {
            "rank": k + 1, "share": named[pid] / n, "avg_pos": pos_sum[pid] / named[pid], "points": borda[pid] / n,
            "modal_pos": max(range(20), key=lambda i: at[pid][i]) + 1,
        }
        for k, pid in enumerate(order)
    }
    return {"lists": n, "order": order[:40], "players": players}
