"""History for the Top 20 model: HLTV's MVP/EVP awards and, for years before
the stored scoreboards (Oct 2023), every award event's player stats and
placements, read through the app's HLTV browser and kept in the
top20_history tables.

Pages:
  /players/mvp, /players/evp   every award ever given: player, event id,
                               HLTV event tier (T1-T3), team, rating, year
  /stats/players?event=ID      the event's player table (maps, rating ...),
                               also with rankingFilter=Top5 (vs top-5 teams)
  /events/ID/slug              the event's placements (team -> place)
"""
from __future__ import annotations

import html as htmllib
import re
from typing import Dict, List

AWARD_URLS = {"mvp": "https://www.hltv.org/players/mvp", "evp": "https://www.hltv.org/players/evp"}

_PLAYER_ROW = re.compile(r'<tr class="table-(?:evp|mvp)-player')
_PLAYER = re.compile(r'href="/player/(\d+)/[^"]*"[^>]*>([^<]+)<')
_AWARD = re.compile(
    r'<tr event-row[^>]*>.*?event-tier (tier\d)">T\d</div>.*?<a href="/events/(\d+)/([^"]+)">([^<]+)</a>'
    r'.*?events-td-team">(.*?)</td>.*?events-td-rating">(.*?)</td>.*?events-td-year">\'(\d+)<', re.S)


def parse_awards(page: str, kind: str) -> List[Dict]:
    start = page.find("multiple-appearances-section-title")
    body = page[page.find("<tbody>", start):] if start >= 0 else page
    out = []
    for chunk in _PLAYER_ROW.split(body)[1:]:
        m = _PLAYER.search(chunk)
        if not m:
            continue
        pid, name = int(m.group(1)), htmllib.unescape(m.group(2)).strip()
        for a in _AWARD.finditer(chunk):
            team = re.search(r'href="/team/(\d+)/[^"]*">([^<]+)<', a.group(5))
            rating = re.search(r'>([\d.]+)</a>(?:<span class="rating-version">([\d.]+)</span>)?', a.group(6))
            out.append({
                "kind": kind, "player_id": pid, "player": name,
                "event_id": int(a.group(2)), "event_slug": a.group(3),
                "event": htmllib.unescape(a.group(4)).strip(), "hltv_tier": int(a.group(1)[-1]),
                "team_id": int(team.group(1)) if team else None,
                "team": htmllib.unescape(team.group(2)).strip() if team else None,
                "rating": float(rating.group(1)) if rating else None,
                "rating_version": rating.group(2) if rating and rating.group(2) else None,
                "year": 2000 + int(a.group(7)),
            })
    return out


_PLACE = re.compile(r">\s*(\d+)(?:-(\d+))?(?:st|nd|rd|th)\s*<")


def parse_placements(page: str) -> List[Dict]:
    """Event page prize distribution: team -> place (a shared place such as
    3-4th becomes its average, 3.5)."""
    start = page.find('class="placements"')
    if start < 0:
        return []
    end = page.find('class="section-header"', start)
    out = []
    for block in page[start:end if end > 0 else None].split('<div class="placement">')[1:]:
        team = re.search(r'href="/team/(\d+)/[^"]*">([^<]+)</a>', block)
        place = _PLACE.search(block)
        if team and place:
            lo = int(place.group(1))
            hi = int(place.group(2) or lo)
            out.append({"team_id": int(team.group(1)), "team": htmllib.unescape(team.group(2)).strip(),
                        "place": (lo + hi) / 2.0})
    return out


_STAT_ROW = re.compile(r"<tr>\s*<td class=\"playerCol[^\"]*\">(.*?)</tr>", re.S)


def parse_event_stats(page: str) -> List[Dict]:
    """The event's player table: player, team, maps, rounds, rating (and the
    rating version the table is in)."""
    start = page.find('<table class="stats-table player-ratings-table')
    if start < 0:
        return []
    table = page[start:page.find("</table>", start)]
    ver = re.search(r'ratingDesc">([\d.]+)<', table)
    out = []
    for row in _STAT_ROW.finditer(table):
        r = row.group(1)
        p = re.search(r'href="/stats/players/(\d+)/[^"?]*[^"]*"[^>]*>([^<]+)</a>', r)
        team = re.search(r'teamCol" data-sort="([^"]*)"', r)
        tid = re.search(r'href="/stats/teams/(\d+)/', r)
        cells = re.findall(r'<td class="statsDetail[^"]*">([^<]*)</td>', r)
        rating = re.search(r'<td class="ratingCol[^"]*">([\d.]+)</td>', r)
        if not (p and rating and cells):
            continue
        out.append({
            "player_id": int(p.group(1)), "player": htmllib.unescape(p.group(2)).strip(),
            "team": htmllib.unescape(team.group(1)).strip() if team else None,
            "team_id": int(tid.group(1)) if tid else None,
            "maps": int(cells[0]) if cells[0].strip().isdigit() else 0,
            "rounds": int(cells[1]) if len(cells) > 1 and cells[1].strip().isdigit() else None,
            "rating": float(rating.group(1)), "rating_version": ver.group(1) if ver else None,
        })
    return out


# ---------------------------------------------------------------- storage
import json
import logging
import threading
import time

log = logging.getLogger(__name__)

FIRST_YEAR = 2016  # EVPs start in 2016


def _conn():
    from backend.data.db import connect
    return connect()


def ensure_schema(conn) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS top20_awards (
            kind TEXT, player_id INTEGER, player TEXT, event_id INTEGER, event_slug TEXT, event TEXT,
            hltv_tier INTEGER, team_id INTEGER, team TEXT, rating REAL, rating_version TEXT, year INTEGER,
            PRIMARY KEY (kind, player_id, event_id));
        CREATE TABLE IF NOT EXISTS top20_events (
            event_id INTEGER PRIMARY KEY, slug TEXT, name TEXT, year INTEGER, hltv_tier INTEGER,
            stats_json TEXT, top5_json TEXT, places_json TEXT, read_at REAL, error TEXT);
    """)


def _rows(conn, sql, args=()):
    cur = conn.execute(sql, args)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur]


def stored_awards(conn) -> List[Dict]:
    ensure_schema(conn)
    return _rows(conn, "SELECT * FROM top20_awards")


def stored_events(conn) -> Dict[int, Dict]:
    ensure_schema(conn)
    out = {}
    for d in _rows(conn, "SELECT * FROM top20_events WHERE read_at IS NOT NULL AND error IS NULL"):
        for k in ("stats_json", "top5_json", "places_json"):
            d[k[:-5]] = json.loads(d.pop(k) or "[]")
        out[d["event_id"]] = d
    return out


# ---------------------------------------------------------------- the read
_STATE = {"running": False, "done": 0, "total": 0, "message": "", "started_at": None}
_LOCK = threading.Lock()


def status() -> Dict:
    return dict(_STATE)


def _fetch(url: str) -> str:
    from backend.services.hltv_browser import fetch_hltv_html
    return fetch_hltv_html(url, yield_to_priority=True)


# Event pages are read from inside one loaded HLTV page (same-origin fetches
# with the browser's own cookies): a full page load runs into the browser's
# 45 s load timeout on these pages, an in-page fetch takes about a second.
_FETCH_JS = """
const [urls, done] = arguments;
Promise.all(urls.map((u) => fetch(u, {credentials: 'same-origin'})
  .then((r) => r.text().then((t) => ({status: r.status, text: t})))
  .catch((e) => ({status: 0, text: String(e)}))))
  .then(done);
"""
BATCH_EVENTS = 10   # events per browser session (the browser is free between)
PAUSE = 1.0         # seconds between one event's fetches and the next


def _event_urls(a: Dict) -> List[str]:
    eid = a["event_id"]
    return [f"/stats/players?event={eid}", f"/stats/players?event={eid}&rankingFilter=Top5",
            f"/events/{eid}/{a['event_slug']}"]


def _read_batch(events: List[Dict]) -> List[tuple]:
    """[(event, [stats page, top-5 page, event page] | error)] for one session."""
    from backend.services.hltv_browser import run_hltv_browser_session

    def session(driver):
        driver.set_script_timeout(90)
        out = []
        for a in events:
            backoff = 15.0
            for attempt in range(4):
                res = driver.execute_async_script(_FETCH_JS, _event_urls(a)) or []
                codes = [int((r or {}).get("status") or 0) for r in res]
                if len(res) == 3 and all(c == 200 for c in codes):
                    out.append((a, [r["text"] for r in res]))
                    break
                if any(c == 429 for c in codes) and attempt < 3:
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                out.append((a, f"HTTP {codes}"))
                break
            time.sleep(PAUSE)
        return out

    return run_hltv_browser_session("https://www.hltv.org/stats", session, timeout_ms=60000) or []


def read(refresh_awards: bool = True) -> str:
    """The award lists, then every award event since FIRST_YEAR not read yet,
    newest first. Awards are given once an event is over, so one read per
    event is final. Resumable: a stop leaves the read events stored."""
    if not _LOCK.acquire(blocking=False):
        return "already running"
    try:
        _STATE.update(running=True, done=0, total=0, message="award lists", started_at=time.time())
        conn = _conn()
        ensure_schema(conn)
        if refresh_awards:
            for kind, url in AWARD_URLS.items():
                rows = parse_awards(_fetch(url), kind)
                if len(rows) < 50:
                    raise RuntimeError(f"{kind} list parsed only {len(rows)} awards")
                with conn:
                    conn.executemany(
                        "INSERT OR REPLACE INTO top20_awards VALUES (:kind,:player_id,:player,:event_id,:event_slug,"
                        ":event,:hltv_tier,:team_id,:team,:rating,:rating_version,:year)", rows)
        events = {}
        for a in stored_awards(conn):
            if a["year"] >= FIRST_YEAR:
                events.setdefault(a["event_id"], a)
        done = {r[0] for r in conn.execute("SELECT event_id FROM top20_events WHERE error IS NULL AND read_at IS NOT NULL")}
        todo = [a for eid, a in events.items() if eid not in done]
        todo.sort(key=lambda a: (-a["year"], -a["event_id"]))
        _STATE.update(total=len(todo))
        read_n = failed = 0
        for i in range(0, len(todo), BATCH_EVENTS):
            batch = todo[i:i + BATCH_EVENTS]
            _STATE.update(message=f"{batch[0]['event']} ({batch[0]['year']})")
            try:
                results = _read_batch(batch)
            except Exception as exc:  # noqa: BLE001 — the next run picks the batch up again
                log.warning("Top 20 history batch failed: %s", exc)
                time.sleep(30)
                continue
            for a, pages in results:
                if isinstance(pages, str):
                    stats, top5, places, err = [], [], [], pages
                else:
                    stats, top5, places = (parse_event_stats(pages[0]), parse_event_stats(pages[1]),
                                           parse_placements(pages[2]))
                    err = None if stats else "no player table"
                failed += err is not None
                with conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO top20_events VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (a["event_id"], a["event_slug"], a["event"], a["year"], a["hltv_tier"], json.dumps(stats),
                         json.dumps(top5), json.dumps(places), time.time(), err))
                read_n += 1
                _STATE.update(done=read_n)
        conn.close()
        note = f"{len(events)} award events, {read_n - failed} read" + (f", {failed} failed" if failed else "")
        _STATE.update(message=note)
        log.info("Top 20 history: %s", note)
        return note
    finally:
        _STATE.update(running=False)
        _LOCK.release()


def start(refresh_awards: bool = True) -> str:
    if _STATE["running"]:
        return "Top 20 history read already running"
    threading.Thread(target=read, args=(refresh_awards,), name="top20-history", daemon=True).start()
    return "Top 20 history read started"


def resume_if_incomplete() -> None:
    """At startup: finish an interrupted read (no award list yet, or award
    events without their pages) without re-reading the award lists."""
    conn = _conn()
    try:
        ensure_schema(conn)
        n_awards = conn.execute("SELECT count(*) FROM top20_awards").fetchone()[0]
        missing = conn.execute(
            "SELECT count(DISTINCT a.event_id) FROM top20_awards a LEFT JOIN top20_events e ON e.event_id=a.event_id"
            " AND e.error IS NULL WHERE a.year>=? AND e.event_id IS NULL", (FIRST_YEAR,)).fetchone()[0]
    finally:
        conn.close()
    if n_awards == 0 or missing:
        log.info("Top 20 history: %s awards stored, %s events to read; starting", n_awards, missing)
        start(refresh_awards=n_awards == 0)
