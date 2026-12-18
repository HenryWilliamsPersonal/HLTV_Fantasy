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
        CREATE TABLE IF NOT EXISTS top20_news_months (
            year INTEGER, month INTEGER, links_json TEXT, read_at REAL, PRIMARY KEY (year, month));
        CREATE TABLE IF NOT EXISTS top20_evp_articles (
            url TEXT PRIMARY KEY, year INTEGER, sections_json TEXT, read_at REAL);
        CREATE TABLE IF NOT EXISTS top20_year_pages (
            year INTEGER, page TEXT, rows_json TEXT, read_at REAL, PRIMARY KEY (year, page));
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


def stored_year_pages(conn) -> Dict[int, Dict[str, List[Dict]]]:
    """year -> page key -> parsed rows."""
    ensure_schema(conn)
    out: Dict[int, Dict[str, List[Dict]]] = {}
    for d in _rows(conn, "SELECT year, page, rows_json FROM top20_year_pages"):
        out.setdefault(d["year"], {})[d["page"]] = json.loads(d["rows_json"] or "[]")
    return out


# ---------------------------------------------------------------- year pages
# HLTV's own full-year stat tables, the numbers the committee quotes on the
# list's player cards: the main table (rating 3.0, round swing, eco swing,
# net kills) over all matches / big events / against top-20 and top-5 teams,
# and the attribute leaderboards' 0-100 role scores at big events.
YEAR_FROM = 2018  # the first published list the model backtests
_MAIN_PAGES = {
    "all": "", "big": "&matchType=BigEvents", "top20": "&rankingFilter=Top20",
    "big_top20": "&matchType=BigEvents&rankingFilter=Top20", "big_top5": "&matchType=BigEvents&rankingFilter=Top5",
}
_ATTR_PAGES = ("opening", "closing", "entrying", "sniping", "trading", "grenades")


def year_page_urls(year: int) -> Dict[str, str]:
    q = f"startDate={year}-01-01&endDate={year}-12-31&minMapCount=10"
    urls = {k: f"/stats/players?{q}{f}" for k, f in _MAIN_PAGES.items()}
    urls.update({f"attr_{a}": f"/stats/players/{a}?{q}&matchType=BigEvents" for a in _ATTR_PAGES})
    return urls


_YEAR_ROW = re.compile(r"<tr>(.*?)</tr>", re.S)


def parse_year_page(page: str) -> List[Dict]:
    """Rows of a year stats table: player_id, player, maps, every numeric
    column by its class name (data-sort values), the rating and an
    attribute page's score."""
    start = page.find("<table class=\"stats-table")
    if start < 0:
        return []
    table = page[start:page.find("</table>", start)]
    out = []
    for row in _YEAR_ROW.finditer(table):
        r = row.group(1)
        p = re.search(r'href="/stats/players/(\d+)/[^"]*"[^>]*>([^<]+)</a>', r)
        if not p:
            continue
        d = {"player_id": int(p.group(1)), "player": htmllib.unescape(p.group(2)).strip()}
        maps = re.search(r'<td class="(?:statsDetail|mapsCol)[^"]*">(\d+)</td>', r)
        d["maps"] = int(maps.group(1)) if maps else 0
        for cls, val in re.findall(r'<td class="figureCol (\w+)Col[^"]*" data-sort="(-?[\d.]+)"', r):
            d[cls] = float(val)
        rating = re.search(r'<td class="ratingCol[^"]*">([\d.]+)</td>', r)
        if rating:
            d["rating"] = float(rating.group(1))
        score = re.search(r'attribute-score-col[^"]*" data-sort="(-?[\d.]+)"', r)
        if score:
            d["score"] = float(score.group(1))
        out.append(d)
    return out


def _read_year(year: int) -> Dict[str, List[Dict]]:
    """Every year page in one browser session, three at a time."""
    from backend.services.hltv_browser import run_hltv_browser_session
    urls = list(year_page_urls(year).items())

    def session(driver):
        driver.set_script_timeout(120)
        out = {}
        for i in range(0, len(urls), 3):
            chunk = urls[i:i + 3]
            backoff = 15.0
            for attempt in range(4):
                res = driver.execute_async_script(_FETCH_JS, [u for _, u in chunk]) or []
                codes = [int((r or {}).get("status") or 0) for r in res]
                if len(res) == len(chunk) and all(c == 200 for c in codes):
                    for (k, _), r in zip(chunk, res):
                        out[k] = parse_year_page(r["text"])
                    break
                if any(c == 429 for c in codes) and attempt < 3:
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                raise RuntimeError(f"year {year} pages HTTP {codes}")
            time.sleep(PAUSE)
        return out

    return run_hltv_browser_session("https://www.hltv.org/stats", session, timeout_ms=60000) or {}


def _read_year_pages(conn, current_year: int, refresh_current: bool) -> int:
    have = {r[0] for r in conn.execute("SELECT DISTINCT year FROM top20_year_pages")}
    n = 0
    for y in range(YEAR_FROM, current_year + 1):
        if y in have and not (refresh_current and y == current_year):
            continue
        _STATE.update(message=f"{y} year stats")
        pages = _read_year(y)
        if not pages.get("all"):
            raise RuntimeError(f"year {y} main table parsed no rows")
        with conn:
            conn.executemany("INSERT OR REPLACE INTO top20_year_pages VALUES (?,?,?,?)",
                             [(y, k, json.dumps(v), time.time()) for k, v in pages.items()])
        n += 1
    return n


# ---------------------------------------------------------------- EVP order
# HLTV's per-event "The EVPs of ..." articles give each EVP a section (a
# chart image, then a paragraph opening with the player), in award order:
# the first EVP is the MVP runner-up. The committee's first check between
# two close players is who ranked higher on the award lists of events both
# played, so the order below the MVP is read too. Found through HLTV's
# monthly news archive.
LADDER_FROM = 2023
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december")
_EVP_LINK = re.compile(r'href="(/news/\d+/the-evps[^"#?]*)"')


def parse_evp_article(page: str) -> List[int]:
    """Player ids in section order: the first player linked after each image."""
    start = page.find('class="newstext-con')
    end = page.find('class="article-info', start)
    body = page[start:end if end > 0 else len(page)]
    out: List[int] = []
    for seg in body.split('<div class="image-con">')[1:]:
        p = re.search(r'<p class="news-block">.*?href="/player/(\d+)/', seg, re.S)
        if p and int(p.group(1)) not in out:
            out.append(int(p.group(1)))
    return out


def stored_evp_orders(conn) -> List[Dict]:
    ensure_schema(conn)
    return [{"url": d["url"], "year": d["year"], "players": json.loads(d["sections_json"] or "[]")}
            for d in _rows(conn, "SELECT url, year, sections_json FROM top20_evp_articles")]


def _fetch_many(paths: List[str], chunk: int = 3) -> Dict[str, str]:
    """Same-origin fetches inside one HLTV page, a few at a time."""
    from backend.services.hltv_browser import run_hltv_browser_session

    def session(driver):
        driver.set_script_timeout(120)
        out = {}
        for i in range(0, len(paths), chunk):
            part = paths[i:i + chunk]
            backoff = 15.0
            for attempt in range(4):
                res = driver.execute_async_script(_FETCH_JS, part) or []
                codes = [int((r or {}).get("status") or 0) for r in res]
                if len(res) == len(part) and all(c == 200 for c in codes):
                    out.update({u: r["text"] for u, r in zip(part, res)})
                    break
                if any(c == 429 for c in codes) and attempt < 3:
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                raise RuntimeError(f"HTTP {codes}")
            time.sleep(PAUSE)
        return out

    return run_hltv_browser_session("https://www.hltv.org/news", session, timeout_ms=60000) or {}


def _read_evp_ladder(conn) -> int:
    """Archive months not read yet (the current and last month again), then
    every EVP article found there not read yet."""
    now = time.localtime()
    have = {(r[0], r[1]) for r in conn.execute("SELECT year, month FROM top20_news_months")}
    months = [(y, m) for y in range(LADDER_FROM, now.tm_year + 1) for m in range(1, 13)
              if (y, m) <= (now.tm_year, now.tm_mon)]
    recent = {(now.tm_year, now.tm_mon), (now.tm_year - (now.tm_mon == 1), (now.tm_mon - 2) % 12 + 1)}
    todo = [ym for ym in months if ym not in have or ym in recent]
    for i in range(0, len(todo), 6):
        part = todo[i:i + 6]
        _STATE.update(message=f"news archive {part[0][0]}-{part[0][1]:02d}")
        paths = {f"/news/archive/{y}/{_MONTHS[m - 1]}": (y, m) for y, m in part}
        pages = _fetch_many(list(paths))
        with conn:
            for path, (y, m) in paths.items():
                links = sorted(set(_EVP_LINK.findall(pages.get(path, ""))))
                conn.execute("INSERT OR REPLACE INTO top20_news_months VALUES (?,?,?,?)",
                             (y, m, json.dumps(links), time.time()))
    read = {r[0] for r in conn.execute("SELECT url FROM top20_evp_articles")}
    links = []
    for y, js in conn.execute("SELECT year, links_json FROM top20_news_months"):
        links += [(u, y) for u in json.loads(js or "[]") if u not in read]
    n = 0
    for i in range(0, len(links), 9):
        part = links[i:i + 9]
        _STATE.update(message=f"EVP articles {i + 1}-{i + len(part)} of {len(links)}")
        pages = _fetch_many([u for u, _ in part])
        with conn:
            for u, y in part:
                if u in pages:
                    conn.execute("INSERT OR REPLACE INTO top20_evp_articles VALUES (?,?,?,?)",
                                 (u, y, json.dumps(parse_evp_article(pages[u])), time.time()))
                    n += 1
    return n


# ---------------------------------------------------------------- the read
_STATE = {"running": False, "done": 0, "total": 0, "message": "", "started_at": None}
_LOCK = threading.Lock()


def status() -> Dict:
    return dict(_STATE)


def _fetch(url: str) -> str:
    """One page; a personal read waiting for the browser goes first and this
    read waits its turn (up to ~15 min) instead of failing the whole run."""
    from backend.services.hltv_browser import HLTVBrowserBusy, fetch_hltv_html
    for _ in range(30):
        try:
            return fetch_hltv_html(url, yield_to_priority=True)
        except HLTVBrowserBusy:
            time.sleep(30)
    return fetch_hltv_html(url)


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
REREAD_DAYS = 7     # an event read this recently is read again with the award lists
                    # (its MVP can appear before its stats, placements and EVPs settle)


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
        fresh = time.time() - REREAD_DAYS * 86400 if refresh_awards else 0
        done = {r[0] for r in conn.execute(
            "SELECT event_id FROM top20_events WHERE error IS NULL AND read_at IS NOT NULL AND read_at < ?", (fresh or 9e18,))}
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
        years = 0
        try:
            cur = max([a["year"] for a in events.values()] or [time.localtime().tm_year])
            years = _read_year_pages(conn, cur, refresh_awards)
        except Exception as exc:  # noqa: BLE001 — the next run reads them again
            log.warning("Top 20 year stats failed: %s", exc)
        articles = 0
        try:
            articles = _read_evp_ladder(conn)
        except Exception as exc:  # noqa: BLE001 — the next run reads them again
            log.warning("Top 20 EVP articles failed: %s", exc)
        conn.close()
        note = (f"{len(events)} award events, {read_n - failed} read" + (f", {failed} failed" if failed else "")
                + (f", {years} years of stats" if years else "")
                + (f", {articles} EVP articles" if articles else ""))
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
        years = conn.execute("SELECT count(DISTINCT year) FROM top20_year_pages WHERE year>=?",
                             (YEAR_FROM,)).fetchone()[0]
        missing += years < time.localtime().tm_year - YEAR_FROM + 1
        missing += conn.execute("SELECT count(*) FROM top20_evp_articles").fetchone()[0] == 0
    finally:
        conn.close()
    if n_awards == 0 or missing:
        log.info("Top 20 history: %s awards stored, %s events to read; starting", n_awards, missing)
        start(refresh_awards=n_awards == 0)
