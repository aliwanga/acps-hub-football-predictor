"""Kenyan and other African leagues, from TheSportsDB (https://www.thesportsdb.com).

football-data.co.uk has no African leagues, so this script downloads them separately.
The leagues are listed in africa_leagues.csv (code, TheSportsDB league id, country,
league name, enabled yes/no). To add a league, add a row, give it a short new code
and add a line for it to LEAGUE_NAMES in predictor/fixtures.py.

Writes
    data/africa_matches.csv    finished matches (merged into the history by fetch_data.py)
    data/africa_fixtures.csv   upcoming matches (merged by fetch_fixtures.py)

The free key "123" works for testing. TheSportsDB asks heavier users to support it:
put your own key in a GitHub secret called SPORTSDB_KEY and the workflow will use it.
Please credit TheSportsDB and check its terms. This script NEVER blocks a deployment:
anything that fails is skipped with a warning.
"""
from __future__ import annotations

import csv
import json
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone

import pandas as pd

from predictor.data import COLUMNS, DATA_DIR, ROOT
from predictor.fixtures import FIXTURE_COLUMNS

LEAGUES_CSV = ROOT / "africa_leagues.csv"
MATCHES_OUT = DATA_DIR / "africa_matches.csv"
FIXTURES_OUT = DATA_DIR / "africa_fixtures.csv"
BASE = "https://www.thesportsdb.com/api/v1/json/{key}/{call}"
PAUSE = 2.5            # seconds between requests: the free plan allows 30 a minute
SEASONS_BACK = 2       # current season plus this many earlier ones


def api(call: str, key: str, fetch=None) -> dict | None:
    url = BASE.format(key=key, call=call)
    try:
        if fetch:
            return fetch(url)
        req = urllib.request.Request(url, headers={"User-Agent": "acps-hub-football-predictor"})
        return json.loads(urllib.request.urlopen(req, timeout=40).read().decode("utf-8"))
    except Exception as exc:
        print(f"  skipped {call} ({exc.__class__.__name__}: {exc})")
        return None


def previous_seasons(current: str, n: int) -> list[str]:
    """'2026-2027' -> ['2026-2027', '2025-2026', ...]; '2026' -> ['2026', '2025', ...]."""
    current = (current or "").strip()
    m = re.fullmatch(r"(\d{4})-(\d{4})", current)
    if m:
        a, b = int(m[1]), int(m[2])
        return [f"{a - i}-{b - i}" for i in range(n + 1)]
    if re.fullmatch(r"\d{4}", current):
        return [str(int(current) - i) for i in range(n + 1)]
    return [current] if current else []


def _score(v):
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def parse_events(events, tournament: str, today: date) -> tuple[list[dict], list[dict]]:
    """TheSportsDB events -> (finished matches, upcoming fixtures). Field problems skip the event."""
    done, coming = [], []
    for e in events or []:
        try:
            home, away = (e.get("strHomeTeam") or "").strip(), (e.get("strAwayTeam") or "").strip()
            day = pd.to_datetime(e.get("dateEvent"), errors="coerce")
            if not home or not away or home == away or pd.isna(day):
                continue
            hs, as_ = _score(e.get("intHomeScore")), _score(e.get("intAwayScore"))
            status = str(e.get("strStatus") or "").lower()
            if any(w in status for w in ("postponed", "cancelled", "canceled", "abandoned")):
                continue
            if hs is not None and as_ is not None and day.date() <= today:
                done.append({"date": str(day.date()), "home_team": home, "away_team": away,
                             "home_score": hs, "away_score": as_, "tournament": tournament,
                             "neutral": False})
            elif hs is None and as_ is None and day.date() >= today:
                t = str(e.get("strTime") or "").strip()[:5]            # TheSportsDB times are UTC
                kick = f"{day.date()}T{t}Z" if re.fullmatch(r"\d{2}:\d{2}", t) and t != "00:00" else ""
                coming.append({"date": str(day.date()), "kickoff_utc": kick, "home_team": home,
                               "away_team": away, "tournament": tournament, "neutral": False})
        except Exception as exc:        # one odd record must not spoil the rest
            print(f"  odd event skipped ({exc})")
    return done, coming


def read_leagues(path=None) -> list[dict]:
    path = path or LEAGUES_CSV
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if str(r.get("enabled", "")).strip().lower() in ("yes", "true", "1")]


def run(key: str = "123", fetch=None, pause: float = PAUSE, today: date | None = None) -> dict:
    today = today or datetime.now(timezone.utc).date()
    all_done, all_coming, report = [], [], {}
    for lg in read_leagues():
        code, lid = lg["code"].strip(), lg["sportsdb_id"].strip()
        tour = f"League {code}"
        n_done = n_coming = 0
        info = api(f"lookupleague.php?id={lid}", key, fetch)
        time.sleep(pause)
        rows = (info or {}).get("leagues") or []
        current = (rows[0].get("strCurrentSeason") if rows else "") or ""
        calls = [f"eventsseason.php?id={lid}&s={urllib.parse.quote(s)}" for s in previous_seasons(current, SEASONS_BACK)]
        calls += [f"eventspastleague.php?id={lid}", f"eventsnextleague.php?id={lid}"]
        for call in calls:
            data = api(call, key, fetch)
            time.sleep(pause)
            events = (data or {}).get("events") or []
            d, c = parse_events(events, tour, today)
            all_done += d; all_coming += c
        report[code] = {"season": current or "unknown"}
        print(f"  {lg.get('country')} {lg.get('league')} ({code}, id {lid}): season {current or '?'}")
    done = pd.DataFrame(all_done, columns=COLUMNS).drop_duplicates(["date", "home_team", "away_team"])
    coming = pd.DataFrame(all_coming, columns=FIXTURE_COLUMNS).drop_duplicates(["date", "home_team", "away_team"])
    for code in report:
        report[code]["matches"] = int((done.tournament == f"League {code}").sum())
        report[code]["fixtures"] = int((coming.tournament == f"League {code}").sum())
        print(f"    {code}: {report[code]['matches']} finished matches, {report[code]['fixtures']} upcoming")
    DATA_DIR.mkdir(exist_ok=True)
    # keep the old files when nothing came back, so a TheSportsDB outage cannot erase the history
    if len(done):
        done.to_csv(MATCHES_OUT, index=False)
    if len(coming) or len(done):
        coming.to_csv(FIXTURES_OUT, index=False)
    return report


def main() -> None:
    key = os.environ.get("SPORTSDB_KEY") or "123"
    print("African leagues (TheSportsDB)...")
    try:
        report = run(key)
        if not any(r["matches"] for r in report.values()):
            print("WARNING: no African matches were downloaded. Kept any earlier files.")
    except Exception as exc:
        print(f"WARNING: African leagues skipped: {exc}")


if __name__ == "__main__":
    main()
