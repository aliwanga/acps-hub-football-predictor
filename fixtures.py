"""Upcoming fixtures: parse the feeds, then predict each match and attach the
recent results of both teams.

Canonical fixture columns:
    date, kickoff_utc, home_team, away_team, tournament, neutral
`date` is the match day at the source (UK date for club feeds). `kickoff_utc`
is empty when the kick-off time is unknown.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from .data import DATA_DIR, ROOT

FIXTURES_CSV = DATA_DIR / "fixtures.csv"
STATUS_JSON = DATA_DIR / "fixtures_status.json"
MANUAL_CSV = ROOT / "fixtures_manual.csv"     # matches you add yourself
FIXTURE_COLUMNS = ["date", "kickoff_utc", "home_team", "away_team", "tournament", "neutral"]
DAYS_AHEAD = 7
RECENT_GAMES = 5

LEAGUE_NAMES = {
    "E0": "England: Premier League", "E1": "England: Championship", "E2": "England: League One",
    "E3": "England: League Two", "EC": "England: National League", "SC0": "Scotland: Premiership",
    "SC1": "Scotland: Championship", "SC2": "Scotland: League One",
    "SC3": "Scotland: League Two", "D1": "Germany: Bundesliga", "D2": "Germany: 2. Bundesliga",
    "I1": "Italy: Serie A", "I2": "Italy: Serie B", "SP1": "Spain: La Liga",
    "SP2": "Spain: Segunda División", "F1": "France: Ligue 1", "F2": "France: Ligue 2",
    "N1": "Netherlands: Eredivisie", "B1": "Belgium: Pro League", "P1": "Portugal: Primeira Liga",
    "T1": "Turkey: Süper Lig", "G1": "Greece: Super League", "ARG": "Argentina", "AUT": "Austria",
    "BRA": "Brazil", "CHN": "China", "DNK": "Denmark", "FIN": "Finland", "IRL": "Ireland",
    "JPN": "Japan", "MEX": "Mexico", "NOR": "Norway", "POL": "Poland", "ROU": "Romania",
    "RUS": "Russia", "SWE": "Sweden", "SWZ": "Switzerland", "USA": "USA",
    "KEN1": "Kenya: Premier League", "UGA1": "Uganda: Premier League",
    "ZAF1": "South Africa: Premier Soccer League", "EGY1": "Egypt: Premier League",
    "NGA1": "Nigeria: NPFL", "GHA1": "Ghana: Premier League",
}


LEAGUE_ORDER = {code: i for i, code in enumerate(LEAGUE_NAMES)}   # top divisions first


def competition_parts(tournament: str) -> tuple[str, str, int]:
    """(country, league, sort rank) used to group the daily list by country, then league."""
    if tournament.startswith("League "):
        code = tournament.removeprefix("League ")
        name = LEAGUE_NAMES.get(code)
        rank = LEAGUE_ORDER.get(code, 900)
        if name and ": " in name:
            country, league = name.split(": ", 1)
        elif name:
            country, league = name, "League"
        else:
            country, league = "Other leagues", tournament
        return country, league, rank
    return "International", tournament or "Other matches", 1000


def competition_name(tournament: str) -> str:
    code = tournament.removeprefix("League ")
    return LEAGUE_NAMES.get(code, tournament) if tournament.startswith("League ") else tournament


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=FIXTURE_COLUMNS)


def _text(value) -> str:
    return "" if pd.isna(value) else str(value).strip()


def _kickoff(day: pd.Timestamp, time_text: str, zone: str) -> str:
    try:
        t = datetime.strptime(time_text, "%H:%M")
    except ValueError:
        return ""
    local = datetime(day.year, day.month, day.day, t.hour, t.minute, tzinfo=ZoneInfo(zone))
    return local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def parse_club_feed(df: pd.DataFrame) -> pd.DataFrame:
    """football-data.co.uk fixtures.csv (dd/mm/yyyy, UK kick-off times)."""
    df = df.rename(columns=lambda c: str(c).replace("ï»¿", "").lstrip("﻿").strip())
    missing = {"Div", "Date", "HomeTeam", "AwayTeam"} - set(df.columns)
    if missing:
        raise ValueError(f"fixtures feed is missing columns: {', '.join(sorted(missing))}")
    rows = []
    for r in df.to_dict("records"):
        day = pd.to_datetime(r["Date"], dayfirst=True, errors="coerce")
        div, home, away = _text(r["Div"]), _text(r["HomeTeam"]), _text(r["AwayTeam"])
        if pd.isna(day) or not (div and home and away):
            continue
        rows.append({"date": str(day.date()),
                     "kickoff_utc": _kickoff(day, _text(r.get("Time", "")), "Europe/London"),
                     "home_team": home, "away_team": away,
                     "tournament": f"League {div}", "neutral": False})
    return _frame(rows)


def parse_international(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of the international results file that have a date but no score yet."""
    pending = df[df["home_score"].isna() & df["away_score"].isna()]
    rows = [{"date": str(r["date"])[:10], "kickoff_utc": "", "home_team": r["home_team"],
             "away_team": r["away_team"], "tournament": r["tournament"],
             "neutral": str(r["neutral"]).upper() == "TRUE"}
            for r in pending.to_dict("records")]
    return _frame(rows)


def parse_manual(df: pd.DataFrame) -> pd.DataFrame:
    """fixtures_manual.csv: date (YYYY-MM-DD), kickoff_utc (HH:MM, optional),
    home_team, away_team, tournament, neutral."""
    rows = []
    for r in df.to_dict("records"):
        day = pd.to_datetime(_text(r.get("date")), format="%Y-%m-%d", errors="coerce")
        home, away = _text(r.get("home_team")), _text(r.get("away_team"))
        if pd.isna(day) or not (home and away):
            continue
        rows.append({"date": str(day.date()),
                     "kickoff_utc": _kickoff(day, _text(r.get("kickoff_utc")), "UTC"),
                     "home_team": home, "away_team": away,
                     "tournament": _text(r.get("tournament")),
                     "neutral": _text(r.get("neutral")).upper() in ("TRUE", "1", "YES")})
    return _frame(rows)


def load_fixtures() -> pd.DataFrame:
    """Downloaded fixtures plus any added by hand (hand-added ones win)."""
    frames = []
    if FIXTURES_CSV.exists():
        frames.append(pd.read_csv(FIXTURES_CSV, keep_default_na=False))
    if MANUAL_CSV.exists():
        frames.append(parse_manual(pd.read_csv(MANUAL_CSV)))
    frames = [f for f in frames if len(f)]
    if not frames:
        return _frame([])
    df = pd.concat(frames, ignore_index=True)[FIXTURE_COLUMNS]
    df["neutral"] = df["neutral"].astype(str).str.upper() == "TRUE"
    return df.drop_duplicates(["date", "home_team", "away_team"], keep="last")


def load_status() -> dict:
    try:
        return json.loads(STATUS_JSON.read_text())
    except (OSError, json.JSONDecodeError):
        return {"fetched_at": None, "sources": {}}


def _result_row(m, team: str) -> dict:
    at_home = m.home_team == team
    gf, ga = (m.home_score, m.away_score) if at_home else (m.away_score, m.home_score)
    return {"date": str(m.date.date()), "opponent": m.away_team if at_home else m.home_team,
            "venue": "N" if m.neutral else "H" if at_home else "A",
            "score": f"{int(gf)}-{int(ga)}", "result": "W" if gf > ga else "D" if gf == ga else "L",
            "competition": competition_name(m.tournament)}


def recent_results(matches: pd.DataFrame, team: str, before, n: int = RECENT_GAMES) -> list[dict]:
    """The team's last `n` results before `before`, newest first."""
    played = matches[((matches.home_team == team) | (matches.away_team == team))
                     & (matches.date < pd.Timestamp(before))].tail(n)
    return [_result_row(m, team) for m in played.itertuples(index=False)][::-1]


def last_meetings(matches: pd.DataFrame, home: str, away: str, before, n: int = RECENT_GAMES) -> list[dict]:
    """Recent meetings, scored from the current home team's side."""
    pair = [home, away]
    met = matches[matches.home_team.isin(pair) & matches.away_team.isin(pair)
                  & (matches.date < pd.Timestamp(before))].tail(n)
    return [_result_row(m, home) for m in met.itertuples(index=False)][::-1]


def predict_fixtures(predictor, matches: pd.DataFrame, fixtures: pd.DataFrame, today=None,
                     days: int = DAYS_AHEAD, use_stored_injuries: bool = True) -> list[dict]:
    """Fixtures from yesterday (for viewers west of UTC) to `days` ahead, with predictions."""
    from .service import MIN_GAMES

    today = pd.Timestamp(today or datetime.now(timezone.utc).date())
    first, last = today - timedelta(days=1), today + timedelta(days=days)
    done = set(zip(matches.date, matches.home_team, matches.away_team))
    out = []
    for f in fixtures.sort_values(["date", "kickoff_utc", "tournament", "home_team"]).itertuples(index=False):
        day = pd.Timestamp(f.date)
        home, away = f.home_team, f.away_team
        if not first <= day <= last or (day, home, away) in done or home == away:
            continue
        item = {"date": str(day.date()), "kickoff_utc": f.kickoff_utc or None, "home": home,
                "away": away, "neutral": bool(f.neutral),
                "competition": competition_name(f.tournament) or "Other",
                "country": competition_parts(f.tournament)[0], "league": competition_parts(f.tournament)[1],
                "rank": competition_parts(f.tournament)[2], "prediction": None,
                "recent": {"home": recent_results(matches, home, day),
                           "away": recent_results(matches, away, day)},
                "meetings": last_meetings(matches, home, away, day)}
        # exact names only: guessing a "close" name could predict the wrong club
        short = [t for t in (home, away)
                 if not predictor.engine.known(t) or predictor.engine.teams[t].n < MIN_GAMES]
        if short:
            item["reason"] = "Not enough past results for " + " and ".join(short) + "."
        else:
            extra = {} if use_stored_injuries else {"home_injuries": [], "away_injuries": []}
            p = predictor.predict(home, away, bool(f.neutral), f.tournament, str(day.date()), **extra)
            item["prediction"] = {k: p[k] for k in ("probabilities", "pick", "expected_goals")}
            item["prediction"]["likely_score"] = p["likely_scores"][0]
        out.append(item)
    return out


FINISHED_DAYS = 2          # how many days back to show final scores


def _outcome(h: float, a: float) -> str:
    return "home_win" if h > a else "draw" if h == a else "away_win"


def finished_fixtures(matches: pd.DataFrame, log: pd.DataFrame, today=None,
                      days: int = FINISHED_DAYS) -> list[dict]:
    """Matches played in the last `days` days, with the forecast we SAVED before kick-off
    (from history/forecasts.csv). Matches we never forecast are shown with the score only,
    so a late prediction can never be passed off as a real one."""
    today = pd.Timestamp(today or datetime.now(timezone.utc).date())
    window = matches[(matches.date >= today - timedelta(days=days)) & (matches.date <= today)]
    saved = {}
    if log is not None and not log.empty:
        for r in log.itertuples(index=False):
            saved[(str(r.date), r.home, r.away)] = r
    out = []
    for m in window.sort_values(["date", "tournament", "home_team"]).itertuples(index=False):
        if m.home_team == m.away_team or pd.isna(m.home_score) or pd.isna(m.away_score):
            continue
        day = m.date
        comp = competition_parts(m.tournament)
        outcome = _outcome(m.home_score, m.away_score)
        item = {"date": str(day.date()), "kickoff_utc": None, "home": m.home_team, "away": m.away_team,
                "neutral": bool(m.neutral), "competition": competition_name(m.tournament) or "Other",
                "country": comp[0], "league": comp[1], "rank": comp[2], "prediction": None,
                "recent": {"home": [], "away": []}, "meetings": [],
                "final": {"score": f"{int(m.home_score)}-{int(m.away_score)}", "outcome": outcome, "right": None}}
        r = saved.get((item["date"], m.home_team, m.away_team))
        if r is None:
            item["reason"] = "We did not save a forecast for this match before kick-off."
        else:
            probs = {"home_win": float(r.p_home), "draw": float(r.p_draw), "away_win": float(r.p_away)}
            pick = max(probs, key=probs.get)
            item["prediction"] = {"probabilities": probs, "pick": pick}
            item["final"]["right"] = pick == outcome
            item["recent"] = {"home": recent_results(matches, m.home_team, day),
                              "away": recent_results(matches, m.away_team, day)}
            item["meetings"] = last_meetings(matches, m.home_team, m.away_team, day)
        out.append(item)
    return out


def daily_payload(predictor, matches: pd.DataFrame, use_stored_injuries: bool = True) -> dict:
    from . import trackrecord
    status = load_status()
    upcoming = predict_fixtures(predictor, matches, load_fixtures(),
                                use_stored_injuries=use_stored_injuries)
    return {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
            "fetched_at": status["fetched_at"], "sources": status["sources"],
            "data_through": predictor.report["data_through"],
            "data_is_demo": predictor.report["is_demo"],
            "fixtures": upcoming + finished_fixtures(matches, trackrecord.load_log())}
