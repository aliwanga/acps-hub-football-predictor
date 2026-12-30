"""League tables and team pages, worked out from the match results we already download.

A season is found without a calendar: it starts after the last gap of more than GAP_DAYS
with no matches in that league (summer break in Europe, winter break in Kenya or Brazil).
Leagues with no match for more than STALE_DAYS are left out. These tables are computed
from the results we hold, so a league with missing matches shows a lower total than the
official table.
"""
from __future__ import annotations

import pandas as pd

from .fixtures import competition_parts

GAP_DAYS = 60
STALE_DAYS = 150
LAST_N = 10


def _season(df: pd.DataFrame) -> pd.DataFrame:
    days = sorted(df["date"].unique())
    start = days[0]
    for a, b in zip(days[::-1][1:], days[::-1]):       # walk back from the newest day
        if (b - a) / pd.Timedelta(days=1) > GAP_DAYS:
            start = b
            break
    else:
        start = max(days[0], days[-1] - pd.Timedelta(days=400))
    return df[df["date"] >= start]


def _blank():
    return [0, 0, 0, 0, 0]          # W D L GF GA


def build_tables(matches: pd.DataFrame, today=None) -> dict:
    today = pd.Timestamp(today or pd.Timestamp.utcnow().tz_localize(None).normalize())
    clubs = matches[matches["tournament"].str.startswith("League ")]
    tables, teams = [], {}
    for tour, df in clubs.groupby("tournament"):
        df = df.sort_values("date", kind="stable")
        if (today - df["date"].max()).days > STALE_DAYS:
            continue
        season = _season(df)
        code = tour.removeprefix("League ")
        country, league, rank = competition_parts(tour)
        st, hr, ar, res = {}, {}, {}, {}
        for m in season.itertuples(index=False):
            for team, opp, gf, ga, home in ((m.home_team, m.away_team, m.home_score, m.away_score, True),
                                            (m.away_team, m.home_team, m.away_score, m.home_score, False)):
                r = "W" if gf > ga else "D" if gf == ga else "L"
                s = st.setdefault(team, {"P": 0, "W": 0, "D": 0, "L": 0, "GF": 0, "GA": 0})
                s["P"] += 1; s[r] += 1; s["GF"] += gf; s["GA"] += ga
                rec = (hr if home else ar).setdefault(team, _blank())
                rec["WDL".index(r)] += 1; rec[3] += gf; rec[4] += ga
                res.setdefault(team, []).append([str(m.date.date()), opp, "H" if home else "A", int(gf), int(ga)])
        rows = []
        for t, s in st.items():
            pts = 3 * s["W"] + s["D"]
            form = "".join("W" if g[3] > g[4] else "D" if g[3] == g[4] else "L" for g in res[t][-5:])
            rows.append([t, s["P"], s["W"], s["D"], s["L"], int(s["GF"]), int(s["GA"]), pts, form])
        rows.sort(key=lambda r: (-r[7], -(r[5] - r[6]), -r[5], r[0]))
        tables.append({"code": code, "country": country, "league": league, "rank": rank,
                       "from": str(season["date"].min().date()), "to": str(season["date"].max().date()),
                       "rows": rows})
        for pos, r in enumerate(rows, 1):
            t = r[0]
            teams[t] = {"code": code, "pos": pos, "of": len(rows), "pts": r[7],
                        "last": res[t][-LAST_N:][::-1], "home": hr.get(t, _blank()), "away": ar.get(t, _blank())}
    tables.sort(key=lambda t: (t["rank"], t["league"]))
    return {"tables": tables, "teams": teams}
