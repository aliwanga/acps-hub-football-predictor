"""A public record of the site's own forecasts.

Each forecast is saved to history/forecasts.csv BEFORE its match is played and is
never changed afterwards. When the result appears in the results data, the forecast
is scored. Matches whose kick-off had already passed when we first saw them are not
logged, so the record cannot be flattered by late predictions.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import pandas as pd

from .data import ROOT

LOG_PATH = ROOT / "history" / "forecasts.csv"
COLUMNS = ["date", "home", "away", "competition", "p_home", "p_draw", "p_away", "logged_at"]
RECENT = 15
MIN_FOR_STATS = 10


def load_log(path=LOG_PATH) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, dtype={"date": str}, keep_default_na=False)
    return pd.DataFrame(columns=COLUMNS)


def add_forecasts(fixtures: list[dict], now: datetime | None = None, path=LOG_PATH) -> int:
    """Append forecasts for matches not yet in the log. Returns how many were added."""
    now = now or datetime.now(timezone.utc)
    log = load_log(path)
    seen = set(zip(log["date"], log["home"], log["away"]))
    stamp = now.strftime("%Y-%m-%dT%H:%MZ")
    rows = []
    for f in fixtures:
        q = f.get("prediction")
        key = (f["date"], f["home"], f["away"])
        if not q or key in seen:
            continue
        if f.get("kickoff_utc") and f["kickoff_utc"] <= stamp:
            continue          # already started: would not be a genuine forecast
        if f["date"] < now.strftime("%Y-%m-%d"):
            continue
        p = q["probabilities"]
        rows.append({"date": f["date"], "home": f["home"], "away": f["away"],
                     "competition": f["competition"], "p_home": p["home_win"],
                     "p_draw": p["draw"], "p_away": p["away_win"], "logged_at": stamp})
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([log, pd.DataFrame(rows)], ignore_index=True)[COLUMNS].to_csv(path, index=False)
    return len(rows)


def settle(log: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Attach final scores and outcomes to forecasts whose match has been played."""
    if log.empty:
        return log.assign(score="", outcome="")
    played = matches.assign(date=matches["date"].dt.strftime("%Y-%m-%d"))
    played = played.drop_duplicates(["date", "home_team", "away_team"])
    m = log.merge(played[["date", "home_team", "away_team", "home_score", "away_score"]],
                  left_on=["date", "home", "away"], right_on=["date", "home_team", "away_team"],
                  how="inner")
    m["score"] = m["home_score"].astype(int).astype(str) + "-" + m["away_score"].astype(int).astype(str)
    m["outcome"] = ["home_win" if h > a else "draw" if h == a else "away_win"
                    for h, a in zip(m["home_score"], m["away_score"])]
    return m


def summary(log: pd.DataFrame, matches: pd.DataFrame) -> dict:
    done = settle(log, matches)
    out = {"logged": int(len(log)), "settled": int(len(done)), "since": None if log.empty else log["date"].min(),
           "accuracy": None, "log_loss": None, "recent": [], "calibration": []}
    if done.empty:
        return out
    cols = {"home_win": "p_home", "draw": "p_draw", "away_win": "p_away"}
    probs = done[["p_home", "p_draw", "p_away"]].to_numpy(float) / 100
    names = list(cols)
    hit = [names[i] == o for i, o in zip(probs.argmax(axis=1), done["outcome"])]
    chance = [max(p[names.index(o)] / 100, 1e-4) for p, o in zip(done[list(cols.values())].to_numpy(float), done["outcome"])]
    if len(done) >= MIN_FOR_STATS:
        out["accuracy"] = round(100 * sum(hit) / len(done), 1)
        out["log_loss"] = round(-sum(math.log(c) for c in chance) / len(done), 3)
        # how often each stated chance bracket really happened
        flat = [(p, o == n) for row, o in zip(probs, done["outcome"]) for p, n in zip(row, names)]
        for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
            sel = [h for p, h in flat if lo <= p < hi]
            if len(sel) >= 5:
                out["calibration"].append({"low": round(lo * 100), "high": min(round(hi * 100), 100), "n": len(sel),
                                           "observed": round(100 * sum(sel) / len(sel))})
    recent = done.sort_values(["date", "home"], ascending=False).head(RECENT)
    for r, h in zip(recent.itertuples(index=False), [hit[i] for i in recent.index]):
        pick = max(zip((r.p_home, r.p_draw, r.p_away), names))[1]
        out["recent"].append({"date": r.date, "home": r.home, "away": r.away, "score": r.score,
                              "pick": pick, "outcome": r.outcome, "right": bool(h),
                              "probabilities": {"home_win": r.p_home, "draw": r.p_draw, "away_win": r.p_away}})
    return out
