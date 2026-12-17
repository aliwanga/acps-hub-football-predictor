"""Download upcoming fixtures into data/fixtures.csv.

Sources:
  * Club leagues   - https://www.football-data.co.uk/fixtures.csv
                     (main European leagues; the site updates it Fridays and Tuesdays)
  * Internationals - matches listed without a score in martj42/international_results
                     (only when that file contains them)

Add any other match to fixtures_manual.csv. A source that fails keeps its
previously downloaded fixtures, and this script never blocks a deployment.
"""
import json
from datetime import datetime, timezone

import pandas as pd

from fetch_data import INTL_URL, get
from predictor.data import DATA_DIR
from predictor.fixtures import (FIXTURE_COLUMNS, FIXTURES_CSV, STATUS_JSON, parse_club_feed,
                                parse_international)

CLUB_URL = "https://www.football-data.co.uk/fixtures.csv"
SOURCES = {"clubs": (CLUB_URL, parse_club_feed), "international": (INTL_URL, parse_international)}


def main() -> None:
    old = (pd.read_csv(FIXTURES_CSV, keep_default_na=False) if FIXTURES_CSV.exists()
           else pd.DataFrame(columns=FIXTURE_COLUMNS))
    frames, status = [], {}
    for name, (url, parse) in SOURCES.items():
        raw = get(url)
        try:
            if raw is None:
                raise ValueError("download failed")
            found = parse(raw)
            status[name] = {"ok": True, "count": len(found)}
        except (ValueError, KeyError) as exc:
            print(f"WARNING: {name} fixtures unavailable: {exc}")
            is_club = old["tournament"].astype(str).str.startswith("League ")
            found = old[is_club if name == "clubs" else ~is_club]
            status[name] = {"ok": False, "count": len(found)}
        print(f"{name}: {len(found)} fixtures")
        frames.append(found)

    africa = DATA_DIR / "africa_fixtures.csv"           # written by fetch_africa.py
    if africa.exists():
        try:
            found = pd.read_csv(africa, keep_default_na=False)[FIXTURE_COLUMNS]
            status["africa"] = {"ok": True, "count": len(found)}
            print(f"africa: {len(found)} fixtures")
            frames.append(found)
        except Exception as exc:
            print(f"WARNING: could not read {africa}: {exc}")
    DATA_DIR.mkdir(exist_ok=True)
    filled = [f for f in frames if len(f)]
    df = pd.concat(filled, ignore_index=True) if filled else pd.DataFrame(columns=FIXTURE_COLUMNS)
    df = df.drop_duplicates(["date", "home_team", "away_team"], keep="last")
    tmp = FIXTURES_CSV.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(FIXTURES_CSV)
    STATUS_JSON.write_text(json.dumps(
        {"fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "sources": status}))


if __name__ == "__main__":
    main()
