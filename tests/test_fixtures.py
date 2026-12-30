"""Fixture parsing and daily predictions (no network or trained model needed)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from predictor import fixtures as fx
from predictor.data import COLUMNS, normalise
from predictor.features import build_table


class StubPredictor:
    def __init__(self, engine):
        self.engine = engine

    def predict(self, *args, **kwargs):
        return {"probabilities": {"home_win": 50, "draw": 30, "away_win": 20}, "pick": "home_win",
                "expected_goals": {"home": 1.5, "away": 1.0},
                "likely_scores": [{"score": "1-0", "probability": 12}]}


MATCHES = normalise(pd.DataFrame(
    [(f"2026-10-{d:02d}", "A", "B", 2, 0, "League E0", False) for d in range(1, 7)]
    + [("2026-10-09", "B", "A", 1, 1, "League E0", False)], columns=COLUMNS))


class TestFixtures(unittest.TestCase):
    def test_club_feed_converts_uk_time_to_utc(self):
        raw = pd.DataFrame({"﻿Div": ["E0", "E0", None], "Date": ["30/11/2026", "01/08/2026", None],
                            "Time": ["20:00", "20:00", None], "HomeTeam": ["A", "A", None],
                            "AwayTeam": ["B", "B", None]})
        out = fx.parse_club_feed(raw)
        self.assertEqual(list(out.kickoff_utc), ["2026-11-30T20:00Z", "2026-08-01T19:00Z"])
        self.assertEqual(list(out.date), ["2026-11-30", "2026-08-01"])

    def test_club_feed_rejects_wrong_format(self):
        with self.assertRaises(ValueError):
            fx.parse_club_feed(pd.DataFrame({"<html>": []}))

    def test_international_takes_only_unplayed(self):
        raw = pd.DataFrame({"date": ["2026-11-30", "2026-11-29"], "home_team": ["A", "C"],
                            "away_team": ["B", "D"], "home_score": [None, 1.0],
                            "away_score": [None, 0.0], "tournament": ["Friendly"] * 2,
                            "neutral": ["FALSE", "TRUE"]})
        self.assertEqual(list(fx.parse_international(raw).home_team), ["A"])

    def test_recent_results_newest_first_from_team_side(self):
        rows = fx.recent_results(MATCHES, "B", "2026-11-30")
        self.assertEqual(len(rows), 5)
        self.assertEqual((rows[0]["result"], rows[0]["venue"], rows[1]["score"]), ("D", "H", "0-2"))

    def test_grouping_by_country_and_league(self):
        self.assertEqual(fx.competition_parts("League E0")[:2], ("England", "Premier League"))
        self.assertEqual(fx.competition_parts("League SC3")[:2], ("Scotland", "League Two"))
        self.assertEqual(fx.competition_parts("League ARG")[:2], ("Argentina", "League"))
        self.assertEqual(fx.competition_parts("League ZZ9")[0], "Other leagues")
        self.assertEqual(fx.competition_parts("Friendly")[:2], ("International", "Friendly"))
        self.assertLess(fx.competition_parts("League E0")[2], fx.competition_parts("League E1")[2])

    def test_predictions_window_and_unknown_teams(self):
        _, engine = build_table(MATCHES)
        listed = fx.parse_manual(pd.DataFrame({
            "date": ["2026-11-30", "2026-11-30", "2026-12-20", "2026-10-09"],
            "home_team": ["A", "A", "A", "B"], "away_team": ["B", "Nobody", "B", "A"]}))
        out = fx.predict_fixtures(StubPredictor(engine), MATCHES, listed, today="2026-11-30")
        self.assertEqual([x["away"] for x in out], ["B", "Nobody"])   # no far-off or old matches
        by_away = {x["away"]: x for x in out}
        self.assertEqual(by_away["B"]["prediction"]["pick"], "home_win")
        self.assertIsNone(by_away["Nobody"]["prediction"])
        self.assertIn("Nobody", by_away["Nobody"]["reason"])


if __name__ == "__main__":
    unittest.main()
