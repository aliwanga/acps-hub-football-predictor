"""Final scores next to saved forecasts, and the African league downloader (no network)."""
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

import fetch_africa as fa
from predictor import fixtures as fx
from predictor.data import COLUMNS, normalise

MATCHES = normalise(pd.DataFrame(
    [("2026-10-01", "A", "B", 2, 0, "League E0", False),
     ("2026-12-16", "A", "B", 2, 1, "League E0", False),     # forecast saved -> right
     ("2026-12-16", "C", "D", 0, 1, "League KEN1", False),   # forecast saved -> wrong
     ("2026-12-17", "E", "F", 1, 1, "League E0", False),     # no forecast saved
     ("2026-11-01", "G", "H", 3, 0, "League E0", False)],    # too old
    columns=COLUMNS))
LOG = pd.DataFrame([
    {"date": "2026-12-16", "home": "A", "away": "B", "competition": "x", "p_home": 60, "p_draw": 25, "p_away": 15, "logged_at": "z"},
    {"date": "2026-12-16", "home": "C", "away": "D", "competition": "x", "p_home": 50, "p_draw": 30, "p_away": 20, "logged_at": "z"}])


class TestFinals(unittest.TestCase):
    def setUp(self):
        self.out = {(f["home"], f["away"]): f for f in fx.finished_fixtures(MATCHES, LOG, today="2026-12-18")}

    def test_window_and_scores(self):
        self.assertEqual(set(self.out), {("A", "B"), ("C", "D"), ("E", "F")})
        self.assertEqual(self.out[("A", "B")]["final"]["score"], "2-1")

    def test_uses_saved_forecast_only(self):
        self.assertTrue(self.out[("A", "B")]["final"]["right"])
        self.assertFalse(self.out[("C", "D")]["final"]["right"])
        none = self.out[("E", "F")]
        self.assertIsNone(none["prediction"])
        self.assertIsNone(none["final"]["right"])
        self.assertIn("did not save", none["reason"])

    def test_kenya_grouping(self):
        self.assertEqual(self.out[("C", "D")]["country"], "Kenya")
        self.assertEqual(self.out[("C", "D")]["league"], "Premier League")


class TestAfrica(unittest.TestCase):
    def test_seasons(self):
        self.assertEqual(fa.previous_seasons("2026-2027", 2), ["2026-2027", "2025-2026", "2024-2025"])
        self.assertEqual(fa.previous_seasons("2026", 1), ["2026", "2025"])
        self.assertEqual(fa.previous_seasons("", 2), [])

    def test_parse_events(self):
        ev = [{"strHomeTeam": "Gor Mahia", "strAwayTeam": "AFC Leopards", "dateEvent": "2026-12-10", "intHomeScore": "2", "intAwayScore": "1"},
              {"strHomeTeam": "Tusker", "strAwayTeam": "KCB", "dateEvent": "2026-12-20", "strTime": "13:00:00", "intHomeScore": None, "intAwayScore": None},
              {"strHomeTeam": "X", "strAwayTeam": "Y", "dateEvent": "2026-12-21", "strTime": "00:00:00", "intHomeScore": "", "intAwayScore": ""},
              {"strHomeTeam": "P", "strAwayTeam": "Q", "dateEvent": "2026-12-10", "intHomeScore": "1", "intAwayScore": "0", "strStatus": "Postponed"},
              {"strHomeTeam": "", "strAwayTeam": "Z", "dateEvent": "2026-12-10"}, {"junk": 1}]
        done, coming = fa.parse_events(ev, "League KEN1", date(2026, 12, 18))
        self.assertEqual([(d["home_team"], d["home_score"]) for d in done], [("Gor Mahia", 2)])
        self.assertEqual(coming[0]["kickoff_utc"], "2026-12-20T13:00Z")
        self.assertEqual(coming[1]["kickoff_utc"], "")

    def test_run_with_fake_api_and_outage(self):
        def fake(url):
            if "lookupleague" in url:
                return {"leagues": [{"strCurrentSeason": "2026-2027"}]}
            if "eventsnextleague" in url:
                return {"events": [{"strHomeTeam": "Tusker", "strAwayTeam": "KCB", "dateEvent": "2026-12-20", "strTime": "13:00:00"}]}
            return {"events": [{"strHomeTeam": "Gor Mahia", "strAwayTeam": "AFC Leopards", "dateEvent": "2026-12-10", "intHomeScore": "2", "intAwayScore": "1"}]}
        with tempfile.TemporaryDirectory() as d:
            fa.DATA_DIR = fa.MATCHES_OUT = fa.FIXTURES_OUT = None
            fa.DATA_DIR = Path(d); fa.MATCHES_OUT = Path(d) / "m.csv"; fa.FIXTURES_OUT = Path(d) / "f.csv"
            lg = Path(d) / "l.csv"; lg.write_text("code,sportsdb_id,country,league,enabled\nKEN1,4745,Kenya,PL,yes\nOFF,1,X,Y,no\n")
            fa.LEAGUES_CSV = lg
            rep = fa.run(fetch=fake, pause=0, today=date(2026, 12, 18))
            self.assertEqual(rep["KEN1"]["matches"], 1)          # same match from 3 seasons is de-duplicated
            self.assertEqual(rep["KEN1"]["fixtures"], 1)
            self.assertNotIn("OFF", rep)
            before = fa.MATCHES_OUT.read_text()
            rep = fa.run(fetch=lambda u: (_ for _ in ()).throw(OSError("down")), pause=0, today=date(2026, 12, 18))
            self.assertEqual(rep["KEN1"]["matches"], 0)
            self.assertEqual(fa.MATCHES_OUT.read_text(), before)  # outage keeps the old file


if __name__ == "__main__":
    unittest.main()
