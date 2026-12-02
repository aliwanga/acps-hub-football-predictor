import sys, tempfile, unittest
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from predictor import trackrecord as tr

def fx(date, home, away, ko=None, p=(50, 30, 20)):
    return {"date": date, "home": home, "away": away, "competition": "X", "kickoff_utc": ko,
            "prediction": {"probabilities": {"home_win": p[0], "draw": p[1], "away_win": p[2]}}}

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)

class TestTrackRecord(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "h" / "f.csv"

    def test_saved_once_never_overwritten_and_late_ones_skipped(self):
        self.assertEqual(tr.add_forecasts([fx("2026-12-02", "A", "B", "2026-12-02T19:00Z"),
                                           fx("2026-12-02", "C", "D", "2026-12-02T11:00Z")], NOW, self.path), 1)
        self.assertEqual(tr.add_forecasts([fx("2026-12-02", "A", "B", "2026-12-02T19:00Z", p=(10, 10, 80))], NOW, self.path), 0)
        self.assertEqual(float(tr.load_log(self.path).p_home[0]), 50)

    def test_scoring(self):
        tr.add_forecasts([fx("2026-12-02", "A", "B"), fx("2026-12-02", "C", "D")], NOW, self.path)
        matches = pd.DataFrame({"date": pd.to_datetime(["2026-12-02"]), "home_team": ["A"], "away_team": ["B"],
                                "home_score": [2], "away_score": [0]})
        s = tr.summary(tr.load_log(self.path), matches)
        self.assertEqual((s["logged"], s["settled"]), (2, 1))
        self.assertTrue(s["recent"][0]["right"])
        self.assertIsNone(s["accuracy"])          # too few matches to quote a percentage

if __name__ == "__main__":
    unittest.main()
