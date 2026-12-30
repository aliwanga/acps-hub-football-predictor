import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from predictor.data import COLUMNS, normalise
from predictor.tables import build_tables

rows = [  # last season (should be ignored), then a long break, then this season
    ("2026-03-01", "A", "B", 5, 0, "League E0", False),
    ("2026-08-10", "A", "B", 2, 0, "League E0", False),
    ("2026-08-17", "C", "A", 1, 1, "League E0", False),
    ("2026-08-24", "B", "C", 0, 3, "League E0", False),
    ("2026-10-10", "A", "C", 1, 2, "League E0", False),
    ("2026-12-12", "Old", "Older", 1, 0, "League E1", False),      # stale league: dropped
    ("2026-12-12", "Brazil", "Peru", 1, 0, "Friendly", True),      # not a league
]
rows[5] = ("2026-04-12", "Old", "Older", 1, 0, "League E1", False)
M = normalise(pd.DataFrame(rows, columns=COLUMNS))

class T(unittest.TestCase):
    def setUp(self):
        self.r = build_tables(M, today="2026-12-20")
    def test_one_current_league_only(self):
        self.assertEqual([t["code"] for t in self.r["tables"]], ["E0"])
    def test_points_order_and_season_cut(self):
        t = self.r["tables"][0]
        self.assertEqual(t["from"], "2026-08-10")
        self.assertEqual([(r[0], r[7]) for r in t["rows"]], [("C", 7), ("A", 4), ("B", 0)])
    def test_team_page_data(self):
        a = self.r["teams"]["A"]
        self.assertEqual((a["pos"], a["of"], a["pts"]), (2, 3, 4))
        self.assertEqual(a["last"][0], ["2026-10-10", "C", "H", 1, 2])      # newest first
        self.assertEqual(a["home"], [1, 0, 1, 3, 2])
        self.assertEqual(a["away"], [0, 1, 0, 1, 1])
    def test_form_letters(self):
        c = [r for r in self.r["tables"][0]["rows"] if r[0] == "C"][0]
        self.assertEqual(c[8], "DWW")          # C: drew A, beat B, beat A (oldest first)
if __name__ == "__main__":
    unittest.main()
