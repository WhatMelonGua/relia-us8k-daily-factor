"""Tests for the label contract (RULES.md, rule 2).

The rule says a factor value for date d may use "no prices, returns or other data from
after that moment".  For labels that means the next-session shift must happen *after* the
panel is clipped -- otherwise labelling 2025-12-31 quietly reads the 2026-01-02 close.
"""

import unittest

import pandas as pd

from src import guard
from src.preprocess import labels

DATES = ["2025-12-29", "2025-12-30", "2025-12-31", "2026-01-02"]
#: The 2026 close is absurd on purpose: if it leaks into a label, the number explodes.
PRICES = [100.0, 101.0, 102.0, 999.0]


def panel(values=PRICES, dates=DATES) -> pd.DataFrame:
    return pd.DataFrame({"AAA": values}, index=pd.to_datetime(dates))


class NoLookAheadTests(unittest.TestCase):
    def test_clip_happens_before_the_shift(self):
        out = labels.returns(panel(), end="2025-12-31")
        self.assertEqual(
            [d.strftime("%Y-%m-%d") for d in out["date"]],
            ["2025-12-29", "2025-12-30"],
            "2025-12-31 would need the 2026 close to be labelled, so it must be dropped",
        )
        self.assertAlmostEqual(out["ret"].iloc[0], 101 / 100 - 1, places=10)
        self.assertAlmostEqual(out["ret"].iloc[1], 102 / 101 - 1, places=10)
        self.assertLess(out["ret"].max(), 0.02, "the 2026 close leaked into a label")

    def test_the_fixture_would_explode_without_the_clip(self):
        # guards the guard: proves the assertion above can actually fail
        out = labels.returns(panel())
        self.assertGreater(out["ret"].max(), 8.0)

    def test_last_row_has_no_label(self):
        out = labels.returns(panel(), end="2026-01-02")
        self.assertEqual(out["date"].nunique(), 3)
        self.assertNotIn(pd.Timestamp("2026-01-02"), set(out["date"]))

    def test_start_clips_too(self):
        out = labels.returns(panel(), start="2025-12-30", end="2025-12-31")
        self.assertEqual([d.strftime("%Y-%m-%d") for d in out["date"]], ["2025-12-30"])


class WriteGuardTests(unittest.TestCase):
    def test_write_refuses_test_period_dates(self):
        frame = pd.DataFrame({"date": pd.to_datetime(["2026-01-02"]),
                              "ticker": ["AAA"], "ret": [0.01]})
        with self.assertRaises(guard.LookaheadError):
            labels.write(frame)

    def test_write_allows_training_dates(self):
        frame = pd.DataFrame({"date": pd.to_datetime(["2025-06-02"]),
                              "ticker": ["AAA"], "ret": [0.01]})
        path = labels.write(frame, path=".tmp/test_returns.csv")
        self.assertTrue(path.exists())
        path.unlink()


class SectorExcessTests(unittest.TestCase):
    def test_demeans_within_sector_on_each_day(self):
        frame = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-02"] * 3),
            "ticker": ["A", "B", "C"],
            "ret": [0.03, 0.01, 0.20],
        })
        sectors = pd.DataFrame({"ticker": ["A", "B", "C"],
                                "sector": ["Tech", "Tech", "Energy"]})
        out = labels.sector_excess(frame, sectors).set_index("ticker")
        self.assertAlmostEqual(out.loc["A", "ret_excess"], 0.01, places=10)
        self.assertAlmostEqual(out.loc["B", "ret_excess"], -0.01, places=10)
        # a sector with one member has nothing to be relative to
        self.assertAlmostEqual(out.loc["C", "ret_excess"], 0.0, places=10)

    def test_missing_sector_raises(self):
        frame = pd.DataFrame({"date": pd.to_datetime(["2025-01-02"]),
                              "ticker": ["ZZZ"], "ret": [0.01]})
        sectors = pd.DataFrame({"ticker": ["A"], "sector": ["Tech"]})
        with self.assertRaises(ValueError):
            labels.sector_excess(frame, sectors)


if __name__ == "__main__":
    unittest.main()
