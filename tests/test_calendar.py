"""Tests for the timing contract (ADR-002).  This is the module that decides everything."""

import unittest

import pandas as pd

from src.preprocess import calendar


def weekdays(start: str, end: str) -> pd.DatetimeIndex:
    return pd.bdate_range(start, end)


JAN = weekdays("2024-01-22", "2024-02-02")
JUL = weekdays("2024-06-28", "2024-07-03")
DEC = weekdays("2024-11-29", "2024-12-04")


class SessionMappingTests(unittest.TestCase):
    def test_premarket_same_day(self):
        # 11:35Z on 2024-01-23 is 06:35 ET -> that session may use it.
        self.assertEqual(calendar.session_of("2024-01-23T11:35:03.000Z", JAN),
                         pd.Timestamp("2024-01-23"))

    def test_just_before_cutoff_same_day(self):
        # 15:59 ET in January is 20:59Z.
        self.assertEqual(calendar.session_of("2024-01-23T20:59:00.000Z", JAN),
                         pd.Timestamp("2024-01-23"))

    def test_exactly_at_cutoff_rolls_forward(self):
        # 16:00 ET is not "before 16:00".
        self.assertEqual(calendar.session_of("2024-01-23T21:00:00.000Z", JAN),
                         pd.Timestamp("2024-01-24"))

    def test_after_close_rolls_forward(self):
        self.assertEqual(calendar.session_of("2024-01-29T21:10:51.000Z", JAN),
                         pd.Timestamp("2024-01-30"))

    def test_friday_after_close_goes_to_monday(self):
        # Friday 2024-01-26 17:00 ET = 22:00Z.
        self.assertEqual(calendar.session_of("2024-01-26T22:00:00.000Z", JAN),
                         pd.Timestamp("2024-01-29"))

    def test_weekend_filing_goes_to_monday(self):
        # Saturday 2024-01-27 10:00 ET is before the cutoff, but Saturday is no session.
        self.assertEqual(calendar.session_of("2024-01-27T15:00:00.000Z", JAN),
                         pd.Timestamp("2024-01-29"))

    def test_daylight_saving_after_close(self):
        # 2024-07-01 20:30Z is 16:30 EDT -> next session.
        self.assertEqual(calendar.session_of("2024-07-01T20:30:00.000Z", JUL),
                         pd.Timestamp("2024-07-02"))

    def test_daylight_saving_same_clock_time_stays_put(self):
        # 2024-12-02 20:30Z is 15:30 EST -> same session.  Same UTC clock, opposite verdict.
        self.assertEqual(calendar.session_of("2024-12-02T20:30:00.000Z", DEC),
                         pd.Timestamp("2024-12-02"))

    def test_naive_input_is_treated_as_utc(self):
        self.assertEqual(calendar.session_of("2024-01-23 11:35:03", JAN),
                         pd.Timestamp("2024-01-23"))

    def test_beyond_calendar_raises(self):
        with self.assertRaises(ValueError):
            calendar.session_of("2024-03-01T12:00:00.000Z", JAN)

    def test_usable_at_matches_session(self):
        self.assertTrue(calendar.usable_at("2024-01-23T11:35:03.000Z", "2024-01-23", JAN))
        self.assertFalse(calendar.usable_at("2024-01-23T21:00:00.000Z", "2024-01-23", JAN))

    def test_vectorised_matches_scalar(self):
        stamps = pd.Series(
            ["2024-01-23T11:35:03.000Z", "2024-01-23T21:00:00.000Z",
             "2024-01-26T22:00:00.000Z", "2024-01-27T15:00:00.000Z"]
        )
        got = calendar.sessions_of(stamps, JAN).tolist()
        want = [calendar.session_of(s, JAN) for s in stamps]
        self.assertEqual(got, want)


class CutoffDayTests(unittest.TestCase):
    def test_cutoff_day_is_naive(self):
        self.assertIsNone(calendar.cutoff_day("2024-01-23T11:35:03.000Z").tzinfo)

    def test_cutoff_day_before_and_after(self):
        self.assertEqual(calendar.cutoff_day("2024-01-23T11:35:03.000Z"),
                         pd.Timestamp("2024-01-23"))
        self.assertEqual(calendar.cutoff_day("2024-01-23T21:00:00.000Z"),
                         pd.Timestamp("2024-01-24"))


if __name__ == "__main__":
    unittest.main()
