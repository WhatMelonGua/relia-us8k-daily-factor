"""Tests for the 2026 look-ahead guard (ADR-004)."""

import os
import unittest

import pandas as pd

from src import guard


class GuardTests(unittest.TestCase):
    def test_train_dates_pass(self):
        guard.check(pd.Series(pd.to_datetime(["2024-01-02", "2025-12-31"])), "returns",
                    allow_test=False)

    def test_test_date_raises(self):
        with self.assertRaises(guard.LookaheadError):
            guard.check(pd.Series(pd.to_datetime(["2026-01-02"])), "returns", allow_test=False)

    def test_boundary_is_inclusive(self):
        with self.assertRaises(guard.LookaheadError):
            guard.check(["2026-01-02"], "returns", allow_test=False)
        guard.check(["2026-01-01"], "returns", allow_test=False)

    def test_offending_is_sorted_and_unique(self):
        bad = guard.offending(["2026-03-02", "2026-01-05", "2026-03-02", "2025-06-01"])
        self.assertEqual([d.strftime("%Y-%m-%d") for d in bad], ["2026-01-05", "2026-03-02"])

    def test_explicit_allow_wins(self):
        guard.check(["2026-01-02"], "returns", allow_test=True)

    def test_release_env_opens_the_gate(self):
        previous = os.environ.get(guard.RELEASE_ENV)
        try:
            os.environ[guard.RELEASE_ENV] = "1"
            self.assertTrue(guard.release_mode())
            guard.check(["2026-01-02"], "returns")  # allow_test=None -> follows RELEASE
        finally:
            if previous is None:
                os.environ.pop(guard.RELEASE_ENV, None)
            else:
                os.environ[guard.RELEASE_ENV] = previous

    def test_release_env_absent_closes_it(self):
        previous = os.environ.pop(guard.RELEASE_ENV, None)
        try:
            self.assertFalse(guard.release_mode())
            with self.assertRaises(guard.LookaheadError):
                guard.check(["2026-01-02"], "returns")
        finally:
            if previous is not None:
                os.environ[guard.RELEASE_ENV] = previous

    def test_message_names_the_offender(self):
        with self.assertRaises(guard.LookaheadError) as ctx:
            guard.check(["2026-05-04"], "my returns", allow_test=False)
        self.assertIn("2026-05-04", str(ctx.exception))
        self.assertIn("my returns", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
