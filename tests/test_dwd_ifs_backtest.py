"""
Evaluation over the whole series (experiments.dwd_ifs.backtest) on the synthetic dataset of tests.test_dwd_ifs_data
(observation value y_t = t, station 00090 with a missing test and archive hour).

Conditions:
- AnEn with the queries from an earlier start: in the test period the ensembles equal those of the evaluation of the
  test period with the rolling archive (evaluation.anen_ensemble(..., rolling=True)), including the predictor
  standard deviations of the static test archive
- every analog value is known at the issue time t - 2 of its own query
- yearly scores: one row per station, model and year with the period of the year

Run from the repository root:
    uv run -m unittest tests.test_dwd_ifs_backtest -v
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
import pandas as pd
from experiments.dwd_ifs import backtest
from experiments.dwd_ifs.data import StationData
from experiments.dwd_ifs.evaluation import anen_ensemble
from tests.test_dwd_ifs_data import MISSING_ARCHIVE, MISSING_TEST, TEST_START, VALIDATION_START, write_dataset

BACKTEST_START = "2017-02-05"


class TestBacktestAnEn(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name) / "data.npz"
        write_dataset(path, missing_hour=MISSING_TEST)
        cls.data = StationData(path, validation_start=VALIDATION_START, test_start=TEST_START)
        cls.data.observations[cls.data.time_index.get_loc(pd.Timestamp(MISSING_ARCHIVE, tz="UTC")), 0, 0] = np.nan
        cls.test_start = cls.data.test_start
        cls.reference = anen_ensemble(cls.data, "00090", rolling=True)
        cls.data.test_start = pd.Timestamp(BACKTEST_START, tz="UTC")
        cls.ensemble = backtest.anen_ensemble(cls.data, "00090", cls.test_start)
        cls.data.test_start = cls.test_start

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_queries(self):
        t = self.ensemble.target_index
        first = self.data.time_index.get_loc(pd.Timestamp(BACKTEST_START, tz="UTC"))
        self.assertEqual(t[0], first)
        self.assertTrue(np.isin(self.reference.target_index, t).all())
        np.testing.assert_array_equal(self.ensemble.y_t.numpy(), t)

    def test_test_period_as_rolling_evaluation(self):
        in_test = np.isin(self.ensemble.target_index, self.reference.target_index)
        np.testing.assert_array_equal(self.ensemble.values.numpy()[in_test], self.reference.values.numpy())

    def test_analogs_known_at_issue_time(self):
        values = self.ensemble.values.numpy()
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertTrue(np.all(values.max(axis=1) <= self.ensemble.target_index - 2))
        # The archive grows: later queries use analogs that earlier queries could not use
        first_test = np.flatnonzero(self.ensemble.target_index >= self.reference.target_index[0])[0]
        self.assertGreater(values[first_test:].max(), self.ensemble.target_index[0] - 2)


class TestYearlyScores(unittest.TestCase):

    def test_rows_and_periods(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            time = pd.date_range("2023-12-31 22:00", "2025-01-01 01:00", freq="h").values.astype("datetime64[s]")
            n = len(time)
            (directory / "AnEn").mkdir()
            np.savez(directory / "AnEn" / "AnEn_02429.npz", time=time, bias=np.ones(n), crps=np.arange(n, dtype=float),
                     scrps=np.zeros(n))
            with mock.patch.object(backtest, "BACKTEST_DIR", directory):
                table = backtest.yearly_scores()
        self.assertEqual(table.year.tolist(), [2023, 2024, 2025])
        self.assertEqual(table.period.tolist(), ["training", "validation", "test"])
        self.assertEqual(table.n.tolist(), [2, n - 4, 2])
        self.assertTrue((table.station == "02429").all() and (table.model == "AnEn").all())
        np.testing.assert_allclose(table.CRPS.tolist(), [0.5, np.mean(np.arange(2, n - 2)), n - 1.5])


if __name__ == "__main__":
    unittest.main()
