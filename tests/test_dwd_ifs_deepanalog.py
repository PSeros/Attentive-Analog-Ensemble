"""
Input data of Deep Analog on the DWD/IFS dataset (experiments.dwd_ifs.deepanalog.prepare_data): windows, target
times, periods, validation targets and the scores of the hyperparameter selection
(experiments.dwd_ifs.deepanalog.tuning).

Synthetic data with the time index as value, as in tests.test_alignment: x_tau = (tau, -tau), y_tau = tau + 0.5;
synthetic dataset file of tests.test_dwd_ifs_data for the reader and the periods.
Conditions, for each context (T3: r = 1, T75: r = 37):
- the window of a pseudo-run around a center lead time holds x_{t-2r+1} ... x_{t+1}, the A2E window with seq_len
  2r + 1 of the same target time t (a2e.io.build_features without observation inputs); for T3 the AnEn window
- run time + center lead time, where DeepAnalogs aligns the observation, is the target time t
- every hour between the first and the last run is a window center exactly once; all lead times lie before the end
- the embedding windows (prepare_data.windows) are the run windows and cover the windows of a2e.io.evaluation_split
- the search runs end before the validation period, the anchors before the test period
- the validation targets are the queries and the archive of a2e.io.evaluation_split on the data before the test
  period, with the validation period as queries
- the reader gives the arrays of StationData; dataset file, periods and window convention are those of
  experiments.dwd_ifs.data
- the final run of a tuning station is its tuning run with the selected configuration
- the scores are those of a2e.metrics

Run from the repository root:
    .venv/bin/python -m unittest tests.test_dwd_ifs_deepanalog -v
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import numpy as np
import pandas as pd
import tensorflow as tf
import a2e
from experiments.dwd_ifs import data as dwd
from experiments.dwd_ifs.deepanalog import prepare_data as da
from experiments.dwd_ifs.deepanalog import tuning
from tests.test_dwd_ifs_data import STATIONS, write_dataset
from tests.test_dwd_ifs_data import TEST_START as SYNTHETIC_TEST_START
from tests.test_dwd_ifs_data import VALIDATION_START as SYNTHETIC_VALIDATION_START

N_DAYS = 12


def raw_data(n_time):
    tau = np.arange(n_time, dtype=np.float32)
    return np.stack([tau, -tau], axis=-1), tau[:, None] + 0.5


def settings(radius, d_vars=2):
    return SimpleNamespace(seq_len=2 * radius + 1, foresight=da.FORESIGHT, time_to_target=da.TIME_TO_TARGET,
                           d_vars=d_vars)


class TestRuns(unittest.TestCase):

    def check_runs(self, radius, first_hour):
        n_time = 24 * N_DAYS
        end = n_time - 30
        hours = (np.arange(n_time) + first_hour) % 24
        x, y = raw_data(n_time)
        series = da.predictors(x[:, None, :], da.shift(radius))
        starts = da.run_starts(hours, radius, end)
        n_flts = da.n_flts(radius)
        data = da.run_data(series, starts, n_flts)
        self.assertGreater(len(starts), 2)
        self.assertEqual(data.shape, (2, 1, len(starts), n_flts))
        self.assertTrue(np.isfinite(data).all())
        np.testing.assert_array_equal(hours[starts + radius], 0)
        self.assertTrue((starts + n_flts <= end).all())

        config = settings(radius)
        features, targets = a2e.io.build_features(x, y, config, observation_inputs=False)
        features, targets = np.asarray(features), np.asarray(targets)
        target_index, emb_windows = da.windows(x, radius)
        centers = []
        for k, start in enumerate(starts):
            for c in range(radius, radius + da.HOURS_PER_RUN):
                t = start + c  # run time + lead time
                centers.append(t)
                window = data[:, 0, k, c - radius: c + radius + 1].T  # (2r + 1, variables) as AnEnDatasetWithTimeWindow
                np.testing.assert_array_equal(window[:, 0], np.arange(t - 2 * radius + 1, t + 2))
                np.testing.assert_array_equal(window[:, 1], -window[:, 0])
                if t < target_index[0]:
                    continue  # window before the first row of build_features (x_3)
                # A2E window of target t: features rows r - seq_len + 1 ... r with r = t - time_to_target,
                # target targets[r - fs]
                r = t - da.TIME_TO_TARGET
                np.testing.assert_array_equal(window, features[r - config.seq_len + 1: r + 1])
                self.assertEqual(targets[r - da.FORESIGHT, 0], y[t, 0])
                # Embedding window of the same target time
                np.testing.assert_array_equal(emb_windows[t - target_index[0], :, 0, :], window.T)
        np.testing.assert_array_equal(centers, np.arange(centers[0], centers[-1] + 1))
        np.testing.assert_array_equal(da.run_centers(starts, radius).ravel(), centers)

        # First and last run: the neighbouring days would need data outside the series or after the end
        self.assertLess(starts[0] - 24 - da.shift(radius), 0)
        self.assertGreater(starts[-1] + 24 + n_flts, end)

    def test_runs_t3(self):
        for first_hour in (0, 5):
            self.check_runs(da.CONTEXTS["T3"], first_hour)

    def test_runs_t75(self):
        for first_hour in (0, 5):
            self.check_runs(da.CONTEXTS["T75"], first_hour)

    def test_t3_mapping(self):
        """T3: predictors x_u, runs of 26 lead times from 23 UTC."""
        x, _ = raw_data(24 * N_DAYS)
        series = da.predictors(x[:, None, :], da.shift(1))
        np.testing.assert_array_equal(series[:, 0], x)
        self.assertEqual(da.n_flts(1), 26)
        starts = da.run_starts(np.arange(24 * N_DAYS) % 24, 1, 24 * N_DAYS)
        self.assertEqual(starts[0], 23)


class TestEmbeddingWindows(unittest.TestCase):

    def test_evaluation_split_windows(self):
        """Embedding j of evaluation_split belongs to the window ending in row j + seq_len - 1."""
        n_time = 24 * N_DAYS
        x, y = raw_data(n_time)
        for radius in da.CONTEXTS.values():
            config = settings(radius)
            features, targets = a2e.io.build_features(x, y, config, observation_inputs=False)
            features = np.asarray(features)
            target_index, emb_windows = da.windows(x, radius)
            expected = np.arange(features.shape[0] - config.seq_len + 1) + config.seq_len - 1 + config.time_to_target
            np.testing.assert_array_equal(target_index, expected)
            for j in (0, len(expected) // 2, len(expected) - 1):
                np.testing.assert_array_equal(emb_windows[j, :, 0, :].T, features[j: j + config.seq_len])
            split = a2e.io.evaluation_split(features, targets, config, test_size=24)
            np.testing.assert_array_equal(target_index[split.query], split.target_index)
            archive_rows = np.arange(max(config.seq_len - 1, config.foresight), split.last_archive_row + 1)
            np.testing.assert_array_equal(target_index[split.archive], archive_rows + config.time_to_target)


class TestDataset(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "dwd_ifs_hres.npz"
        write_dataset(cls.path, missing_hour="2017-02-05 10:00")
        cls.station_data = dwd.StationData(cls.path, validation_start=SYNTHETIC_VALIDATION_START,
                                           test_start=SYNTHETIC_TEST_START)
        cls.data = da.load_dataset(cls.path)
        cls.validation_index, cls.test_index = da.period_index(cls.data.time_index, SYNTHETIC_VALIDATION_START,
                                                               SYNTHETIC_TEST_START)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_reader_as_station_data(self):
        np.testing.assert_array_equal(self.data.forecasts, self.station_data.forecasts)
        np.testing.assert_array_equal(self.data.observations[..., None], self.station_data.observations)
        self.assertTrue(self.data.time_index.equals(self.station_data.time_index))
        self.assertEqual(self.data.station_ids, self.station_data.station_ids)
        self.assertEqual(self.data.variables, self.station_data.variables)
        np.testing.assert_array_equal(self.data.lat, self.station_data.stations["lat"])
        meta = da.load_dataset(self.path, arrays=False)
        self.assertFalse(hasattr(meta, "forecasts"))
        self.assertEqual(da.station_positions(meta.station_ids, STATIONS[::-1]), [1, 0])
        with self.assertRaises(SystemExit):
            da.station_positions(meta.station_ids, ["99999"])

    def test_conventions_of_station_data(self):
        self.assertEqual(da.DATASET_FILE, dwd.DWD_IFS_FILE)
        self.assertEqual((da.VALIDATION_START, da.TEST_START), (dwd.VALIDATION_START, dwd.TEST_START))
        self.assertEqual((da.FORESIGHT, da.TIME_TO_TARGET),
                         (dwd.EVALUATION_WINDOW.foresight, dwd.EVALUATION_WINDOW.time_to_target))
        self.assertEqual(da.MODEL_DIR, dwd.TRAINED_MODELS_DIR / "DeepAnalog")
        time_index = self.station_data.time_index
        self.assertEqual(self.validation_index, time_index.get_loc(self.station_data.validation_start))
        self.assertEqual(self.test_index, time_index.get_loc(self.station_data.test_start))

    def test_periods(self):
        hours = self.data.time_index.hour
        for radius in da.CONTEXTS.values():
            starts = da.run_starts(hours, radius, end=self.test_index)
            runs = da.period_runs(starts, radius, self.validation_index)
            centers = da.run_centers(runs["anchors"], radius)
            # Anchors: all lead times before the test period, the run of the next day would reach it
            self.assertTrue((runs["anchors"] + da.n_flts(radius) <= self.test_index).all())
            self.assertGreater(runs["anchors"][-1] + 24 + da.n_flts(radius), self.test_index)
            np.testing.assert_array_equal(centers.ravel(), np.arange(centers[0, 0], centers[-1, -1] + 1))
            # Search: window centers before the validation period, the next run reaches it
            self.assertTrue((da.run_centers(runs["search"], radius) < self.validation_index).all())
            following = runs["anchors"][len(runs["search"])]
            self.assertGreaterEqual(da.run_centers(following[None], radius)[0, -1], self.validation_index)
            self.assertEqual(runs["split"], self.validation_index)
            self.assertEqual(self.data.time_index[runs["split"]], pd.Timestamp(SYNTHETIC_VALIDATION_START, tz="UTC"))

    def test_validation_targets_as_evaluation_split(self):
        """Queries: the validation period; archive: windows known at the issue time of the first query."""
        for radius in da.CONTEXTS.values():
            config = settings(radius, d_vars=self.station_data.n_variables)
            features, targets = self.station_data.inputs(config, STATIONS[0], end=self.test_index)
            n_queries = self.test_index - self.validation_index - 1
            split = a2e.io.evaluation_split(features, targets, config, test_size=n_queries)
            archive, queries = da.validation_targets(radius, self.validation_index, self.test_index)
            np.testing.assert_array_equal(queries, split.target_index)
            target_index, _ = da.windows(self.data.forecasts[:self.test_index, 0], radius)
            np.testing.assert_array_equal(archive, target_index[split.archive])
            self.assertEqual(self.data.time_index[queries[0]], pd.Timestamp(SYNTHETIC_VALIDATION_START, tz="UTC"))
            self.assertEqual(self.data.time_index[queries[-1]],
                             pd.Timestamp(SYNTHETIC_TEST_START, tz="UTC") - pd.Timedelta(hours=2))
            self.assertEqual(archive[-1], queries[0] - da.TIME_TO_TARGET)
            # Usable: observed target and complete window
            y = self.data.observations[:, 0]
            emb = np.ones((len(target_index), 3), dtype=np.float32)
            emb[queries[3] - target_index[0]] = np.nan
            ok = tuning.usable(queries, y, emb, target_index[0])
            np.testing.assert_array_equal(~ok, ~np.isfinite(y[queries]) | (np.arange(len(queries)) == 3))
            self.assertEqual((~ok).sum(), 2)  # the missing observation of the synthetic dataset and the NaN window


class TestRunDirectories(unittest.TestCase):

    def test_final_runs_of_tuning_stations(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(da, "MODEL_DIR", Path(tmp)):
            with self.assertRaises(SystemExit):
                da.final_runs("T3", da.TUNING_STATIONS)
            selected = list(da.GRID)[-1]
            da.hyperparameters_file("T3").parent.mkdir(parents=True)
            da.hyperparameters_file("T3").write_text(json.dumps({"configuration": selected}))
            final = da.final_runs("T3", da.TUNING_STATIONS + ["00298"])
            tuning_runs = da.tuning_runs("T3")
            self.assertEqual(len(tuning_runs), len(da.GRID) * len(da.TUNING_STATIONS))
            self.assertTrue(set(final[:-1]) <= set(tuning_runs))
            self.assertEqual(final[-1], Path(tmp) / "T3" / selected / "00298")


class TestTuningScores(unittest.TestCase):

    def test_scores_as_a2e_metrics(self):
        rng = np.random.default_rng(0)
        members = rng.gamma(2.0, 2.0, size=(200, 100)).astype(np.float32)
        y = rng.gamma(2.0, 2.0, size=200).astype(np.float32)
        result = tuning.scores(members, y.astype(np.float64))
        x, w = tf.constant(members), tf.ones(members.shape) / members.shape[1]
        y_tf = tf.constant(y)
        bias = a2e.metrics.computation.compute_bias(x, w, y_tf).numpy()[:, 0]
        self.assertAlmostEqual(result["Bias"], float(np.mean(bias)), places=4)
        self.assertAlmostEqual(result["RMSE"], float(np.sqrt(np.mean(bias ** 2))), places=4)
        self.assertAlmostEqual(result["CRPS"], float(np.mean(-a2e.metrics.computation.compute_crps(x, w, y_tf))),
                               places=4)
        self.assertAlmostEqual(result["SCRPS"], float(np.mean(-a2e.metrics.computation.compute_scrps(x, w, y_tf))),
                               places=4)

    def test_nearest_neighbours(self):
        rng = np.random.default_rng(1)
        query, archive = rng.normal(size=(30, 5)), rng.normal(size=(400, 5))
        values = np.arange(400, dtype=np.float32)
        out = tuning.nearest_neighbours(query, archive, values, k=7)
        distance = ((query[:, None, :] - archive[None, :, :]) ** 2).sum(-1)
        expected = np.sort(np.argsort(distance, axis=1)[:, :7], axis=1).astype(np.float32)
        np.testing.assert_array_equal(np.sort(out, axis=1), expected)


if __name__ == "__main__":
    unittest.main()
