"""
Input data of Deep Analog on the DWD/IFS dataset (experiments.dwd_ifs.deepanalog.prepare_data): windows, target
times, periods, scaling, validation targets and the scores of the hyperparameter selection
(experiments.dwd_ifs.deepanalog.tuning); the k selection on the validation period of the evaluation
(experiments.dwd_ifs.evaluation).

Synthetic data with the time index as value, as in tests.test_alignment: x_tau = (tau, -tau), y_tau = tau + 0.5;
synthetic dataset file of tests.test_dwd_ifs_data for the reader and the periods.
Conditions, for each window (T3: r = 1, T5: r = 2, T7: r = 3):
- the window of a pseudo-run around a center lead time holds x_{t-2r+1} ... x_{t+1}, the A2E window with seq_len
  2r + 1 of the same target time t (a2e.io.build_features without observation inputs); for T3 the AnEn window
- run time + center lead time, where DeepAnalogs aligns the observation, is the target time t
- every hour between the first and the last run is a window center exactly once; all lead times lie before the end
- the embedding windows (prepare_data.windows) are the run windows and cover the windows of a2e.io.evaluation_split
- the search runs end before the validation period, the anchors before the test period
- the validation targets are the queries and the archive of a2e.io.evaluation_split on the data before the test
  period, with the validation period as queries; the rolling counts are those of a2e.io.rolling_archive
- the scaling uses only the forecasts before the validation period
- the grid holds the windows T3, T5, T7 with the model dimensions 10 and 20
- the reader gives the arrays of StationData; dataset file, periods and window convention are those of
  experiments.dwd_ifs.data
- the final run of a tuning station is its tuning run with the selected configuration
- the scores are those of a2e.metrics
- nearest neighbours are ordered by distance; with a rolling archive they use only the usable archive entries of each
  query; the Deep Analog ensembles of the evaluation use only values known at the issue time of each query
- the validation scores per k of tuning.py (numpy) equal those of the evaluation (StationData.validation_split,
  a2e.io.rolling_archive, evaluation.k_scores); the k grid and the window of the common queries are those of
  experiments.dwd_ifs
- evaluation.k_scores of the first k members of a top-k ensemble equal the scores of the top-k ensemble (softmax over
  the top-k logits); select_k takes the smaller k on equal scores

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

    def test_runs(self):
        for radius in da.WINDOWS.values():
            for first_hour in (0, 5):
                with self.subTest(radius=radius, first_hour=first_hour):
                    self.check_runs(radius, first_hour)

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
        for radius in da.WINDOWS.values():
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
        for radius in da.WINDOWS.values():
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
        """Queries: the validation period; archive: windows known at the issue time of the last query (rolling)."""
        for radius in da.WINDOWS.values():
            config = settings(radius, d_vars=self.station_data.n_variables)
            features, targets = self.station_data.inputs(config, STATIONS[0], end=self.test_index)
            n_queries = self.test_index - self.validation_index - 1
            split = a2e.io.evaluation_split(features, targets, config, test_size=n_queries)
            archive, queries = da.validation_targets(radius, self.validation_index, self.test_index)
            np.testing.assert_array_equal(queries, split.target_index)
            target_index, _ = da.windows(self.data.forecasts[:self.test_index, 0], radius)
            counts = da.rolling_counts(archive, queries)
            np.testing.assert_array_equal(archive[:counts[0]], target_index[split.archive])
            self.assertEqual(self.data.time_index[queries[0]], pd.Timestamp(SYNTHETIC_VALIDATION_START, tz="UTC"))
            self.assertEqual(self.data.time_index[queries[-1]],
                             pd.Timestamp(SYNTHETIC_TEST_START, tz="UTC") - pd.Timedelta(hours=2))
            self.assertEqual(archive[counts[0] - 1], queries[0] - da.TIME_TO_TARGET)
            self.assertEqual(archive[-1], queries[-1] - da.TIME_TO_TARGET)
            # Rolling archive: the archive windows of a2e.io.rolling_archive, and the usable windows known at the issue
            # time of each query (the missing observation of the synthetic dataset lies in the archive)
            rolling = a2e.io.rolling_archive(features, targets, config, split)
            np.testing.assert_array_equal(archive, target_index[rolling.archive])
            valid = np.asarray(rolling.archive_valid)
            self.assertEqual((~valid).sum(), 1)
            np.testing.assert_array_equal(da.rolling_counts(archive[valid], queries), rolling.usable_counts())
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
                da.final_runs(da.TUNING_STATIONS)
            selected = list(da.GRID)[-1]
            da.hyperparameters_file().write_text(json.dumps({"configuration": selected}))
            final = da.final_runs(da.TUNING_STATIONS + ["00298"])
            tuning_runs = da.tuning_runs()
            self.assertEqual(len(tuning_runs), len(da.GRID) * len(da.TUNING_STATIONS))
            self.assertTrue(set(final[:-1]) <= set(tuning_runs))
            self.assertEqual(final[-1], Path(tmp) / selected / "00298")

    def test_grid(self):
        self.assertEqual(sorted(da.GRID), ["T3_hidden10", "T3_hidden20", "T5_hidden10", "T5_hidden20",
                                           "T7_hidden10", "T7_hidden20"])
        self.assertEqual([da.radius(name) for name in da.GRID], [1, 1, 2, 2, 3, 3])
        self.assertEqual(da.overrides("T5_hidden10"),
                         {"model": {"lstm_radius": 2, "lstm_hidden": 10, "lstm_output": 10}})
        merged = da.merge(da.REFERENCE, da.overrides(da.REFERENCE_NAME))
        self.assertEqual(merged["model"]["lstm_hidden"], da.REFERENCE["model"]["lstm_hidden"])
        self.assertEqual(len(da.TUNING_STATIONS), 8)


class TestScaling(unittest.TestCase):

    def test_training_period_only(self):
        rng = np.random.default_rng(4)
        forecasts = rng.normal(size=(100, 2, 3)).astype(np.float32)
        forecasts[5, 1, 2] = np.nan
        forecasts[60:] += 100.0  # validation and test period
        minimum, maximum = da.scaling(forecasts, validation_index=60)
        np.testing.assert_array_equal(minimum, np.nanmin(forecasts[:60], axis=0))
        np.testing.assert_array_equal(maximum, np.nanmax(forecasts[:60], axis=0))
        self.assertEqual(minimum.shape, (2, 3))
        forecasts[:60, 0, 1] = 3.0
        with self.assertRaises(ValueError):
            da.scaling(forecasts, validation_index=60)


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
        expected = np.argsort(distance, axis=1)[:, :7].astype(np.float32)   # nearest first
        np.testing.assert_array_equal(out, expected)

    def test_nearest_neighbours_rolling(self):
        rng = np.random.default_rng(2)
        query, archive = rng.normal(size=(30, 5)), rng.normal(size=(400, 5))
        values = np.arange(400, dtype=np.float32)
        n_usable = rng.integers(7, 400, size=30)
        out = tuning.nearest_neighbours(query, archive, values, k=7, chunk=8, n_usable=n_usable)
        distance = ((query[:, None, :] - archive[None, :, :]) ** 2).sum(-1)
        for i, n in enumerate(n_usable):
            expected = np.argsort(distance[i, :n])[:7].astype(np.float32)
            np.testing.assert_array_equal(out[i], expected)
        with self.assertRaises(ValueError):
            tuning.nearest_neighbours(query, archive, values, k=7, n_usable=np.full(30, 6))

    def test_deepanalog_ensemble_rolling(self):
        from experiments.dwd_ifs.deepanalog_metrics import deepanalog_ensemble, window_settings
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dwd_ifs_hres.npz"
            write_dataset(path, missing_hour="2017-02-05 10:00")
            d = dwd.StationData(path, validation_start=SYNTHETIC_VALIDATION_START, test_start=SYNTHETIC_TEST_START)
        settings = window_settings(1, d.n_variables)
        features, _, _ = d.test_split(settings, "00090")
        n_windows = int(features.shape[0]) - settings.seq_len + 1
        target_index = np.arange(n_windows) + settings.seq_len - 1 + da.TIME_TO_TARGET
        embeddings = np.random.default_rng(3).normal(size=(n_windows, 4))
        ensemble = deepanalog_ensemble(d, "00090", embeddings, target_index, 1)
        values = ensemble.values.numpy()
        self.assertTrue(np.all(np.isfinite(values)))                               # missing archive hour not used
        self.assertTrue(np.all(values.max(axis=1) <= ensemble.target_index - 2))  # known at the issue time
        self.assertGreater(values.max(), ensemble.target_index[0] - 2)             # rolling archive


class TestKSelection(unittest.TestCase):

    def test_conventions(self):
        from experiments.dwd_ifs import evaluation
        from experiments.dwd_ifs.AnEn_Train import KS
        self.assertEqual(tuning.K_GRID, evaluation.K_GRID)
        self.assertEqual(KS, evaluation.K_GRID)
        self.assertEqual(tuning.EVALUATION_SEQ_LEN, dwd.EVALUATION_WINDOW.seq_len)
        self.assertEqual(evaluation.model_label("DeepAnalog", k=evaluation.K_STATION), "DeepAnalog_kstation")
        self.assertEqual(evaluation.k_option("station"), evaluation.K_STATION)

    def test_validation_scores_as_evaluation(self):
        """tuning.validation_k_scores (numpy, DeepAnalogs environment) = evaluation.k_scores of the validation split."""
        from experiments.dwd_ifs.deepanalog_metrics import deepanalog_ensemble, window_settings
        from experiments.dwd_ifs.evaluation import k_scores
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dwd_ifs_hres.npz"
            write_dataset(path, missing_hour="2017-02-05 10:00")   # validation period, station 00090
            d = dwd.StationData(path, validation_start=SYNTHETIC_VALIDATION_START, test_start=SYNTHETIC_TEST_START)
            raw = da.load_dataset(path)
        validation_index, test_index = da.period_index(raw.time_index, SYNTHETIC_VALIDATION_START,
                                                       SYNTHETIC_TEST_START)
        for radius in da.WINDOWS.values():
            for station in STATIONS:
                p = d.position(station)
                target_index, _ = da.windows(raw.forecasts[:, p], radius)
                embeddings = np.random.default_rng(radius).normal(size=(len(target_index), 4)).astype(np.float32)
                ensemble = deepanalog_ensemble(d, station, embeddings, target_index, radius, max(tuning.K_GRID),
                                               period="validation")
                times = d.time_index[ensemble.target_index]
                self.assertEqual(times[0], pd.Timestamp(SYNTHETIC_VALIDATION_START, tz="UTC"))
                self.assertEqual(times[-1], pd.Timestamp(SYNTHETIC_TEST_START, tz="UTC") - pd.Timedelta(hours=2))
                expected = k_scores(ensemble, tuning.K_GRID)
                # embeddings of the windows before the test period only, as tuning.validation_scores
                n = np.searchsorted(target_index, test_index - 1)
                rows = tuning.validation_k_scores(embeddings[:n], target_index[:n], raw.forecasts[:, p],
                                                  raw.observations[:, p], radius, validation_index, test_index)
                self.assertEqual([row["k"] for row in rows], tuning.K_GRID)
                self.assertEqual(rows[0]["queries"], len(ensemble.queries))
                for row in rows:
                    np.testing.assert_allclose(row["CRPS"], expected[row["k"]], rtol=1e-5)  # float32 of a2e.metrics

    def test_k_scores_of_top_k(self):
        from experiments.dwd_ifs.evaluation import Ensemble, k_scores, select_k
        rng = np.random.default_rng(5)
        logits = tf.constant(rng.normal(size=(50, 600)), tf.float32)
        archive_values = tf.constant(rng.gamma(2.0, 2.0, size=(50, 600)), tf.float32)
        y = tf.constant(rng.gamma(2.0, 2.0, size=50), tf.float32)
        split = SimpleNamespace(y_t=y)

        def top_k(k):
            scores, index = tf.math.top_k(logits, k=k)
            return Ensemble(tf.gather(archive_values, index, batch_dims=1), tf.nn.softmax(scores), split,
                            np.arange(50))

        result = k_scores(top_k(400), ks=[10, 75, 400])
        for k in (10, 75, 400):
            ensemble = top_k(k)
            crps = -a2e.metrics.computation.compute_crps(ensemble.values, ensemble.weights, y).numpy()
            self.assertAlmostEqual(result[k], float(np.mean(crps)), places=5)
        with self.assertRaises(ValueError):
            k_scores(top_k(100), ks=[10, 200])
        self.assertEqual(select_k({10: 0.5, 20: 0.4, 30: 0.4}), 20)

    def test_model_ensemble_validation(self):
        """A2E (untrained): validation queries without rows of the test period; k_scores = top-k ensembles."""
        from experiments.dwd_ifs.evaluation import k_scores, model_ensemble
        from tests.test_dwd_ifs_data import make_config
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dwd_ifs_hres.npz"
            write_dataset(path, missing_hour="2017-02-05 10:00")
            d = dwd.StationData(path, validation_start=SYNTHETIC_VALIDATION_START, test_start=SYNTHETIC_TEST_START)
        config = make_config()
        api = a2e.io.Api(config)
        api.model = a2e.factory.Factory(config).build_model(None, None, None)
        features, _, split = d.validation_split(config, "00090")
        end = d.time_index.get_loc(d.test_start)   # rows before the test period only
        np.testing.assert_array_equal(features, d.inputs(config, "00090", end=end)[0])
        ensemble = model_ensemble(api, d, "00090", k=max(tuning.K_GRID), period="validation")
        times = d.time_index[ensemble.target_index]
        self.assertEqual(times[0], pd.Timestamp(SYNTHETIC_VALIDATION_START, tz="UTC"))
        self.assertEqual(times[-1], pd.Timestamp(SYNTHETIC_TEST_START, tz="UTC") - pd.Timedelta(hours=2))
        self.assertNotIn(pd.Timestamp("2017-02-05 10:00", tz="UTC"), times)
        result = k_scores(ensemble, ks=[10, 100])
        for k in (10, 100):
            small = model_ensemble(api, d, "00090", k=k, period="validation")
            crps = -a2e.metrics.computation.compute_crps(small.values, small.weights, small.y_t).numpy()
            self.assertAlmostEqual(result[k], float(np.mean(crps)), places=4)


if __name__ == "__main__":
    unittest.main()
