"""
StationData (experiments.dwd_ifs.data): file format, periods and alignment with the A2E pipeline. AnEn and reference
forecasts of experiments.dwd_ifs.evaluation.

Synthetic dataset with the hour index as observation value (y_t = t) and short periods; conditions:
- the training inputs end before the test period; the pipeline validation samples are exactly the samples whose
  target time lies in the validation period
- the test queries have the target times test_start ... last hour - foresight; queries with a missing observation
  are not among the common test queries
- variables can be selected; an observation channel only if d_vars exceeds the number of forecast variables
- several stations (CA2E): features (time, stations, d_vars), the same validation fraction, location index from
  config.location_ids
- AnEn: the common test queries of A2E, k observed analog values known at the issue time of the first query
- persistence and PeEn: the most recent observations at or before t - 2, missing hours skipped; IFS: x_t

Run from the repository root:
    .venv/bin/python -m unittest tests.test_dwd_ifs_data -v
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import a2e
from a2e.pipeline.a2e import _shift_rows
from experiments.dwd_ifs.data import StationData
from experiments.dwd_ifs.evaluation import (K, anen_ensemble, anen_test_split, ifs_ensemble, member_ensemble,
                                            recent_observations)

START, END = "2017-01-01", "2017-02-14 23:00"
VALIDATION_START, TEST_START = "2017-02-01", "2017-02-10"
MISSING_TEST, MISSING_ARCHIVE = "2017-02-12 05:00", "2017-02-05 10:00"
VARIABLES = ["wind_speed_10m", "u_10m", "v_10m"]
STATIONS = ["00090", "00282"]


def make_config(d_vars=3):
    return a2e.io.ModelConfig(model_type="A2E", similarity_metric="cosine_similarity", d_model=4, n_blocks=4,
                              seq_len=5, lookback=72, foresight=1, time_to_target=2, d_vars=d_vars)


def write_dataset(path: Path, missing_hour=None):
    time = pd.date_range(START, END, freq="h", tz="UTC")
    n = len(time)
    rng = np.random.default_rng(0)
    obs = np.tile(np.arange(n, dtype=np.float32)[:, None], (1, len(STATIONS)))
    if missing_hour is not None:
        obs[time.get_loc(pd.Timestamp(missing_hour, tz="UTC")), 0] = np.nan
    forecasts = rng.normal(size=(n, len(STATIONS), len(VARIABLES))).astype(np.float32)
    forecasts[:, :, 1] = 10.0 + np.arange(len(STATIONS))  # u_10m: constant per station
    stations = {c: np.array([1.0, 2.0]) for c in ["lat", "lon", "height", "cell_lat", "cell_lon", "cell_elevation",
                                                  "distance_km", "height_difference_m"]}
    np.savez_compressed(path, time=time.as_unit("s").asi8, observations=obs, forecasts=forecasts,
                        variables=np.array(VARIABLES), units=np.array(["m/s"] * 3),
                        station_id=np.array(STATIONS), name=np.array(["A", "B"]), state=np.array(["X", "Y"]),
                        meta=np.array(json.dumps({"period": "test"})), **stations)


class TestStationData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "data.npz"
        write_dataset(cls.path, missing_hour=MISSING_TEST)
        cls.data = StationData(cls.path, validation_start=VALIDATION_START, test_start=TEST_START)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_file(self):
        d = self.data
        self.assertEqual(d.forecasts.shape, (len(d.time_index), 2, 3))
        self.assertEqual(d.observations.shape, (len(d.time_index), 2, 1))
        self.assertEqual(d.station_ids, STATIONS)
        self.assertEqual(d.position("00282"), 1)
        self.assertEqual(d.meta["period"], "test")
        self.assertEqual(str(d.time_index.tz), "UTC")

    def test_variable_selection(self):
        d = StationData(self.path, variables=["u_10m", "wind_speed_10m"], validation_start=VALIDATION_START,
                        test_start=TEST_START)
        self.assertEqual(d.n_variables, 2)
        np.testing.assert_array_equal(d.forecasts[:, 1, 0], 11.0)
        with self.assertRaises(ValueError):
            StationData(self.path, variables=["cape"], validation_start=VALIDATION_START, test_start=TEST_START)

    def test_observation_channel(self):
        features, _ = self.data.inputs(make_config(d_vars=3), "00090")
        self.assertEqual(features.shape[-1], 3)
        features, _ = self.data.inputs(make_config(d_vars=4), "00090")
        self.assertEqual(features.shape[-1], 4)

    def test_training_inputs_and_pipeline(self):
        config = make_config()
        d = self.data
        features, targets, fraction = d.training_inputs(config, "00090")
        idx = config.foresight + config.time_to_target
        test_row = d.time_index.get_loc(pd.Timestamp(TEST_START, tz="UTC"))
        self.assertEqual(features.shape[0], test_row - idx)  # nothing of the test period

        pipeline = a2e.pipeline.A2EPipeline(features, targets, config, test_size=fraction, batch_size=8)
        n_validation = int(np.sum(d.time_index[np.arange(pipeline.num_samples) + config.lookback
                                               + 2 * config.time_to_target]
                                  >= pd.Timestamp(VALIDATION_START, tz="UTC")))
        self.assertEqual(pipeline.test_size, n_validation)

        # raw samples: y_t is the hour index of the target time
        x_s = tf.constant(pipeline._to_series(np.asarray(features)), tf.float32)
        y_s = tf.constant(pipeline._to_series(_shift_rows(np.asarray(targets), config.foresight, 0.0)), tf.float32)
        first_validation = pd.Timestamp(VALIDATION_START, tz="UTC")
        for i, expected in [(pipeline.train_size, first_validation),
                            (pipeline.train_size - 1, first_validation - pd.Timedelta(hours=1)),
                            (pipeline.num_samples - 1, pd.Timestamp(TEST_START, tz="UTC") - pd.Timedelta(hours=2))]:
            _, y_t = pipeline._create_step(x_s, y_s, pipeline._m_s, tf.constant([0]), tf.constant([[i]]))
            self.assertEqual(d.time_index[int(y_t.numpy()[0])], expected)

    def test_training_inputs_of_several_stations(self):
        config = make_config()
        config.model_type, config.max_locations, config.location_ids = "CA2E", 2, ["00282", "00090"]
        features, targets, fraction = self.data.training_inputs(config, config.location_ids)
        self.assertEqual(features.shape[1:], (2, 3))
        np.testing.assert_array_equal(np.asarray(features)[:, 0, 1], 11.0)  # u_10m of 00282
        single, single_targets, single_fraction = self.data.training_inputs(make_config(), "00090")
        np.testing.assert_array_equal(np.asarray(features)[:, 1], np.asarray(single))
        self.assertEqual(fraction, single_fraction)
        pipeline = a2e.pipeline.CA2EPipeline(features, targets, config, test_size=fraction, batch_size=8)
        a2e_pipeline = a2e.pipeline.A2EPipeline(single, single_targets, make_config(), test_size=fraction,
                                                batch_size=8)
        self.assertEqual(pipeline.num_test_per_location, a2e_pipeline.num_test_per_location)
        self.assertEqual(self.data.location_index(config, "00090"), 1)
        with self.assertRaises(ValueError):
            self.data.location_index(config, "99999")

    def test_test_split(self):
        config = make_config()
        d = self.data
        _, _, split = d.test_split(config, "00090")
        times = d.time_index[split.target_index]
        self.assertEqual(times[0], pd.Timestamp(TEST_START, tz="UTC"))
        self.assertEqual(times[-1], d.time_index[-2])     # x_{t+1} needed
        np.testing.assert_array_equal(np.asarray(split.y_t)[split.query_valid],
                                      split.target_index[split.query_valid])
        # archive values known at the issue time t - time_to_target of the first query
        self.assertLessEqual(split.last_archive_row + config.time_to_target, split.first_query_row)

        queries = d.test_queries(split, "00090")
        missing = d.time_index.get_loc(pd.Timestamp(MISSING_TEST, tz="UTC"))
        self.assertNotIn(missing, split.target_index[queries])
        self.assertEqual(len(queries), len(split.target_index) - 1)
        self.assertEqual(len(d.test_queries(d.test_split(config, "00282")[2], "00282")), len(split.target_index))

    def test_stations_from_argv(self):
        self.assertEqual(self.data.stations_from_argv([]), STATIONS)
        self.assertEqual(self.data.stations_from_argv(["00282"]), ["00282"])
        with self.assertRaises(SystemExit):
            self.data.stations_from_argv(["12345"])



class TestEvaluationInputs(unittest.TestCase):
    """AnEn and reference forecasts on the synthetic dataset, station 00090 with a missing test and archive hour."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name) / "data.npz"
        write_dataset(path, missing_hour=MISSING_TEST)
        cls.data = StationData(path, validation_start=VALIDATION_START, test_start=TEST_START)
        cls.data.observations[cls.data.time_index.get_loc(pd.Timestamp(MISSING_ARCHIVE, tz="UTC")), 0, 0] = np.nan

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_recent_observations(self):
        d = self.data
        gap = d.time_index.get_loc(pd.Timestamp(MISSING_TEST, tz="UTC"))
        target_index = np.array([gap + 2, gap + 3, gap + 10])
        np.testing.assert_array_equal(recent_observations(d, "00090", target_index, 3),
                                      [[gap - 1, gap - 2, gap - 3], [gap + 1, gap - 1, gap - 2],
                                       [gap + 8, gap + 7, gap + 6]])
        np.testing.assert_array_equal(recent_observations(d, "00282", target_index, 1)[:, 0], target_index - 2)
        with self.assertRaises(ValueError):
            recent_observations(d, "00090", np.array([3]), 3)

    def test_anen_ensemble(self):
        d = self.data
        ensemble = anen_ensemble(d, "00090")
        _, _, split = d.test_split(make_config(), "00090")
        np.testing.assert_array_equal(ensemble.target_index, split.target_index[d.test_queries(split, "00090")])
        np.testing.assert_array_equal(ensemble.y_t.numpy(), ensemble.target_index)
        values = ensemble.values.numpy()
        self.assertEqual(values.shape, (len(ensemble.target_index), K))
        self.assertTrue(np.all(np.isfinite(values)))                            # missing archive hour not selected
        self.assertLessEqual(values.max(), ensemble.target_index[0] - 2)        # known at the first issue time
        np.testing.assert_allclose(ensemble.weights.numpy().sum(axis=1), 1.0, rtol=1e-6)

    def test_reference_forecasts(self):
        d = self.data
        _, _, split, queries = anen_test_split(d, "00090")
        target_index = split.target_index[queries]
        peen = member_ensemble(recent_observations(d, "00090", target_index, 4), split, queries)
        np.testing.assert_array_equal(peen.y_t.numpy(), target_index)
        np.testing.assert_allclose(peen.weights.numpy(), 0.25)
        ifs = ifs_ensemble(d, "00090", peen)
        np.testing.assert_array_equal(ifs.values.numpy()[:, 0], d.forecasts[target_index, 0, 0])
        np.testing.assert_array_equal(ifs.weights.numpy(), 1.0)


if __name__ == "__main__":
    unittest.main()
