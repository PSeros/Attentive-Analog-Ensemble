"""
Forward selection of the AnEn predictor weights and k (experiments.dwd_ifs.AnEn_Train) and the evaluation with the
selected weights (experiments.dwd_ifs.evaluation.anen_ensemble).

Synthetic dataset of tests.test_dwd_ifs_data (short periods, station 00090 with a missing validation hour) and
synthetic windows; conditions:
- queries: the target times of the validation period; archive: the windows known at the issue time of the first
  query; queries with a missing observation are left out
- the CRPS of a weighting in the selection equals the CRPS of a2e.model.AnEn with these weights and k, and does not
  depend on the chunk size
- the selection starts with the predictor that determines the observations, the weights sum to 1, the CRPS decreases
  from step to step, the reference is AnEn with equal weights
- anen_ensemble with weights 1 and k = ANEN_K is the AnEn of anen_metrics.py (its default); the equal-weights
  reference of the selection uses k = ANEN_K
- the global k of anen_metrics.py: the first k members of the validation ensemble are the AnEn with k analogs;
  the k with the lowest mean CRPS over the stations
- evaluation.select_global_k: writes the validation CRPS of all stations with the global k and reuses complete rows

Run from the repository root:
    .venv/bin/python -m unittest tests.test_dwd_ifs_anen_fs -v
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from experiments.dwd_ifs import AnEn_Train as fs
from experiments.dwd_ifs.data import StationData
from experiments.dwd_ifs.evaluation import ANEN_K, GLOBAL_K_GRID, K_GRID, anen_ensemble, global_k, k_scores
from tests.test_dwd_ifs_data import MISSING_ARCHIVE, TEST_START, VALIDATION_START, write_dataset


class TestValidationSelection(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name) / "data.npz"
        write_dataset(path, missing_hour=MISSING_ARCHIVE)   # inside the validation period of the synthetic data
        cls.data = StationData(path, validation_start=VALIDATION_START, test_start=TEST_START)
        cls.inputs, cls.split = fs.validation_split(cls.data, "00090")
        cls.windows = fs.selection_inputs(cls.inputs, cls.split)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_periods(self):
        d, split = self.data, self.split
        validation_index = d.time_index.get_loc(d.validation_start)
        test_index = d.time_index.get_loc(d.test_start)
        np.testing.assert_array_equal(split.target_index, np.arange(validation_index, test_index - 1))
        self.assertEqual(split.last_archive_row + 2, validation_index - 2)  # target of the newest archive window
        # y_t = t on the synthetic data; the missing hour is not a query
        missing = d.time_index.get_loc(pd.Timestamp(MISSING_ARCHIVE, tz="UTC"))
        targets = self.windows["targets"]
        self.assertEqual(len(targets), len(split.target_index) - 1)
        self.assertNotIn(missing, targets)
        self.assertLessEqual(self.windows["values"].max(), validation_index - 2)

    def crps(self, weights):
        """Mean CRPS per k of the selection for `weights` (share 0: the selected weighting only)."""
        w = self.windows
        d = fs.distances(tf.constant(w["query"]), tf.constant(w["archive"]))
        d_selected = tf.tensordot(d, tf.constant(weights / weights.sum(), tf.float32), axes=1)
        sums = fs.candidate_crps(d_selected, d_selected, tf.constant(0.0), tf.constant(w["values"]),
                                 tf.constant(w["targets"]))
        return dict(zip(fs.KS, sums.numpy() / len(w["targets"])))

    def test_crps_as_a2e_anen(self):
        for weights in (np.ones(3), np.array([0.7, 0.1, 0.2]), np.array([0.0, 0.0, 1.0])):
            crps = self.crps(weights)
            for k in (10, 100, fs.KMAX):
                reference = fs.validation_scores(self.inputs, self.split, self.windows["queries"], weights, k)
                np.testing.assert_allclose(crps[k], reference["CRPS"], rtol=1e-6)  # float32 of a2e.metrics

    def test_chunk_size(self):
        a = fs.forward_selection(self.windows, self.data.variables, chunk_size=1000, log=lambda *_: None)
        b = fs.forward_selection(self.windows, self.data.variables, chunk_size=37, log=lambda *_: None)
        np.testing.assert_allclose(a["weights"], b["weights"])
        self.assertEqual(a["k"], b["k"])
        pd.testing.assert_frame_equal(a["candidates"], b["candidates"], rtol=1e-6)
        for k in fs.KS:
            self.assertAlmostEqual(a["reference"][k], self.crps(np.ones(3))[k], places=6)

    def test_anen_ensemble_weights(self):
        default = anen_ensemble(self.data, "00298")
        ones = anen_ensemble(self.data, "00298", weights=np.ones(3), k=ANEN_K)
        np.testing.assert_array_equal(default.values.numpy(), ones.values.numpy())
        weighted = anen_ensemble(self.data, "00298", weights=[1.0, 0.0, 0.0], k=20)
        self.assertEqual(weighted.values.shape, (len(default.queries), 20))
        self.assertFalse(np.array_equal(weighted.values.numpy(), default.values.numpy()[:, :20]))

    def test_global_k(self):
        from experiments.dwd_ifs import anen_metrics
        d = self.data
        ks = [10, 20, fs.KMAX]
        crps = anen_metrics.validation_crps(d, "00298", ks)
        for k in ks:  # first k members of the KMAX ensemble = AnEn with k analogs
            ensemble = anen_ensemble(d, "00298", k=k, period="validation")
            self.assertAlmostEqual(crps[k], k_scores(ensemble, [k])[k], places=6)
        validation_index = d.time_index.get_loc(d.validation_start)
        test_index = d.time_index.get_loc(d.test_start)
        self.assertGreaterEqual(ensemble.target_index.min(), validation_index)
        self.assertLess(ensemble.target_index.max(), test_index)
        # one k for all stations: lowest mean CRPS, not the k of a single station
        k, mean = global_k({"a": {10: 0.5, 20: 0.4}, "b": {10: 0.3, 20: 0.45}})
        self.assertEqual(k, 10)
        self.assertAlmostEqual(mean[20], 0.425)
        self.assertEqual(global_k({"a": {10: 0.4, 20: 0.4}})[0], 10)
        self.assertIn(ANEN_K, K_GRID)
        self.assertEqual(GLOBAL_K_GRID[:len(K_GRID)], K_GRID)
        self.assertEqual(fs.EQUAL_WEIGHTS_KEY, f"validation_scores_equal_weights_k{ANEN_K}")


class TestSelectGlobalK(unittest.TestCase):

    def test_selection_and_reuse(self):
        from experiments.dwd_ifs import evaluation
        curves = {"00001": {k: abs(k - 500) / 1e4 + 0.5 for k in GLOBAL_K_GRID},
                  "00002": {k: abs(k - 1000) / 1e4 + 0.4 for k in GLOBAL_K_GRID}}
        calls = []

        def validation_crps(station):
            calls.append(station)
            return curves[station]

        original = evaluation.K_SELECTION_DIR
        with tempfile.TemporaryDirectory() as tmp:
            evaluation.K_SELECTION_DIR = Path(tmp)
            try:
                k = evaluation.select_global_k(validation_crps, ["00001", "00002"], "Test_kglobal")
                self.assertIn(k, (500, 750, 1000))                   # lowest mean of the two curves
                table = pd.read_csv(Path(tmp) / "Test_kglobal.csv", index_col=0, dtype={"station_id": str})
                self.assertEqual(sorted(table.index.astype(str).str.zfill(5)), ["00001", "00002"])
                self.assertTrue((table["k"] == k).all())
                self.assertEqual(evaluation.select_global_k(validation_crps, ["00001", "00002"], "Test_kglobal"), k)
                self.assertEqual(calls, ["00001", "00002"])        # second call: both rows reused
            finally:
                evaluation.K_SELECTION_DIR = original


class TestForwardSelection(unittest.TestCase):

    def test_informative_predictor_first(self):
        rng = np.random.default_rng(0)
        archive = rng.normal(size=(1500, 3, 4)).astype(np.float32)
        query = rng.normal(size=(300, 3, 4)).astype(np.float32)

        def value(x):  # observations determined by predictor 2, a little by predictor 0
            return (2.0 * x[:, 1, 2] + 0.3 * x[:, 1, 0] + 0.05 * rng.normal(size=len(x))).astype(np.float32)

        windows = {"query": query, "archive": archive, "values": value(archive), "targets": value(query)}
        result = fs.forward_selection(windows, ["a", "b", "c", "d"], chunk_size=128, log=lambda *_: None)
        steps = result["steps"]
        self.assertEqual(steps[0]["predictor"], "c")
        self.assertEqual(steps[0]["share"], 1.0)
        self.assertAlmostEqual(result["weights"].sum(), 1.0)
        self.assertEqual(result["weights"].argmax(), 2)
        crps = [s["CRPS"] for s in steps]
        self.assertTrue(all(b <= a - fs.MIN_DELTA for a, b in zip(crps, crps[1:])))
        self.assertLess(result["crps"], min(result["reference"].values()))   # equal weights at every k
        self.assertEqual(sorted(result["reference"]), fs.KS)
        # Candidates: every predictor alone and the reference in step 1, remaining predictors x shares later
        candidates = result["candidates"]
        self.assertEqual(len(candidates[candidates.step == 1]), 5 * len(fs.KS))
        if len(steps) > 1:
            self.assertEqual(len(candidates[candidates.step == 2]), 3 * len(fs.SHARES) * len(fs.KS))


if __name__ == "__main__":
    unittest.main()
