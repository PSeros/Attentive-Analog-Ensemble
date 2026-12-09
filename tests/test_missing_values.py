"""
Missing values (NaN) in forecasts and observations.

Synthetic data with gaps; the masks are compared with a direct computation:
- a window is valid if the window_length(config) rows up to its last row have no missing value
- a sample is used if its query window is valid, its target is observed and one archive window is usable
- the normalization statistics come from the complete rows before the validation period
- masked archive windows get the attention weight 0, the outputs, loss and gradients stay finite
- evaluation_split marks the usable queries and archive windows, AnEn never selects incomplete analogs; the AnEn
  dissimilarity equals the formula computed directly
- rolling archive: each query uses the windows known at its issue time (rolling_archive, Api.retrieve with
  n_usable, AnEn with the fourth input); the first query has the static archive

Run from the repository root:
    .venv/bin/python -m unittest tests.test_missing_values -v
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import math
import unittest
from types import SimpleNamespace
import numpy as np
import tensorflow as tf
import a2e

T_TOTAL = 220
LOOKBACK = 40
SEQ_LEN = 5
N_BLOCKS = 4  # receptive field 1 + 4·(2^1 − 1) = 5 = SEQ_LEN
FORESIGHT = 1
TIME_TO_TARGET = 2
IDX = FORESIGHT + TIME_TO_TARGET


def make_config(model_type="A2E", **kwargs):
    return a2e.io.ModelConfig(
        model_type=model_type,
        similarity_metric="cosine_similarity",
        d_model=4,
        n_blocks=N_BLOCKS,
        seq_len=SEQ_LEN,
        lookback=LOOKBACK,
        foresight=FORESIGHT,
        time_to_target=TIME_TO_TARGET,
        d_vars=2,
        **kwargs,
    )


def raw_data_with_gaps(seed=0):
    """Random forecasts and observations (time, 1) with missing values at fixed times."""
    rng = np.random.default_rng(seed)
    x = rng.normal(5.0, 2.0, size=(T_TOTAL, 1)).astype(np.float32)
    y = x + rng.normal(0.0, 1.0, size=(T_TOTAL, 1)).astype(np.float32)
    x[100] = np.nan            # forecast missing
    y[60] = np.nan             # observation missing
    y[150:153] = np.nan        # gap of 3 hours
    y[190] = np.nan            # observation missing in the test period of the pipelines
    return x, y


def window_ok(features, r, length):
    """Direct check: rows max(0, r - length + 1) ... r of `features` have no missing value."""
    return bool(np.isfinite(features[max(0, r - length + 1): r + 1]).all())


class TestMaskFunctions(unittest.TestCase):

    def test_finite_rows(self):
        x = np.ones((4, 3, 2))
        x[1, 2, 0] = np.nan
        np.testing.assert_array_equal(a2e.io.finite_rows(x), [True, False, True, True])
        self.assertTrue(a2e.io.finite_rows(x, n_leading=2)[1, :2].all())
        self.assertFalse(a2e.io.finite_rows(x, n_leading=2)[1, 2])

    def test_valid_windows(self):
        rows = np.array([True, True, False, True, True, True])
        np.testing.assert_array_equal(a2e.io.valid_windows(rows, 3), [True, True, False, False, False, True])
        both = np.stack([rows, np.ones_like(rows)], axis=1)
        np.testing.assert_array_equal(a2e.io.valid_windows(both, 3)[:, 1], np.ones(6, dtype=bool))
        np.testing.assert_array_equal(a2e.io.valid_windows(rows, 10), np.array([True, True, False, False, False, False]))

    def test_window_length(self):
        self.assertEqual(a2e.io.window_length(make_config()), SEQ_LEN)
        config = make_config()
        config.n_blocks = 1  # receptive field 1 + 1·(2^3 − 1) = 8 > seq_len
        self.assertEqual(a2e.io.window_length(config), 8)
        config.model_type = "MiniA2E"
        self.assertEqual(a2e.io.window_length(config), SEQ_LEN)
        self.assertEqual(a2e.io.window_length(SimpleNamespace(seq_len=3)), 3)
        paper = make_config()
        paper.seq_len, paper.n_blocks = 76, 5
        self.assertEqual(a2e.io.window_length(paper), 76)


class TestPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.config = make_config()
        x, y = raw_data_with_gaps()
        cls.features, cls.targets = a2e.io.build_features(x, y, cls.config)
        cls.f = np.asarray(cls.features)
        cls.y = np.asarray(cls.targets)[:, 0]
        cls.pipeline = a2e.pipeline.A2EPipeline(cls.features, cls.targets, cls.config, test_size=0.3, batch_size=4)
        cls.length = a2e.io.window_length(cls.config)

    def expected_archive_mask(self, i):
        return np.array([window_ok(self.f, i + FORESIGHT + p, self.length) and np.isfinite(self.y[i + p])
                         for p in range(LOOKBACK)])

    def expected_usable(self, i):
        end = i + LOOKBACK + TIME_TO_TARGET
        query = window_ok(self.f, end, self.length) and np.isfinite(self.y[end - FORESIGHT])
        return query and self.expected_archive_mask(i)[SEQ_LEN - 1:].any()

    def test_used_samples(self):
        p = self.pipeline
        expected = np.array([self.expected_usable(i) for i in range(p.num_samples)])
        self.assertFalse(expected[:p.train_size].all(), "the test data must exclude training samples")
        self.assertFalse(expected[p.train_size:].all(), "the test data must exclude test samples")
        np.testing.assert_array_equal(p.train_indices, np.flatnonzero(expected[:p.train_size]))
        np.testing.assert_array_equal(p.test_indices, p.train_size + np.flatnonzero(expected[p.train_size:]))
        self.assertEqual(p.get_train_steps(), math.ceil(len(p.train_indices) / p.batch_size))

    def test_samples_and_masks(self):
        """Archive mask and values of the series: the window ending in row r carries row r - foresight."""
        p = self.pipeline
        x_s, y_s, m_s = (np.asarray(v)[0] for v in (p._x_s, p._y_s, p._m_s))
        for value in (x_s, y_s):
            self.assertTrue(np.isfinite(value).all(), "placeholders must be finite")
        n_masked = 0
        for i in np.concatenate([p.train_indices, p.test_indices]):
            m_h = m_s[i + FORESIGHT: i + FORESIGHT + LOOKBACK]
            np.testing.assert_array_equal(m_h, self.expected_archive_mask(i))
            n_masked += int(not np.all(m_h))
        self.assertGreater(n_masked, 0, "the test data must mask archive windows")

    def test_normalizer_on_complete_rows(self):
        """Statistics from the rows before the validation period (up to the target of the last training sample)."""
        rows = self.pipeline.train_size + LOOKBACK + TIME_TO_TARGET - FORESIGHT
        f = self.f[:rows]
        f = f[np.isfinite(f).all(axis=1)]
        self.assertEqual(np.shape(self.config.forecast_normalizer_mean), (1, 2), "same shape as without gaps")
        np.testing.assert_allclose(np.ravel(self.config.forecast_normalizer_mean), f.mean(axis=0), rtol=1e-5)
        np.testing.assert_allclose(np.ravel(self.config.forecast_normalizer_variance), f.var(axis=0), rtol=1e-4)
        y = self.y[:rows]
        np.testing.assert_allclose(np.ravel(self.config.observation_normalizer_mean), [y[np.isfinite(y)].mean()],
                                   rtol=1e-5)

    def test_model_with_masked_archive(self):
        """Weights 0 for masked windows; finite outputs, loss and gradients; probe of the TrainingMonitor."""
        p = self.pipeline
        indices = np.concatenate([p.train_indices, p.test_indices])
        masked = [i for i in indices if not self.expected_archive_mask(i)[SEQ_LEN - 1:].all()]
        inputs, y_t = p._create_step(p._x_s, p._y_s, p._m_s, tf.constant([0]), tf.constant([masked]))
        model = a2e.factory.Factory(self.config).build_model(
            optimizer=tf.keras.optimizers.Adam(), loss=a2e.loss.SCRPS(), metrics=None)

        with tf.GradientTape() as tape:
            output = model(inputs, training=True)
            loss = model.loss(y_t, output)
        weights = output[:, :, 1].numpy()
        keys_valid = np.stack([self.expected_archive_mask(i)[SEQ_LEN - 1:] for i in masked])
        self.assertTrue(np.all(weights[~keys_valid] == 0.0), "masked archive windows must have the weight 0")
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=1e-5)
        self.assertTrue(np.isfinite(output.numpy()).all())
        self.assertTrue(np.isfinite(loss.numpy()))
        gradients = [g for g in tape.gradient(loss, model.trainable_variables) if g is not None]
        self.assertGreater(len(gradients), 0)
        for gradient in gradients:
            self.assertTrue(np.isfinite(tf.convert_to_tensor(gradient).numpy()).all())

        monitor = a2e.callbacks.callbacks.TrainingMonitor(inputs, y_t, top_k=5)
        monitor.set_model(model)
        for share in monitor.probe():
            self.assertTrue(0.0 <= share <= 1.0)

    def test_fit_save_load_embed(self):
        """Keras fit with the archive mask as input; the saved model embeds data with gaps (placeholders)."""
        import tempfile
        p = self.pipeline
        model = a2e.factory.Factory(self.config).build_model(
            optimizer=tf.keras.optimizers.Adam(), loss=a2e.loss.SCRPS(),
            metrics=[a2e.metrics.keras.CRPSMetric(), a2e.metrics.keras.ESSMetric()])
        history = model.fit(p.get_train_data(), steps_per_epoch=3, validation_data=p.get_test_data(),
                            validation_steps=2, epochs=1, verbose=0)
        for values in history.history.values():
            self.assertTrue(np.isfinite(values).all())
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.keras")
            model.save(path)
            api = a2e.io.Api(self.config)
            api.model = tf.keras.models.load_model(path, compile=False)
        embeddings = api.embed(self.features, verbose=False)
        self.assertEqual(embeddings.shape[0], len(self.f) - SEQ_LEN + 1)
        self.assertTrue(np.isfinite(embeddings.numpy()).all())

    def test_inf_rejected(self):
        features = np.array(self.features)
        features[10, 0] = np.inf
        with self.assertRaises(tf.errors.InvalidArgumentError):
            a2e.pipeline.A2EPipeline(features, self.targets, make_config(), test_size=0.3, batch_size=4)


class TestLocationPipelines(unittest.TestCase):

    def test_ca2e_mask_per_location(self):
        n_locations = 2
        config = make_config("CA2E", max_locations=n_locations)
        x, y = raw_data_with_gaps()
        x2, y2 = raw_data_with_gaps(seed=1)
        x2[:] = np.nan_to_num(x2, nan=1.0)
        y2[:] = np.nan_to_num(y2, nan=1.0)  # second location complete
        features, targets = a2e.io.build_features(np.stack([x, x2], 1), np.stack([y, y2], 1), config)
        pipeline = a2e.pipeline.CA2EPipeline(features, targets, config, test_size=0.3, batch_size=4)
        self.assertEqual(np.shape(config.forecast_normalizer_mean), (1, 1, 2), "same shape as without gaps")
        n = pipeline.num_samples_per_location
        used = [len(pipeline.train_indices_per_series[s]) + len(pipeline.test_indices_per_series[s]) for s in (0, 1)]
        self.assertEqual(used[1], n, "location 1 has no gaps")
        self.assertLess(used[0], n, "location 0 has gaps")
        (_, _, _, m_s, loc), _ = pipeline._create_step(pipeline._x_s, pipeline._y_s, pipeline._m_s,
                                                      tf.constant([1]), tf.constant([[110]]))
        self.assertEqual(int(loc[0]), 1)
        self.assertTrue(np.all(m_s.numpy()[0, 110 + FORESIGHT: 110 + FORESIGHT + LOOKBACK]))

    def test_sa2e_row_needs_all_locations(self):
        d_loc = 2
        config = make_config("SA2E", d_loc=d_loc)
        x, y = raw_data_with_gaps()
        x_target = np.nan_to_num(x, nan=1.0)
        y_target = np.nan_to_num(y, nan=1.0)  # target location complete, gaps only at the neighbour
        features, targets = a2e.io.build_features(np.stack([x_target, x], 1), np.stack([y_target, y], 1), config,
                                                  target_location=0)
        pipeline = a2e.pipeline.SA2EPipeline(features, targets, config, test_size=0.3, batch_size=4)
        self.assertLess(len(pipeline.train_indices) + len(pipeline.test_indices), pipeline.num_samples,
                        "gaps of a neighbour make the rows incomplete")


class TestCrossAttention(unittest.TestCase):

    def test_masked_keys(self):
        n_keys = 12
        layer = a2e.layer.CrossAttention("cosine_similarity", g_zero_init=n_keys)
        rng = np.random.default_rng(0)
        query = tf.constant(rng.normal(size=(2, 1, 4)), tf.float32)
        keys = tf.constant(rng.normal(size=(2, n_keys, 4)), tf.float32)
        values = tf.constant(np.tile(np.arange(n_keys, dtype=np.float32), (2, 1)))
        mask = np.ones((2, n_keys), dtype=bool)
        mask[0, :5] = False
        mask[1, ::2] = False

        _, weights = layer(query, keys, values, key_mask=mask)
        self.assertTrue(np.all(weights.numpy()[~mask] == 0.0))
        np.testing.assert_allclose(weights.numpy().sum(axis=1), 1.0, rtol=1e-6)

        members, weights = layer(query, keys, values, k=4, key_mask=mask)
        for row in range(2):
            self.assertTrue(np.all(mask[row, members.numpy()[row].astype(int)]), "top-k contains a masked window")

        _, plain = layer(query, keys, values)
        _, all_true = layer(query, keys, values, key_mask=np.ones((2, n_keys), dtype=bool))
        np.testing.assert_array_equal(plain.numpy(), all_true.numpy())


class TestEvaluation(unittest.TestCase):

    def setUp(self):
        self.config = make_config()
        x, y = raw_data_with_gaps()
        x[200] = np.nan  # forecast missing in the evaluation period
        y[205] = np.nan  # target missing in the evaluation period
        self.features, self.targets = a2e.io.build_features(x, y, self.config)
        self.f = np.asarray(self.features)
        self.y = np.asarray(self.targets)[:, 0]

    def usable(self, r, length):
        return window_ok(self.f, r, length) and np.isfinite(self.y[r - FORESIGHT])

    def test_split_masks(self):
        test_size = 30
        split = a2e.io.evaluation_split(self.features, self.targets, self.config, test_size)
        length = a2e.io.window_length(self.config)
        queries = np.arange(split.first_query_row, split.first_query_row + test_size)
        archive = np.arange(split.last_archive_row - len(split.archive_valid) + 1, split.last_archive_row + 1)
        np.testing.assert_array_equal(split.query_valid, [self.usable(r, length) for r in queries])
        np.testing.assert_array_equal(split.archive_valid, [self.usable(r, length) for r in archive])
        self.assertFalse(split.query_valid.all())
        self.assertFalse(split.archive_valid.all())

    def test_anen_skips_incomplete_analogs(self):
        """Targets carry their row index: every analog value identifies the centre row of its window."""
        settings = SimpleNamespace(seq_len=3, foresight=1, time_to_target=2, d_vars=2)
        rows = np.arange(len(self.y), dtype=np.float32)
        targets = np.where(np.isfinite(self.y), rows, np.nan)[:, None]
        split = a2e.io.evaluation_split(self.features, targets, settings, test_size=30)
        inputs = a2e.io.anen_inputs(self.features, targets, split, temporal_window=1)
        model = a2e.model.AnEn(n_analogs=20, temporal_window=1)
        model.build(tuple(x.shape for x in inputs))
        values = model(inputs).numpy()[split.query_valid]
        self.assertTrue(np.isfinite(values).all())
        for centre in values.astype(int).ravel():
            self.assertTrue(np.isfinite(self.f[centre - 1: centre + 2]).all(), f"analog at row {centre} incomplete")
        archive = np.asarray(inputs[1])
        np.testing.assert_allclose(model.feature_stds.numpy(), np.nanstd(archive, axis=0), rtol=1e-5)

    def test_anen_dissimilarity(self):
        """The dissimilarity of AnEn equals the formula of Delle Monache et al. (2013), computed directly."""
        rng = np.random.default_rng(3)
        current = rng.normal(size=(7, 3, 4)).astype(np.float32)
        historical = rng.normal(size=(11, 3, 4)).astype(np.float32)
        model = a2e.model.AnEn(n_analogs=2, temporal_window=1)
        model.build(((10, 4), (20, 4), (20, 1)))
        weights, stds = np.array([1.0, 0.5, 2.0, 0.0]), np.array([1.0, 2.0, 0.5, 1.5])
        model.feature_weights.assign(weights)
        model.feature_stds.assign(stds)
        expected = ((weights / stds) * np.sqrt(((current[:, None] - historical[None]) ** 2).sum(axis=2))).sum(axis=-1)
        np.testing.assert_allclose(model.compute_dissimilarity_matrix(current, historical).numpy(), expected,
                                   rtol=1e-5)

    def test_rolling_archive(self):
        test_size = 30
        split = a2e.io.evaluation_split(self.features, self.targets, self.config, test_size)
        rolling = a2e.io.rolling_archive(self.features, self.targets, self.config, split)
        n_static = len(split.archive_valid)
        # First query: the static archive
        self.assertEqual(rolling.archive.start, split.archive.start)
        self.assertEqual(rolling.last_archive_row[0], split.last_archive_row)
        np.testing.assert_array_equal(rolling.archive_valid[:n_static], split.archive_valid)
        np.testing.assert_array_equal(np.asarray(rolling.y_h)[:n_static], np.asarray(split.y_h))
        # Archive rows, values and validity
        rows = np.arange(rolling.first_archive_row, rolling.last_archive_row[-1] + 1)
        self.assertEqual(rolling.archive.stop - rolling.archive.start, len(rows))
        np.testing.assert_array_equal(np.asarray(rolling.y_h), self.y[rows - FORESIGHT])
        length = a2e.io.window_length(self.config)
        np.testing.assert_array_equal(rolling.archive_valid, [self.usable(r, length) for r in rows])
        # Query q (window ending in row r_q, issue time r_q): newest archive window r_q - max(time_to_target, 1)
        counts = rolling.usable_counts()
        for q in range(test_size):
            r_q = split.first_query_row + q
            last = rolling.last_archive_row[q]
            self.assertEqual(last, r_q - max(TIME_TO_TARGET, 1))
            self.assertLessEqual(last + TIME_TO_TARGET, r_q, "value of an archive window after the issue time")
            self.assertEqual(counts[q], rolling.archive_valid[:last - rolling.first_archive_row + 1].sum())
        self.assertEqual(counts[0], split.archive_valid.sum())

    def test_retrieve_rolling(self):
        api = a2e.io.Api(self.config)
        api.model = a2e.factory.Factory(self.config).build_model(None, None, None)
        rng = np.random.default_rng(1)
        query = tf.constant(rng.normal(size=(6, 4)), tf.float32)
        archive = tf.constant(rng.normal(size=(40, 4)), tf.float32)
        y_h = tf.constant(rng.normal(size=(40,)), tf.float32)
        counts = np.array([40, 10, 25, 33, 40, 12])
        for k in (False, 5):
            values, weights = api.retrieve(query, archive, y_h, k=k, batch_size=4, n_usable=counts)
            full_values, full_weights = api.retrieve(query, archive, y_h, k=k, batch_size=4)
            for i, n in enumerate(counts):
                ref_values, ref_weights = api.retrieve(query[i:i + 1], archive[:n], y_h[:n], k=k)
                if k:
                    np.testing.assert_allclose(values[i].numpy(), ref_values[0].numpy(), rtol=1e-6)
                    np.testing.assert_allclose(weights[i].numpy(), ref_weights[0].numpy(), rtol=1e-5, atol=1e-7)
                else:
                    np.testing.assert_allclose(weights[i, :n].numpy(), ref_weights[0].numpy(), rtol=1e-5, atol=1e-7)
                    np.testing.assert_array_equal(weights[i, n:].numpy(), 0.0)
                if n == 40:
                    np.testing.assert_allclose(weights[i].numpy(), full_weights[i].numpy(), rtol=1e-6)

    def test_anen_rolling_archive(self):
        """Targets carry their row index: the analogs of each query lie in its rolling archive."""
        settings = SimpleNamespace(seq_len=3, foresight=1, time_to_target=2, d_vars=2)
        rows = np.arange(len(self.y), dtype=np.float32)
        targets = np.where(np.isfinite(self.y), rows, np.nan)[:, None]
        test_size = 30
        split = a2e.io.evaluation_split(self.features, targets, settings, test_size=test_size)
        static = a2e.io.anen_inputs(self.features, targets, split, temporal_window=1)
        rolling = a2e.io.anen_inputs(self.features, targets, split, temporal_window=1, rolling=True)
        # First query: the historical windows of the static archive
        self.assertEqual(int(rolling[3][0]), len(static[1]) - 2)
        model = a2e.model.AnEn(n_analogs=20, temporal_window=1)
        model.build(tuple(np.shape(x) for x in static))
        static_values = model(static).numpy()
        static_stds = model.feature_stds.numpy()
        values = model(rolling).numpy()
        np.testing.assert_allclose(model.feature_stds.numpy(), static_stds, rtol=1e-6)
        valid = split.query_valid
        self.assertTrue(valid[0])
        np.testing.assert_array_equal(values[0], static_values[0])
        last_rows = split.last_archive_row + np.arange(test_size)
        for q in np.flatnonzero(valid):
            # The window with centre row c ends in row c + 1 and must lie in the archive of query q
            self.assertTrue((values[q].astype(int) + 1 <= last_rows[q]).all(), f"query {q}")
        self.assertFalse(np.array_equal(values[valid], static_values[valid]), "no analog from the evaluation period")


if __name__ == "__main__":
    unittest.main()
