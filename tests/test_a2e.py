"""
A2E, CA2E and SA2E ("encode once, query many") against the computation per sample.

Reference: for sample i, the archive x_h = f[i + foresight : i + foresight + lookback] and the query window ending in
row end = i + lookback + time_to_target are encoded on their own with the layers of the model; the archive values
y_h = o[i : i + lookback] and the archive mask archive_valid[i : i + lookback] are aligned with the keys
([seq_len - 1:]), then the cross-attention of the model gives values and weights. Target o[end - foresight].
Synthetic data with missing values; conditions:
- A2E, CA2E (several series per step) and SA2E (forecasts of the location and its neighbours, a gap of a neighbour
  masks the windows over it) give the values, weights and targets of the reference (cosine similarity via the
  pairwise scores, Euclidean distance via the gathered keys, key_stride > 1)
- training steps use only the training rows and usable training samples; the test steps contain every usable test
  sample once; the number of steps per epoch
- normalization statistics from the rows before the validation period
- Api.train, save, load and Api.embed; the history JSON holds the training settings
- SA2E: predictor dropout drops a variable at all locations of the series

Run from the repository root:
    .venv/bin/python -m unittest tests.test_a2e -v
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["MPLBACKEND"] = "Agg"   # Api.train plots the training history: no window that blocks the tests
import json
import math
import tempfile
import unittest
import numpy as np
import tensorflow as tf
import a2e

# Full float32 matmuls on GPUs, so the comparisons hold to 1e-5
tf.config.experimental.enable_tensor_float_32_execution(False)

T_TOTAL = 260
LOOKBACK = 40
SEQ_LEN = 5
N_BLOCKS = 4  # receptive field 1 + 4·(2^1 − 1) = 5 = SEQ_LEN
FORESIGHT = 1
TIME_TO_TARGET = 2
D_VARS = 3
TEST_SIZE = 0.25
BATCH_SIZE = 8


def make_config(model_type="A2E", **kwargs):
    return a2e.io.ModelConfig(
        model_type=model_type,
        similarity_metric=kwargs.pop("similarity_metric", "cosine_similarity"),
        d_model=4,
        n_blocks=N_BLOCKS,
        seq_len=SEQ_LEN,
        lookback=LOOKBACK,
        foresight=FORESIGHT,
        time_to_target=TIME_TO_TARGET,
        d_vars=D_VARS,
        dropout=0.3,
        **kwargs,
    )


def raw_data(n_locations=None, seed=0):
    """Features (time, [locations,] D_VARS) and targets (time, [locations,] 1) with missing values."""
    rng = np.random.default_rng(seed)
    shape = (T_TOTAL,) if n_locations is None else (T_TOTAL, n_locations)
    f = rng.normal(5.0, 2.0, size=shape + (D_VARS,)).astype(np.float32)
    o = (f[..., :1] + rng.normal(0.0, 1.0, size=shape + (1,))).astype(np.float32)
    f[100, ..., 1] = np.nan        # forecast missing
    o[60] = np.nan                 # observation missing
    o[150:153] = np.nan            # gap of 3 hours
    o[230] = np.nan                # observation missing in the test period
    if n_locations is not None:
        f[:, 1:] = np.nan_to_num(f[:, 1:], nan=1.0)
        o[:, 1:] = np.nan_to_num(o[:, 1:], nan=1.0)  # further locations complete
        o[70, 1] = np.nan                            # one gap at location 1
    return f, o


def build(config, f, o, batch_size=BATCH_SIZE):
    factory = a2e.factory.Factory(config)
    pipeline = factory.build_pipeline(f, o, test_size=TEST_SIZE, batch_size=batch_size)
    model = factory.build_model(optimizer=tf.keras.optimizers.Adam(), loss=a2e.loss.SCRPS(), metrics=None)
    return pipeline, model


def reference(model, pipeline, i, loc=None, key_offsets=None):
    """Output (n_keys, 2) and target of sample i at location `loc`, encoded per sample."""
    cfg = pipeline.config
    f = np.asarray(pipeline._f_norm)
    o = np.asarray(pipeline._o_norm)
    valid = pipeline.archive_valid
    if loc is not None:
        f, o, valid = f[:, loc], o[:, loc], valid[:, loc]
    fs, lb, sl = cfg.foresight, cfg.lookback, cfg.seq_len
    end = i + lb + cfg.time_to_target
    location = None if loc is None else tf.constant([loc], tf.int32)
    z_c = model.encoder(f[None, end - sl + 1: end + 1], loc=location, training=False)
    z_h = model.encoder(f[None, i + fs: i + fs + lb], loc=location, training=False)
    y_h = o[None, i: i + lb, 0][:, sl - 1:]
    m_h = valid[None, i: i + lb][:, sl - 1:]
    if key_offsets is not None:
        z_h, y_h, m_h = tf.gather(z_h, key_offsets, axis=1), y_h[:, key_offsets], m_h[:, key_offsets]
    values, weights = model.cross_attention(z_c, z_h, tf.constant(y_h), key_mask=m_h)
    return tf.stack([values, weights], axis=-1)[0].numpy(), float(o[end - fs, 0])


def step(pipeline, sites, i):
    """Step inputs and targets for the samples i (sites, queries per site) of the whole series."""
    return pipeline._create_step(pipeline._x_s, pipeline._y_s, pipeline._m_s, tf.constant(sites, tf.int32),
                                 tf.constant(i, tf.int32))


class ReferenceChecks:
    """Comparison with the reference for models with one series (A2E, SA2E): self.pipeline, self.model."""

    def samples(self):
        """Usable training and test samples, among them samples with masked archive windows."""
        p = self.pipeline
        masked = [i for i in p.train_indices if not p.archive_valid[i + SEQ_LEN - 1: i + LOOKBACK].all()]
        self.assertGreater(len(masked), 0)
        return np.array([p.train_indices[0], masked[0], masked[-1], p.train_indices[-1],
                         p.test_indices[0], p.test_indices[-1]])

    def check_against_reference(self, model, pipeline, key_offsets=None):
        i = self.samples()
        inputs, y_t = step(pipeline, [0], i[None])
        output = model(inputs, training=False).numpy()
        for q, sample in enumerate(i):
            expected, target = reference(model, pipeline, int(sample), key_offsets=key_offsets)
            np.testing.assert_allclose(output[q], expected, atol=1e-5, err_msg=f"sample {sample}")
            self.assertAlmostEqual(float(y_t[q]), target, places=5)
        return output


class TestA2E(ReferenceChecks, unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        tf.keras.utils.set_random_seed(0)
        cls.config = make_config()
        cls.f, cls.o = raw_data()
        cls.pipeline, cls.model = build(cls.config, cls.f, cls.o)

    def test_equals_reference(self):
        output = self.check_against_reference(self.model, self.pipeline)
        self.assertTrue(np.any(output[:, :, 1] == 0.0), "masked archive windows must have the weight 0")
        np.testing.assert_allclose(output[:, :, 1].sum(axis=1), 1.0, rtol=1e-5)

    def test_euclidean_distance(self):
        config = make_config(similarity_metric="euclidean_distance")
        pipeline, model = build(config, self.f, self.o)
        self.check_against_reference(model, pipeline)

    def test_key_stride(self):
        config = make_config(key_stride=3)
        pipeline, model = build(config, self.f, self.o)
        n_keys = LOOKBACK - SEQ_LEN + 1
        offsets = np.arange(n_keys - 1, -1, -3)[::-1]
        np.testing.assert_array_equal(model.key_offsets, offsets)
        self.assertEqual(model.cross_attention.g_zero_init_value, len(offsets))
        output = self.check_against_reference(model, pipeline, key_offsets=offsets)
        self.assertEqual(output.shape[1], len(offsets))

    def test_training_steps(self):
        p = self.pipeline
        self.assertEqual(p.get_train_steps(), math.ceil(len(p.train_indices) / BATCH_SIZE))
        valid_train = set(p.train_indices.tolist())
        for (idx, x_s, y_s, m_s), y_t in p.get_train_data().take(20):
            self.assertEqual(x_s.shape[1], p.train_span)
            self.assertEqual(idx.shape[0], BATCH_SIZE)
            i = idx[:, 2].numpy() - FORESIGHT
            self.assertTrue(set(i.tolist()) <= valid_train, "training sample not usable or not in the training period")
            self.assertTrue(np.isfinite(y_t.numpy()).all())
        # The newest row of the last training sample lies inside the training span
        last = p.num_train_per_location - 1
        self.assertEqual(p.train_span, last + LOOKBACK + TIME_TO_TARGET + 1)

    def test_test_steps(self):
        p = self.pipeline
        seen = []
        for (idx, x_s, y_s, m_s), y_t in p.get_test_data().take(p.get_test_steps()):
            self.assertEqual(x_s.shape[1], T_TOTAL)
            seen.extend((idx[:, 2].numpy() - FORESIGHT).tolist())
        np.testing.assert_array_equal(seen, p.test_indices)
        self.assertTrue(set(seen).isdisjoint(p.train_indices.tolist()))
        self.assertLess(len(p.test_indices), p.num_test_per_location, "the test period has a missing target")

    def test_normalization_rows(self):
        p = self.pipeline
        rows = p.num_train_per_location + LOOKBACK + TIME_TO_TARGET - FORESIGHT
        complete = self.f[:rows][np.isfinite(self.f[:rows]).all(axis=1)]
        np.testing.assert_allclose(np.ravel(self.config.forecast_normalizer_mean), complete.mean(axis=0), rtol=1e-5)
        np.testing.assert_allclose(np.ravel(self.config.forecast_normalizer_variance), complete.var(axis=0),
                                   rtol=1e-4)
        y = self.o[:rows, 0]
        np.testing.assert_allclose(np.ravel(self.config.observation_normalizer_mean), [np.nanmean(y)], rtol=1e-5)
        # Row `rows - 1` holds the target of the last training sample
        end = p.num_train_per_location - 1 + LOOKBACK + TIME_TO_TARGET
        self.assertEqual(end - FORESIGHT, rows - 1)

    def test_probe_and_gradients(self):
        p = self.pipeline
        inputs, y_t = p.get_probe_data(BATCH_SIZE)
        with tf.GradientTape() as tape:
            output = self.model(inputs, training=True)
            loss = self.model.loss(y_t, output)
        self.assertTrue(np.isfinite(loss.numpy()))
        for gradient in tape.gradient(loss, self.model.trainable_variables):
            self.assertTrue(np.isfinite(tf.convert_to_tensor(gradient).numpy()).all())
        monitor = a2e.callbacks.callbacks.TrainingMonitor(inputs, y_t, top_k=5)
        monitor.set_model(self.model)
        for share in monitor.probe():
            self.assertTrue(0.0 <= share <= 1.0)

    def test_train_save_load_embed(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_path = os.path.join(tmp, "a2e.keras")
            api = a2e.io.Api(make_config(seed=1))
            model, history = api.train(
                forecasts=self.f, observations=self.o, save_path=save_path, epochs=2, batch_size=BATCH_SIZE,
                test_size=TEST_SIZE, optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3), loss=a2e.loss.SCRPS(),
                metrics=[a2e.metrics.keras.CRPSMetric(), a2e.metrics.keras.ESSMetric()],
                compile_options={"jit_compile": False})
            self.assertEqual(len(history.history["loss"]), 2)
            record = json.loads(open(a2e.io.Api.history_path(save_path)).read())
            self.assertEqual(record["training"]["batch_size"], BATCH_SIZE)
            self.assertEqual(record["training"]["validation_samples"], len(self.pipeline.test_indices))
            loaded = tf.keras.models.load_model(save_path, compile=False)
            inputs, _ = step(self.pipeline, [0], self.samples()[None])
            np.testing.assert_allclose(loaded(inputs, training=False).numpy(), model(inputs, training=False).numpy(),
                                       atol=1e-6)
            embeddings = api.embed(self.f, verbose=False)
            self.assertEqual(embeddings.shape, (T_TOTAL - SEQ_LEN + 1, 4))
            self.assertTrue(np.isfinite(embeddings.numpy()).all())


class TestTemperature(unittest.TestCase):
    """Parametrizations of the temperature g (ModelConfig.g_param): start value, positivity, weight decay."""

    def test_start_value(self):
        n_keys = LOOKBACK - SEQ_LEN + 1
        g_0 = math.log2(n_keys ** 2 - n_keys)
        for g_param in ("g", "tau", "log_tau"):
            model = a2e.factory.Factory(make_config(g_param=g_param)).build_model(None, None, None)
            self.assertAlmostEqual(float(model.cross_attention.g), g_0, places=4, msg=g_param)

    def test_log_tau_trains_without_weight_decay(self):
        f, o = raw_data()
        api = a2e.io.Api(make_config(g_param="log_tau", seed=1))
        model, history = api.train(
            forecasts=f, observations=o, epochs=2, batch_size=BATCH_SIZE, test_size=TEST_SIZE,
            optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-2, weight_decay=0.5), loss=a2e.loss.SCRPS(),
            compile_options={"jit_compile": False})
        attention = model.cross_attention
        self.assertFalse(model.optimizer._use_weight_decay(attention.g_weight))
        self.assertTrue(model.optimizer._use_weight_decay(model.encoder.trainable_weights[0]))
        g = history.history["g"]
        self.assertNotAlmostEqual(g[0], g[-1] if len(g) > 1 else float(attention.g_zero), places=3)
        self.assertGreater(float(attention.g), 0.0)
        self.assertAlmostEqual(float(attention.g), math.exp(-float(attention.g_weight)), places=4)


class TestCA2E(unittest.TestCase):
    n_locations = 3

    @classmethod
    def setUpClass(cls):
        tf.keras.utils.set_random_seed(0)
        cls.config = make_config("CA2E", max_locations=cls.n_locations, sites_per_step=2)
        cls.f, cls.o = raw_data(cls.n_locations)
        cls.pipeline, cls.model = build(cls.config, cls.f, cls.o)

    def test_equals_reference(self):
        p = self.pipeline
        sites = [2, 0]
        i = np.array([[p.train_indices_per_series[s][0], p.train_indices_per_series[s][-1],
                       p.test_indices_per_series[s][0], p.test_indices_per_series[s][-1]] for s in sites])
        inputs, y_t = step(p, sites, i)
        np.testing.assert_array_equal(inputs[4].numpy(), sites)
        output = self.model(inputs, training=False).numpy()
        for q, (loc, sample) in enumerate((loc, sample) for loc, row in zip(sites, i) for sample in row):
            expected, target = reference(self.model, p, int(sample), loc=loc)
            np.testing.assert_allclose(output[q], expected, atol=1e-5, err_msg=f"location {loc}, sample {sample}")
            self.assertAlmostEqual(float(y_t[q]), target, places=5)

    def test_samples_per_location(self):
        p = self.pipeline
        self.assertEqual(np.shape(self.config.forecast_normalizer_mean), (1, 1, D_VARS))
        n = p.num_samples_per_location
        self.assertLess(len(p.train_indices_per_series[0]) + len(p.test_indices_per_series[0]), n, "gaps")
        self.assertEqual(len(p.train_indices_per_series[2]) + len(p.test_indices_per_series[2]), n, "complete")
        self.assertEqual(p.get_train_steps(), math.ceil(len(p.train_indices) / BATCH_SIZE))
        for (idx, x_s, y_s, m_s, loc), _ in p.get_train_data().take(10):
            self.assertEqual(x_s.shape[0], 2)
            self.assertEqual(len(set(loc.numpy().tolist())), 2, "two different locations per step")
            np.testing.assert_array_equal(idx[:, 0].numpy(), np.repeat([0, 1], BATCH_SIZE // 2))
            for site, sample in zip(idx[:, 0].numpy(), idx[:, 2].numpy() - FORESIGHT):
                self.assertIn(sample, p.train_indices_per_series[int(loc[site])])
        seen = {s: [] for s in range(self.n_locations)}
        for (idx, x_s, y_s, m_s, loc), _ in p.get_test_data().take(p.get_test_steps()):
            seen[int(loc[0])].extend((idx[:, 2].numpy() - FORESIGHT).tolist())
        for s in range(self.n_locations):
            np.testing.assert_array_equal(seen[s], p.test_indices_per_series[s])

    def test_batch_multiple_of_sites(self):
        with self.assertRaises(ValueError):
            build(make_config("CA2E", max_locations=self.n_locations, sites_per_step=3), self.f, self.o, batch_size=8)

    def test_embed_with_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ca2e.keras")
            self.model.save(path)
            api = a2e.io.Api(self.config)
            api.model = tf.keras.models.load_model(path, compile=False)
        f = np.nan_to_num(self.f[:, 1])
        embeddings = api.embed(f, verbose=False, location=1)
        normalized = (f - np.ravel(self.config.forecast_normalizer_mean)) / np.sqrt(
            np.ravel(self.config.forecast_normalizer_variance))
        direct = self.model.encoder(normalized[None].astype(np.float32), loc=tf.constant([1]), training=False)[0]
        np.testing.assert_allclose(embeddings.numpy(), direct.numpy(), atol=1e-4)



class TestSA2E(ReferenceChecks, unittest.TestCase):
    d_loc = 3
    neighbour_gap = 180  # row with a missing forecast of neighbour 2 (training period)

    @classmethod
    def make_config(cls, **kwargs):
        return make_config("SA2E", d_loc=cls.d_loc, locations_kernel_size=3, **kwargs)

    @classmethod
    def setUpClass(cls):
        tf.keras.utils.set_random_seed(0)
        cls.config = cls.make_config()
        f, o = raw_data(cls.d_loc)
        f[cls.neighbour_gap, 2, 0] = np.nan
        cls.f, cls.o = f, o[:, 0]  # forecasts of the location (first) and its neighbours, values of the location
        cls.pipeline, cls.model = build(cls.config, cls.f, cls.o)

    def test_equals_reference(self):
        p = self.pipeline
        self.assertFalse(p.archive_valid[self.neighbour_gap - FORESIGHT], "a gap of a neighbour masks the window")
        output = self.check_against_reference(self.model, p)
        self.assertTrue(np.any(output[:, :, 1] == 0.0), "masked archive windows must have the weight 0")
        np.testing.assert_allclose(output[:, :, 1].sum(axis=1), 1.0, rtol=1e-5)

    def test_euclidean_distance_key_stride(self):
        pipeline, model = build(self.make_config(similarity_metric="euclidean_distance", key_stride=3), self.f, self.o)
        offsets = np.arange(LOOKBACK - SEQ_LEN, -1, -3)[::-1]
        np.testing.assert_array_equal(model.key_offsets, offsets)
        self.check_against_reference(model, pipeline, key_offsets=offsets)

    def test_steps(self):
        p = self.pipeline
        self.assertEqual(np.shape(self.config.forecast_normalizer_mean), (1, 1, D_VARS))
        self.assertEqual(p.get_train_steps(), math.ceil(len(p.train_indices) / BATCH_SIZE))
        for (idx, x_s, y_s, m_s), y_t in p.get_train_data().take(10):
            self.assertEqual(tuple(x_s.shape), (1, p.train_span, self.d_loc, D_VARS))
            self.assertTrue(set((idx[:, 2].numpy() - FORESIGHT).tolist()) <= set(p.train_indices.tolist()))
        seen = []
        for (idx, x_s, y_s, m_s), y_t in p.get_test_data().take(p.get_test_steps()):
            self.assertEqual(tuple(x_s.shape), (1, T_TOTAL, self.d_loc, D_VARS))
            seen.extend((idx[:, 2].numpy() - FORESIGHT).tolist())
        np.testing.assert_array_equal(seen, p.test_indices)

    def test_predictor_dropout(self):
        rate = 0.4
        model = a2e.factory.Factory(self.make_config(predictor_dropout=rate)).build_model(None, None, None)
        x_s = tf.ones((64, 12, self.d_loc, D_VARS))
        series = tf.constant(np.repeat(np.arange(64), 2), tf.int32)
        x_c = tf.ones((len(series), SEQ_LEN, self.d_loc, D_VARS))
        y_s, y_c = (x.numpy() for x in model._perturb_inputs(x_s, x_c, series))
        # whole variables over the rows and the locations of a series, shared by its queries
        np.testing.assert_array_equal(y_s, np.broadcast_to(y_s[:, :1, :1], y_s.shape))
        np.testing.assert_array_equal(y_c, np.broadcast_to(y_s[series.numpy(), :1, :1], y_c.shape))
        self.assertAlmostEqual(float(np.mean(y_s == 0)), rate, delta=0.1)

    def test_train_save_load_embed(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_path = os.path.join(tmp, "sa2e.keras")
            api = a2e.io.Api(self.make_config(seed=1))
            model, history = api.train(
                forecasts=self.f, observations=self.o, save_path=save_path, epochs=2, batch_size=BATCH_SIZE,
                test_size=TEST_SIZE, optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3), loss=a2e.loss.SCRPS(),
                metrics=[a2e.metrics.keras.CRPSMetric(), a2e.metrics.keras.ESSMetric()],
                compile_options={"jit_compile": False})
            self.assertEqual(len(history.history["loss"]), 2)
            loaded = tf.keras.models.load_model(save_path, compile=False)
            self.assertIsInstance(loaded, a2e.model.SA2E)
            self.assertEqual((loaded.d_loc, loaded.locations_kernel_size), (self.d_loc, 3))
            inputs, _ = step(self.pipeline, [0], self.samples()[None])
            np.testing.assert_allclose(loaded(inputs, training=False).numpy(), model(inputs, training=False).numpy(),
                                       atol=1e-6)
            f = np.nan_to_num(self.f)
            embeddings = api.embed(f, verbose=False)
            normalized = (f - np.ravel(api.config.forecast_normalizer_mean)) / np.sqrt(
                np.ravel(api.config.forecast_normalizer_variance))
            direct = model.encoder(normalized[None].astype(np.float32), training=False)[0]
            np.testing.assert_allclose(embeddings.numpy(), direct.numpy(), atol=1e-4)
            self.assertEqual(embeddings.shape, (T_TOTAL - SEQ_LEN + 1, 4))


if __name__ == "__main__":
    unittest.main()
