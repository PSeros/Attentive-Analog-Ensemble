"""
Regularization of the A2E and CA2E training steps (ModelConfig.input_noise, predictor_dropout, key_dropout) and the
search "regularization" of experiments/dwd_ifs/hparam_search.py. Conditions:
- with all three at 0 the model has no random state of its own: same variables as before, configs and saved models
  without the fields load as before
- inference (training=False) is unchanged: a regularized model with the weights of a plain one gives its output
- key_dropout masks about the given share of the usable archive windows of every query, masked windows get the
  weight 0, the weights still sum to 1; unusable windows stay masked
- predictor_dropout drops whole variables, one mask per series shared by its queries, scaled by 1 / (1 - p)
- input_noise has the given standard deviation and is drawn independently for the series and the query windows
- Api.train with all three (XLA as on the GPU), save and load keep the settings and the output; the history JSON
  holds the weight decay of the optimizer; CA2E takes the settings through the factory
- the grids of the search are valid and contain the reference; the key "seed" sets the seed of the model config
  (default settings.SEED); the table over the seeds compares the settings averaged over their seeds
- search "sa2e_neighbours" (SA2E): valid grids, the reference without neighbours, the location axis of the station in
  the model config; spatial keys only for SA2E, even kernels rejected

Run from the repository root:
    .venv/bin/python -m unittest tests.test_regularization -v
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["MPLBACKEND"] = "Agg"   # Api.train plots the training history: no window that blocks the tests
import json
import tempfile
import unittest
import numpy as np
import tensorflow as tf
import a2e
from tests.test_a2e import BATCH_SIZE, TEST_SIZE, make_config, raw_data, build, step

tf.config.experimental.enable_tensor_float_32_execution(False)

REGULARIZATION = dict(input_noise=0.1, predictor_dropout=0.3, key_dropout=0.5)


def regularized_copy(model, pipeline, dropout=None, **kwargs):
    """Model of the same configuration with the regularization `kwargs` (and `dropout`) and the weights of `model`."""
    config = make_config(**kwargs)
    if dropout is not None:
        config.dropout = dropout
    copy = a2e.factory.Factory(config).build_model(optimizer=tf.keras.optimizers.Adam(), loss=a2e.loss.SCRPS(),
                                                   metrics=None)
    copy.set_weights(model.get_weights())
    return copy


class TestRegularization(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        tf.keras.utils.set_random_seed(0)
        cls.f, cls.o = raw_data()
        cls.pipeline, cls.model = build(make_config(), cls.f, cls.o)
        p = cls.pipeline
        cls.i = np.array(p.train_indices[:BATCH_SIZE])
        cls.inputs, cls.y_t = step(p, [0], cls.i[None])

    def test_off_by_default(self):
        self.assertIsNone(self.model._regularization_seed)
        regularized = regularized_copy(self.model, self.pipeline, **REGULARIZATION)
        self.assertIsNotNone(regularized._regularization_seed)
        self.assertEqual([w.shape for w in regularized.weights], [w.shape for w in self.model.weights])
        # configs and model configs written before the fields existed
        config = self.model.get_config()
        for key in REGULARIZATION:
            self.assertEqual(config.pop(key), 0.0)
        self.assertIsNone(type(self.model).from_config(config)._regularization_seed)
        old = {k: v for k, v in make_config().to_dict().items() if k not in REGULARIZATION}
        self.assertEqual(a2e.io.ModelConfig.from_dict(old).key_dropout, 0)

    def test_inference_unchanged(self):
        regularized = regularized_copy(self.model, self.pipeline, **REGULARIZATION)
        np.testing.assert_allclose(regularized(self.inputs, training=False).numpy(),
                                   self.model(self.inputs, training=False).numpy(), atol=1e-6)
        s, _, m = self.model.attention_logits(self.inputs)
        s_r, _, m_r = regularized.attention_logits(self.inputs)
        np.testing.assert_allclose(s_r.numpy(), s.numpy(), atol=1e-6)
        np.testing.assert_array_equal(m_r.numpy(), m.numpy())

    def test_training_differs(self):
        # Scaled dot product: the cosine logits of the untrained test model are almost constant over the keys
        plain = a2e.factory.Factory(make_config(similarity_metric="scaled_dot_product")).build_model(None, None, None)
        noisy = regularized_copy(plain, self.pipeline, dropout=0.0, input_noise=0.1,
                                 similarity_metric="scaled_dot_product")
        plain = regularized_copy(plain, self.pipeline, dropout=0.0, similarity_metric="scaled_dot_product")
        s_train, _, _ = plain.attention_logits(self.inputs, training=True)
        s_inference, _, _ = plain.attention_logits(self.inputs, training=False)
        np.testing.assert_allclose(s_train.numpy(), s_inference.numpy(), atol=1e-6)
        self.assertGreater(float(tf.reduce_max(tf.math.reduce_std(s_inference, axis=1))), 1e-3)
        s_noisy, _, _ = noisy.attention_logits(self.inputs, training=True)
        self.assertGreater(float(tf.reduce_max(tf.abs(s_noisy - s_inference))), 1e-3)

    def test_key_dropout(self):
        rate = 0.5
        model = regularized_copy(self.model, self.pipeline, key_dropout=rate)
        _, _, usable = model.attention_logits(self.inputs, training=False)
        _, _, kept = model.attention_logits(self.inputs, training=True)
        usable, kept = usable.numpy(), kept.numpy()
        self.assertFalse(np.any(kept & ~usable), "unusable archive windows must stay masked")
        share = 1 - kept.sum() / usable.sum()
        self.assertAlmostEqual(share, rate, delta=0.05)
        # Training output (a new mask): masked windows have the weight 0, the weights sum to 1
        weights = model(self.inputs, training=True).numpy()[:, :, 1]
        np.testing.assert_array_equal(weights[~usable], 0.0)
        self.assertAlmostEqual(1 - np.sum(weights[usable] > 0) / usable.sum(), rate, delta=0.05)
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=1e-5)
        np.testing.assert_array_equal(model(self.inputs, training=False).numpy()[:, :, 1] > 0, usable)
        # independent per query
        self.assertFalse(np.array_equal(kept[0], kept[1]))

    def test_predictor_dropout(self):
        rate = 0.4
        model = regularized_copy(self.model, self.pipeline, predictor_dropout=rate)
        n_series, steps, d_vars = 64, 12, 3
        x_s = tf.ones((n_series, steps, d_vars))
        series = tf.constant(np.repeat(np.arange(n_series), 2), tf.int32)
        x_c = tf.ones((len(series), 5, d_vars))
        y_s, y_c = (x.numpy() for x in model._perturb_inputs(x_s, x_c, series))
        np.testing.assert_allclose(np.unique(np.round(y_s, 5)), [0.0, round(1 / (1 - rate), 5)])
        # whole variables over the series: the same value in every row
        np.testing.assert_array_equal(y_s, np.broadcast_to(y_s[:, :1], y_s.shape))
        # queries share the mask of their series
        np.testing.assert_array_equal(y_c[:, 0], y_s[series.numpy(), 0])
        np.testing.assert_array_equal(y_c, np.broadcast_to(y_c[:, :1], y_c.shape))
        self.assertAlmostEqual(float(np.mean(y_s == 0)), rate, delta=0.1)

    def test_input_noise(self):
        sigma = 0.2
        model = regularized_copy(self.model, self.pipeline, input_noise=sigma)
        x_s = tf.zeros((2, 4000, 3))
        series = tf.zeros((500,), tf.int32)
        x_c = tf.zeros((500, 5, 3))
        y_s, y_c = (x.numpy() for x in model._perturb_inputs(x_s, x_c, series))
        self.assertAlmostEqual(float(y_s.std()), sigma, delta=0.01)
        self.assertAlmostEqual(float(y_c.std()), sigma, delta=0.01)
        self.assertLess(abs(np.corrcoef(y_c[:, 0, 0], y_s[0, :500, 0])[0, 1]), 0.15)

    def test_invalid_rates(self):
        for kwargs in ({"key_dropout": 1.0}, {"predictor_dropout": -0.1}, {"input_noise": -1.0}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                a2e.factory.Factory(make_config(**kwargs)).build_model(None, None, None)

    def test_train_save_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_path = os.path.join(tmp, "a2e.keras")
            api = a2e.io.Api(make_config(seed=1, **REGULARIZATION))
            model, history = api.train(
                forecasts=self.f, observations=self.o, save_path=save_path, epochs=2, batch_size=BATCH_SIZE,
                test_size=TEST_SIZE, optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=0.1),
                loss=a2e.loss.SCRPS(), compile_options={"jit_compile": True})
            self.assertTrue(np.isfinite(history.history["loss"]).all())
            record = json.loads(open(a2e.io.Api.history_path(save_path)).read())
            self.assertAlmostEqual(record["training"]["weight_decay"], 0.1, places=6)
            saved = a2e.io.ModelConfig.load_from_json(save_path.replace(".keras", "_config.json"))
            for key, value in REGULARIZATION.items():
                self.assertEqual(getattr(saved, key), value)
            loaded = tf.keras.models.load_model(save_path, compile=False)
            for key, value in REGULARIZATION.items():
                self.assertEqual(getattr(loaded, key), value)
            np.testing.assert_allclose(loaded(self.inputs, training=False).numpy(),
                                       model(self.inputs, training=False).numpy(), atol=1e-6)

    def test_ca2e_through_factory(self):
        config = make_config(model_type="CA2E", max_locations=3, **REGULARIZATION)
        model = a2e.factory.Factory(config).build_model(None, None, None)
        for key, value in REGULARIZATION.items():
            self.assertEqual(getattr(model, key), value)
            self.assertEqual(model.get_config()[key], value)


class TestSearch(unittest.TestCase):
    """Search "regularization" (A2E)."""

    def setUp(self):
        from experiments.dwd_ifs import hparam_search as search
        search.select_search("regularization")

    def tearDown(self):
        from experiments.dwd_ifs import hparam_search as search
        search.select_search(search.DEFAULT_SEARCH)

    def test_grids(self):
        from experiments.dwd_ifs import hparam_search as search
        search.check_search()
        variants = search.variants()
        names = [search.variant_name(v) for v in variants]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn(search.variant_name(search.REFERENCE), names)
        self.assertEqual(len(variants), 21 + 3 + 4 * len(search.SEEDS))
        self.assertEqual(search.variant_name(search.REFERENCE), "wd0.004_in0_pd0_kd0_lr0.001_s42")
        for variant in variants:          # stage 1: one factor; stage 2: lr with wd, also with other seeds
            changed = [k for k, v in variant.items() if v != search.REFERENCE[k] and k != "seed"]
            self.assertLessEqual(len(changed), 2, variant)

    def test_seed(self):
        from types import SimpleNamespace
        from experiments.dwd_ifs import hparam_search as search, settings
        data = SimpleNamespace(n_variables=16)
        config, training = search.model_and_training({**search.REFERENCE, "seed": 2, "learning_rate": 3e-4}, data)
        self.assertEqual(config.seed, 2)
        self.assertEqual(training.learning_rate, 3e-4)
        config, _ = search.model_and_training(search.without_seed(search.REFERENCE), data)
        self.assertEqual(config.seed, settings.SEED)

    def test_seed_table(self):
        import numpy as np
        import pandas as pd
        from experiments.dwd_ifs import hparam_search as search
        name = search.variant_name
        reference = [name({**search.REFERENCE, "seed": s}) for s in [42, *search.SEEDS]]
        wd = [name({**search.REFERENCE, "weight_decay": 0.1, "seed": s}) for s in [42, *search.SEEDS]]
        single = name({**search.REFERENCE, "key_dropout": 0.5})
        complete = pd.DataFrame({reference[0]: [1.0, 2.0], reference[1]: [1.2, 2.0], reference[2]: [1.1, 2.3],
                                 wd[0]: [1.0, 2.0], wd[1]: [1.0, 2.0], wd[2]: [1.0, 2.0], single: [1.1, 2.1]},
                                index=["a", "b"])
        first = pd.DataFrame({"weight_decay": 0.004, "seed": 42}, index=complete.columns)
        table = search.seed_table(complete, first, ["weight_decay", "seed"])
        reference_crps = np.array([1.1, 2.1])
        setting = name(search.without_seed(search.REFERENCE))
        self.assertEqual(table.loc[setting, "n_seeds"], 3)
        self.assertAlmostEqual(table.loc[setting, "gain_vs_ref"], 0)
        wd_setting = name(search.without_seed({**search.REFERENCE, "weight_decay": 0.1}))
        self.assertAlmostEqual(table.loc[wd_setting, "gain_vs_ref"], np.mean(1 - np.array([1.0, 2.0]) / reference_crps))
        self.assertAlmostEqual(table.loc[wd_setting, "seed_sd"], 0)
        self.assertEqual(table.loc[name(search.without_seed({**search.REFERENCE, "key_dropout": 0.5})), "n_seeds"], 1)
        self.assertIsNone(search.seed_table(complete[[reference[0], single]], first, ["weight_decay", "seed"]))


class TestSA2ESearch(unittest.TestCase):
    """Search "sa2e_neighbours"."""

    def setUp(self):
        from experiments.dwd_ifs import hparam_search as search
        search.select_search("sa2e_neighbours")

    def test_grids(self):
        from experiments.dwd_ifs import hparam_search as search
        search.check_search()
        self.assertEqual(search.MODEL_TYPE, "SA2E")
        names = [search.variant_name(v) for v in search.variants()]
        self.assertEqual(names, ["nb0_lk3", "nb2_lk1", "nb2_lk3", "nb5_lk1", "nb5_lk3", "nb8_lk1", "nb8_lk3"])
        self.assertEqual(search.variant_name(search.REFERENCE), "nb0_lk3")
        self.assertEqual(search.STATIONS, search.TUNING_STATIONS)

    def test_model_config(self):
        from types import SimpleNamespace
        from experiments.dwd_ifs import hparam_search as search, settings
        data = SimpleNamespace(n_variables=16, nearest_stations=lambda station, n: [f"n{i}" for i in range(n)])
        config, training = search.model_and_training({"neighbours": 5, "locations_kernel_size": 1}, data, "04036")
        self.assertEqual(config.model_type, "SA2E")
        self.assertEqual(config.location_ids, ["04036", "n0", "n1", "n2", "n3", "n4"])
        self.assertEqual((config.d_loc, config.locations_kernel_size), (6, 1))
        self.assertEqual(training, settings.TRAINING["SA2E"])
        for key, value in settings.MODEL.items():
            self.assertEqual(getattr(config, key), value, key)
        model = a2e.factory.Factory(config).build_model(None, None, None)
        self.assertEqual((model.d_loc, model.locations_kernel_size), (6, 1))

    def test_invalid_grids(self):
        from experiments.dwd_ifs import hparam_search as search
        grids = search.SEARCH
        try:
            search.SEARCH = [{"neighbours": [2], "locations_kernel_size": [2]}]
            with self.assertRaises(SystemExit):
                search.check_search()
            search.select_search("regularization")
            search.SEARCH = [{"neighbours": [2]}]
            with self.assertRaises(SystemExit):           # spatial keys only for SA2E
                search.check_search()
        finally:
            search.select_search("sa2e_neighbours")
            search.SEARCH = grids
            search.select_search(search.DEFAULT_SEARCH)


if __name__ == "__main__":
    unittest.main()
