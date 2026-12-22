import numpy as np
import tensorflow as tf
from a2e.layer.encoder import Encoder
from a2e.layer.cross_attention import CrossAttention, PAIRWISE_SIMILARITY


@tf.keras.utils.register_keras_serializable(package="A2E")
class A2E(tf.keras.Model):
    def __init__(
            self,
            seq_len: int,
            lookback: int,
            d_model: int,
            n_blocks: int,
            similarity_metric: str,
            k: int = False,
            key_stride: int = 1,
            dropout: float = 0,
            g_param: str = "g",
            input_noise: float = 0,
            predictor_dropout: float = 0,
            key_dropout: float = 0,
            name="A2E",
            *args,
            **kwargs
    ):
        """
        Attentive Analog Ensemble for one location.

        Siamese encoder and differentiable cross-attention retrieval, trained with "encode once, query many": each
        training step encodes whole series once, and the keys of a sample are rows of these shared embeddings. With
        the receptive field of the encoder equal to seq_len, the embedding of a window does not depend on the rows
        before it, so every key equals the embedding of its archive window encoded on its own. Queries are encoded
        from their own windows, each with its own dropout mask; the keys of a series share one dropout mask per step.

        For the similarity metrics in PAIRWISE_SIMILARITY, the logits of each query are computed against the whole
        encoded series and the archive windows of the query are gathered from them (memory per query: encoded
        length + archive length instead of archive length · d_model). For euclidean_distance the keys are gathered.

        key_stride = 1 uses all archive windows of a sample as keys, key_stride = n every n-th, anchored at the
        newest one.

        Regularization of the training steps (training=True only, 0: off), in this order:
        - input_noise: Gaussian noise with this standard deviation on the normalized forecasts, drawn independently
          for the series (its keys share it, like the dropout mask) and for every query window.
        - predictor_dropout: every forecast variable of a series is dropped (set to 0, the mean of the normalized
          variable) with this probability, the others are scaled by 1 / (1 - p) as in Dropout. One mask per series
          and step, shared by its keys and its queries: the similarity of a step uses the same random subset of
          the predictors on both sides.
        - key_dropout: every archive window of a query is masked with this probability (independently per query and
          key), like an archive window with missing values; the softmax runs over the remaining windows.
        With all three at 0 the model has no random state of its own and its saved files are those of earlier
        models.
        """
        super().__init__(name=name, *args, **kwargs)
        self.seq_len = seq_len
        self.lookback = lookback
        self.d_model = d_model
        self.n_blocks = n_blocks
        self.similarity_metric = similarity_metric
        self.k = k
        self.key_stride = key_stride
        self.dropout = dropout
        self.g_param = g_param
        for label, rate in (("predictor_dropout", predictor_dropout), ("key_dropout", key_dropout)):
            if not 0 <= rate < 1:
                raise ValueError(f"{label} must be in [0, 1), got {rate}")
        if input_noise < 0:
            raise ValueError(f"input_noise must be >= 0, got {input_noise}")
        self.input_noise = float(input_noise)
        self.predictor_dropout = float(predictor_dropout)
        self.key_dropout = float(key_dropout)
        # Random state of the regularization, only if one is used (seeded by tf.keras.utils.set_random_seed)
        self._regularization_seed = (tf.keras.random.SeedGenerator(name="regularization_seed")
                                     if input_noise or predictor_dropout or key_dropout else None)

        # Key offsets relative to the oldest archive window of a sample, anchored at the newest one
        n_keys = lookback - seq_len + 1
        self.key_offsets = np.arange(n_keys - 1, -1, -key_stride, dtype=np.int32)[::-1].copy()

        # Encoder
        self.encoder = self._make_encoder()

        # Cross-Attention (g_zero_init is only applied for ["cosine_similarity", "pearson_correlation"])
        self.cross_attention = CrossAttention(similarity_metric, g_zero_init=len(self.key_offsets), g_param=g_param,
                                              name="cross_attention")

    def _make_encoder(self):
        """Siamese encoder of the series and the query windows."""
        return Encoder(
            d_model=self.d_model,
            seq_len=self.seq_len,
            n_blocks=self.n_blocks,
            dropout=self.dropout,
            max_locations=self._max_locations(),
            name="encoder"
        )

    def _max_locations(self):
        """Number of location embeddings of the encoder. None: no conditional encoding (A2E)."""
        return None

    def _unpack(self, inputs):
        """(idx, x_s, y_s, m_s) -> idx, x_s, y_s, m_s, loc (None)"""
        idx, x_s, y_s, m_s = inputs
        return idx, x_s, y_s, m_s, None

    def _query_locations(self, loc, series):
        """Location IDs of the queries (None without location embeddings)."""
        return None

    def attention_logits(self, inputs, training=None):
        """
        Attention logits, archive values and archive mask of every query.

        :param inputs: see `call`
        :return: s (queries, n_keys) logits before masking, y_h (queries, n_keys) archive values,
            m_h (queries, n_keys) bool archive mask
        """
        idx, x_s, y_s, m_s, loc = self._unpack(inputs)
        idx = tf.cast(idx, tf.int32)
        series, query_steps, first_keys = idx[:, 0], idx[:, 1], idx[:, 2]

        x_c = self._query_windows(x_s, series, query_steps)                   # (queries, seq_len, [locations,] d_vars)
        if training and self._regularization_seed is not None:
            x_s, x_c = self._perturb_inputs(x_s, x_c, series)

        # Every series once: encoded step j <-> window ending in row j + seq_len - 1
        z_s = self.encoder(x_s, loc=loc, training=training)                     # shape (series, steps, d_model)

        # Query windows separately: own dropout mask per query
        z_c = self.encoder(x_c, loc=self._query_locations(loc, series), training=training)  # (queries, 1, d_model)

        # Archive windows of every query: encoded steps first_key + key_offsets
        key_steps = first_keys[:, None] + tf.constant(self.key_offsets)        # shape (queries, n_keys)
        key_idx = tf.stack([tf.broadcast_to(series[:, None], tf.shape(key_steps)), key_steps], axis=-1)
        y_h = tf.gather_nd(y_s[:, self.seq_len - 1:, 0], key_idx)              # shape (queries, n_keys)
        m_h = tf.gather_nd(tf.cast(m_s, tf.bool)[:, self.seq_len - 1:], key_idx)
        if training and self.key_dropout:
            keep = tf.keras.random.uniform(tf.shape(m_h), seed=self._regularization_seed) >= self.key_dropout
            m_h = tf.logical_and(m_h, keep)

        if self.similarity_metric in PAIRWISE_SIMILARITY:
            # Queries are grouped by series in blocks of equal size (see `call`)
            n_queries = tf.shape(z_c)[0]
            queries = tf.reshape(z_c, [tf.shape(z_s)[0], -1, self.d_model])     # shape (series, queries/series, d)
            s = self.cross_attention.pairwise_scores(queries, z_s)              # shape (series, queries/series, steps)
            s = tf.reshape(s, [n_queries, -1])                                  # shape (queries, steps)
            s = tf.gather(s, key_steps, batch_dims=1)                           # shape (queries, n_keys)
        else:
            z_h = tf.gather_nd(z_s, key_idx)                                    # shape (queries, n_keys, d_model)
            s = self.cross_attention.scores(z_c, z_h)
        return s, y_h, m_h

    def call(self, inputs, training=None) -> tf.Tensor:
        """
        :param inputs:
            - [0] idx: Indices of the queries (queries, 3): [:, 0] series, [:, 1] encoded step of the query window,
                [:, 2] encoded step of the oldest archive window. Encoded step j belongs to the window ending in row
                j + seq_len - 1. The queries are grouped by series in blocks of equal size: [:, 0] = 0, ..., 0, 1, ...
                (first input: Keras counts the samples of a step along its first axis)
            - [1] x_s: Forecast series (series, time, d_vars)
            - [2] y_s: Archive values (series, time, 1): y_s[:, r] is the value of the window ending in row r
            - [3] m_s: Archive mask (series, time), False for windows with missing values
        :param training: Enables dropout. Keras 3 fit() passes training=True only if call() accepts it.
        :return: Tensor for aligned-output:
            - [:, :, 0] y_h: archive values (queries, n_keys) or (queries, k)
            - [:, :, 1] w_h: attention weights (queries, n_keys) or (queries, k)
        """
        s, y_h, m_h = self.attention_logits(inputs, training=training)
        y_h, w_h = self.cross_attention.attend(s, y_h, k=self.k, key_mask=m_h)
        return tf.stack([y_h, w_h], axis=-1)

    def _perturb_inputs(self, x_s, x_c, series):
        """
        Training steps: input noise and predictor dropout (see __init__) on the series x_s (series, time, d_vars) and
        the query windows x_c (queries, seq_len, d_vars) of the series `series` (queries,). With a location axis
        (SA2E: x_s (series, time, locations, d_vars)), predictor dropout drops a variable at all locations.
        """
        seed = self._regularization_seed
        if self.input_noise:
            x_s = x_s + tf.keras.random.normal(tf.shape(x_s), stddev=self.input_noise, seed=seed)
            x_c = x_c + tf.keras.random.normal(tf.shape(x_c), stddev=self.input_noise, seed=seed)
        if self.predictor_dropout:
            shape = tf.stack([tf.shape(x_s)[0]] + [1] * (len(x_s.shape) - 2) + [tf.shape(x_s)[-1]])
            keep = tf.keras.random.uniform(shape, seed=seed) >= self.predictor_dropout   # (series, 1, [1,] d_vars)
            scale = tf.cast(keep, x_s.dtype) / (1.0 - self.predictor_dropout)
            x_s = x_s * scale
            x_c = x_c * tf.gather(scale, series)
        return x_s, x_c

    def _query_windows(self, x_s, series, query_steps) -> tf.Tensor:
        """Window of every query from its series -> shape (queries, seq_len, [locations,] d_vars)"""
        steps = query_steps[:, None] + tf.range(self.seq_len)
        return tf.gather_nd(x_s, tf.stack([tf.broadcast_to(series[:, None], tf.shape(steps)), steps], axis=-1))

    def get_config(self):
        """Extract A2E model configuration"""
        config = super().get_config()
        config.update({
            'seq_len': self.seq_len,
            'lookback': self.lookback,
            'd_model': self.d_model,
            'n_blocks': self.n_blocks,
            'similarity_metric': self.similarity_metric,
            'k': self.k,
            'key_stride': self.key_stride,
            'dropout': self.dropout,
            'g_param': self.g_param,
            'input_noise': self.input_noise,
            'predictor_dropout': self.predictor_dropout,
            'key_dropout': self.key_dropout,
        })
        return config

    @classmethod
    def from_config(cls, config):
        """Create A2E instance from config"""
        return cls(**config)

    def compute_output_shape(self, input_shape):
        queries = input_shape[0][0]
        output_steps = self.k if self.k else len(self.key_offsets)
        return (queries, output_steps, 2)

    def _example_inputs(self, d_vars):
        """One series of `lookback` rows with one query (oldest archive window at step 0)."""
        return [
            tf.zeros((1, 3), dtype=tf.int32),
            tf.zeros((1, self.lookback, d_vars)),
            tf.zeros((1, self.lookback, 1)),
            tf.ones((1, self.lookback), dtype=tf.bool),
        ]

    def build(self, input_shape):
        d_vars = input_shape[1][-1]
        if not self.cross_attention.built:
            # Used through scores/attend, not through __call__: built with the query shape
            self.cross_attention.build((None, 1, self.d_model))
        self.call(self._example_inputs(d_vars))
        super().build(input_shape)
