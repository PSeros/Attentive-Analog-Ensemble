import math
import tensorflow as tf
from a2e.metrics.computation import (compute_cosine_similarity, compute_pearson_correlation,
                                     compute_scaled_dot_product, compute_euclidean_distance)

SIMILARITY_METRICS = {
    'cosine_similarity': compute_cosine_similarity,
    'pearson_correlation': compute_pearson_correlation,
    'scaled_dot_product': compute_scaled_dot_product,
    'euclidean_distance': compute_euclidean_distance,
}

# Bounded similarities, scaled by the learned temperature g
TEMPERATURE_METRICS = ["cosine_similarity", "pearson_correlation"]


def _pairwise_cosine_similarity(queries, keys):
    return tf.matmul(tf.nn.l2_normalize(queries, axis=-1), tf.nn.l2_normalize(keys, axis=-1), transpose_b=True)


def _pairwise_pearson_correlation(queries, keys):
    queries = tf.subtract(queries, tf.reduce_mean(queries, axis=-1, keepdims=True))
    keys = tf.subtract(keys, tf.reduce_mean(keys, axis=-1, keepdims=True))
    return _pairwise_cosine_similarity(queries, keys)


def _pairwise_scaled_dot_product(queries, keys):
    similarity = tf.matmul(queries, keys, transpose_b=True)
    return tf.divide(similarity, tf.sqrt(tf.cast(queries.get_shape()[-1], tf.float32)))


# Similarity of every query with every key, queries (..., Q, d) and keys (..., K, d) -> (..., Q, K), with the values
# of SIMILARITY_METRICS for each pair. A2E and CA2E compute the scores of a series this way and gather the archive
# windows of each query from them. euclidean_distance is not listed: A2E gathers the keys for it.
PAIRWISE_SIMILARITY = {
    'cosine_similarity': _pairwise_cosine_similarity,
    'pearson_correlation': _pairwise_pearson_correlation,
    'scaled_dot_product': _pairwise_scaled_dot_product,
}

# Logit of masked archive windows (missing values): their softmax weight underflows to 0 and they get no gradient.
# A finite value keeps the softmax finite if all windows of a sample are masked.
MASKED_SCORE = -1e9


def align_archive_mask(m_h, seq_len):
    """
    Archive mask aligned with the keys: m_h (batch, lookback) -> bool (batch, lookback - seq_len + 1), like
    y_h[:, seq_len - 1:]. None stays None (all archive windows usable).
    """
    if m_h is None:
        return None
    return tf.cast(m_h, tf.bool)[:, seq_len - 1:]


# Parametrizations of g, one trainable weight each (ModelConfig.g_param):
#   "g":   scores = g · s, g starts at g_0 (submitted models)
#   "tau": scores = s / τ, τ = 1/g starts at 1/g_0
#   "log_tau": scores = s / exp(w), w = log τ starts at −log g_0
G_PARAMS = ("g", "tau", "log_tau")

@tf.keras.utils.register_keras_serializable(package="A2E")
class CrossAttention(tf.keras.layers.Layer):
    def __init__(self, similarity_metric: str, g_zero_init: int= None, g_param: str = "g",
                 name: str="cross_attention", *args, **kwargs):
        """
        Computes similarity between queries and keys, on a specified metric.
        Then applies a softmax to compute attention weights either on the full length of keys or just on top-k.

        Args:
            similarity_metric: one of SIMILARITY_METRICS
            g_zero_init: archive length N; the temperature g starts at g_0 = log2(N² − N)
                (only for TEMPERATURE_METRICS)
            g_param: trainable weight behind g (G_PARAMS)
                "g": g itself (submitted models). An Adam step changes g by at most about the learning rate, which
                    is very little relative to g_0 (≈ 28 for a two-year archive).
                "tau": the similarity is divided by τ = 1/g, τ starts at 1/g_0. The same step on τ changes g by
                    about lr · g relatively, so g can adapt during training. τ is not bounded away from 0.
                "log_tau": the similarity is divided by τ = exp(w), w = log τ starts at −log g_0. A step on w changes
                    g by about lr relatively, independent of the value of g, and g stays positive.
        """
        super().__init__(name=name, *args, **kwargs)
        self.similarity_metric = similarity_metric
        self.g_zero_init_value = g_zero_init
        self.g_zero_init = tf.cast(g_zero_init, tf.float32)
        self.g_zero = None
        if g_param not in G_PARAMS:
            raise ValueError(f"Unknown g_param: {g_param}. Supported: {G_PARAMS}")
        self.g_param = g_param
        self.g_weight = None    # trainable weight behind g: g, τ = 1/g or log τ (g_param)

        assert similarity_metric in list(SIMILARITY_METRICS.keys()),\
            ValueError(f"Unknown similarity metric: {similarity_metric}\n"
                      +f"Supported metrics: [{list(SIMILARITY_METRICS.values())}]")

        # Fetch similarity function based on given metric
        self.similarity_func = SIMILARITY_METRICS[similarity_metric]

        # Initialize g_zero
        if self.similarity_metric in TEMPERATURE_METRICS:
            self.g_zero = float(
                tf.math.log(
                    tf.subtract(tf.square(self.g_zero_init), self.g_zero_init)
                ) / tf.math.log(tf.cast(2, tf.float32)))

    def build(self, input_shape):
        super().build(input_shape)
        # Henry et al. 2020: "Query-Key Normalization for Transformers"
        # One weight in both variants: the saved weights of the layer are matched by position, not by name.
        if self.similarity_metric in TEMPERATURE_METRICS:
            initial = {"g": self.g_zero, "tau": 1.0 / self.g_zero, "log_tau": -math.log(self.g_zero)}[self.g_param]
            self.g_weight = self.add_weight(
                name=self.g_param,
                shape=(),
                initializer=tf.constant_initializer(initial),
                trainable=True,
                dtype=tf.float32
            )

    def compute_output_shape(self, input_shape):
        if (
                isinstance(input_shape, (list, tuple))
                and len(input_shape) == 3
                and isinstance(input_shape[0], (list, tuple, tf.TensorShape))
        ):
            keys_shape = input_shape[1]
            batch, key_steps, _ = keys_shape
        else:
            batch = input_shape[0]
            key_steps = self.g_zero_init_value if self.g_zero_init_value is not None else input_shape[1]
        output_shape = (batch, key_steps)
        return output_shape, output_shape

    @property
    def g(self):
        """Temperature g: the weight itself, 1/τ or exp(−log τ) (g_param). AttributeError for metrics without g."""
        if self.g_weight is None:
            raise AttributeError(f"No temperature g for {self.similarity_metric} (or layer not built).")
        if self.g_param == "tau":
            return tf.math.reciprocal(self.g_weight)
        if self.g_param == "log_tau":
            return tf.exp(-self.g_weight)
        return self.g_weight

    def scores(self, query, keys):
        """
        Attention logits: similarity between query and keys, scaled by the learned temperature g
        (cosine similarity, pearson correlation).

        Args:
            query: Query Tensor of shape (batch_size, 1, d_model)
            keys: Key Tensor of shape (batch_size, lookback, d_model)

        Returns:
            similarity of shape (batch_size, lookback)
        """
        return self.scale(self.similarity_func(query, keys))       # shape (batch, lookback)

    def pairwise_scores(self, queries, keys):
        """
        Attention logits of every query with every key (PAIRWISE_SIMILARITY), scaled by g like `scores`.

        Args:
            queries: Tensor of shape (..., n_queries, d_model)
            keys: Tensor of shape (..., n_keys, d_model)

        Returns:
            logits of shape (..., n_queries, n_keys)
        """
        if self.similarity_metric not in PAIRWISE_SIMILARITY:
            raise ValueError(f"No pairwise form of {self.similarity_metric}.")
        return self.scale(PAIRWISE_SIMILARITY[self.similarity_metric](queries, keys))

    def scale(self, similarity):
        """Temperature of TEMPERATURE_METRICS: g · s, s / τ or s / exp(log τ) (g_param). Other metrics unchanged."""
        if self.similarity_metric in TEMPERATURE_METRICS:
            if self.g_param == "tau":
                return tf.divide(similarity, self.g_weight)
            if self.g_param == "log_tau":
                return tf.multiply(similarity, tf.exp(-self.g_weight))
            return tf.multiply(similarity, self.g) # Scales the similarity
        return similarity

    def call(self, query, keys, values, k=False, key_mask=None):
        """
        Args:
            query: Query Tensor of shape (batch_size, 1, d_model)
            keys: Key Tensor of shape (batch_size, lookback, d_model)
            values: Value Tensor of shape (batch_size, lookback, 1)
            key_mask: Optional bool Tensor of shape (batch_size, lookback), False for archive windows with missing
                values. Their logits are set to MASKED_SCORE before top-k and softmax, so their weight is 0.

        Returns:
            attention_scores: The computed attention-scores of shape (batch_size, lookback) or (batch_size, k)
        """
        return self.attend(self.scores(query, keys), values, k=k, key_mask=key_mask)

    def attend(self, similarity, values, k=False, key_mask=None):
        """
        Values and attention weights from the logits `similarity` (output of `scores` or `pairwise_scores`).

        Args:
            similarity: Logits of shape (batch_size, lookback)
            values: Value Tensor of shape (batch_size, lookback)
            k: Number of retrieved values (top-k), False for all
            key_mask: Optional bool Tensor of shape (batch_size, lookback), see `call`

        Returns:
            values, weights of shape (batch_size, lookback) or (batch_size, k)
        """
        if key_mask is not None:
            similarity = tf.where(tf.cast(key_mask, tf.bool), similarity,
                                  tf.constant(MASKED_SCORE, dtype=similarity.dtype))

        if k:
            similarity, indices = tf.math.top_k(similarity, k=k)    # shape (batch, k)
            values = tf.gather(values, indices, batch_dims=1)       # shape (batch, k)

        weights = tf.nn.softmax(similarity)                         # shape (batch, k)

        return values, weights

    def get_config(self):
        config = super().get_config()
        config.update({
            "similarity_metric": self.similarity_metric,
            "g_zero_init": self.g_zero_init_value,
            "g_param": self.g_param,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)
