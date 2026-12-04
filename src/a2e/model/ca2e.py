import tensorflow as tf
from a2e.layer.encoder import Encoder
from a2e.layer.cross_attention import CrossAttention, align_archive_mask

@tf.keras.utils.register_keras_serializable(package="A2E")
class CA2E(tf.keras.Model):
    def __init__(
            self,
            seq_len: int,
            lookback: int,
            d_model: int,
            max_locations: int,
            n_blocks: int,
            similarity_metric: str,
            k: int = False,
            dropout: float = 0,
            g_param: str = "g",
            name="CA2E",
            *args,
            **kwargs
    ):
        super().__init__(name=name, *args, **kwargs)
        self.seq_len = seq_len
        self.lookback = lookback
        self.d_model = d_model
        self.max_locations = max_locations
        self.n_blocks = n_blocks
        self.similarity_metric = similarity_metric
        self.k = k
        self.dropout = dropout
        self.g_param = g_param

        # Encoder
        self.encoder = Encoder(
            d_model=d_model,
            seq_len=seq_len,
            n_blocks=n_blocks,
            dropout=dropout,
            max_locations=max_locations,  # Include location embedding
            name="encoder"
        )

        # Cross-Attention (g_zero_init is only applied for ["cosine_similarity", "pearson_correlation"])
        self.cross_attention = CrossAttention(similarity_metric, g_zero_init=lookback-seq_len+1, g_param=g_param,
                                              name="cross_attention")

    def encode(self, inputs, training=None):
        """
        Embeddings of the current and the historical windows (location-conditioned) and the aligned archive values.

        :param inputs: (x_c, x_h, y_h, loc) or (x_c, x_h, y_h, loc, m_h) as in `call`
        :return: z_c (batch, 1, d_model), z_h (batch, new_lookback, d_model), y_h (batch, new_lookback),
            m_h (batch, new_lookback) bool or None
        """
        x_c, x_h, y_h, loc = inputs[:4]
        m_h = inputs[4] if len(inputs) > 4 else None

        # Encode with location conditioning
        z_c = self.encoder(x_c, loc=loc, training=training)  # shape (batch, seq_len, d_model)
        z_h = self.encoder(x_h, loc=loc, training=training)  # shape (batch, lookback, d_model)

        # Align y_h with z_h (remove padded region)
        y_h = y_h[:, self.seq_len - 1:, 0]          # shape (batch, new_lookback)
        m_h = align_archive_mask(m_h, self.seq_len)  # shape (batch, new_lookback) or None
        return z_c, z_h, y_h, m_h

    def call(self, inputs, training=None) -> tf.Tensor:
        """
        :param inputs:
            - [0] x_c: Tensor with current forecasts  (batch, seq_len, d_vars)
            - [1] x_h: Tensor with historical forecasts (batch, lookback, d_vars)
            - [2] y_h: Tensor with historical observations (batch, lookback)
            - [3] loc: Vector with location IDs (batch)
            - [4] m_h (optional): Archive mask (batch, lookback), False for archive windows with missing values
        :param training: Enables dropout. Keras 3 fit() passes training=True only if call() accepts it.
        :return: Tensor for aligned-output:
            - [:, :, 0] y_h: Tensor with historical observations (batch, lookback) or (batch, lookback, k)
            - [:, :, 1] w_h: Tensor with historical weights (batch, lookback) or (batch, k)
        """
        z_c, z_h, y_h, m_h = self.encode(inputs, training=training)

        # Cross-Attention -> Attention Weights, Values | both with shape (batch, new_lookback) or (batch, k)
        y_h, w_h = self.cross_attention(query=z_c, keys=z_h, values=y_h, k=self.k, key_mask=m_h)

        # Merge Outputs -> shape (batch, lookback, 2) or (batch, k, 2)
        y_h = tf.expand_dims(y_h, axis=-1)          # shape (batch, None, 1)
        w_h = tf.expand_dims(w_h, axis=-1)          # shape (batch, None, 1)
        merged = tf.concat([y_h, w_h], axis=-1)
        return merged

    def get_config(self):
        """Extract CA2E model configuration"""
        config = super().get_config()
        config.update({
            'seq_len': self.seq_len,
            'lookback': self.lookback,
            'd_model': self.d_model,
            'max_locations': self.max_locations,
            'n_blocks': self.n_blocks,
            'similarity_metric': self.similarity_metric,
            'k': self.k,
            'dropout': self.dropout,
            'g_param': self.g_param,
        })
        return config

    @classmethod
    def from_config(cls, config):
        """Create CA2E instance from config"""
        return cls(**config)

    def compute_output_shape(self, input_shape):
        batch = input_shape[1][0]
        output_steps = self.k if self.k else self.lookback - self.seq_len + 1
        return (batch, output_steps, 2)

    def build(self, input_shape):
        _, _, d_vars = input_shape[1]

        self.call([
            tf.zeros((1, self.seq_len, d_vars)),
            tf.zeros((1, self.lookback, d_vars)),
            tf.zeros((1, self.lookback, 1)),
            tf.zeros((1,), dtype=tf.int32),
        ])
        super().build(input_shape)
