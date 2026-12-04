import tensorflow as tf
from a2e.layer.spatial_encoder import  SpatialEncoder
from a2e.layer.cross_attention import CrossAttention, align_archive_mask

@tf.keras.utils.register_keras_serializable(package="A2E")
class SA2E(tf.keras.Model):
    def __init__(
            self,
            seq_len: int,
            lookback: int,
            d_model: int,
            d_loc: int,
            n_blocks: int,
            similarity_metric: str,
            k: int = False,
            locations_kernel_size: int = 3,
            dropout: float = 0,
            g_param: str = "g",
            name="SA2E",
            *args,
            **kwargs
    ):
        super().__init__(name=name, *args, **kwargs)
        self.seq_len = seq_len
        self.lookback = lookback
        self.d_model = d_model
        self.d_loc = d_loc
        self.n_blocks = n_blocks
        self.similarity_metric = similarity_metric
        self.k = k
        self.locations_kernel_size = locations_kernel_size
        self.dropout = dropout
        self.g_param = g_param

        # Encoder
        self.encoder = SpatialEncoder(
            d_model=d_model,
            seq_len=seq_len,
            d_loc=d_loc,
            n_blocks=n_blocks,
            dropout=dropout,
            locations_kernel_size=locations_kernel_size,
            max_locations=None,  # No conditional encoding for SA2E
            name="encoder"
        )

        # Cross-Attention (g_zero_init is only applied for ["cosine_similarity", "pearson_correlation"])
        self.cross_attention = CrossAttention(similarity_metric, g_zero_init=lookback-seq_len+1, g_param=g_param,
                                              name="cross_attention")

    def encode(self, inputs, training=None):
        """
        Embeddings of the current and the historical windows and the aligned archive values.

        :param inputs: (x_c, x_h, y_h) or (x_c, x_h, y_h, m_h) as in `call`
        :return: z_c (batch, 1, d_model), z_h (batch, new_lookback, d_model), y_h (batch, new_lookback),
            m_h (batch, new_lookback) bool or None
        """
        x_c, x_h, y_h = inputs[:3]
        m_h = inputs[3] if len(inputs) > 3 else None

        # Encode both current and historical data with siamese encoder
        z_c = self.encoder(x_c, training=training)  # shape (batch, seq_len, d_model)
        z_h = self.encoder(x_h, training=training)  # shape (batch, lookback, d_model)

        # Align y_h (remove padded region)
        y_h = y_h[:, self.seq_len - 1:, 0]          # shape (batch, new_lookback)
        m_h = align_archive_mask(m_h, self.seq_len)  # shape (batch, new_lookback) or None
        return z_c, z_h, y_h, m_h

    def call(self, inputs, training=None) -> tf.Tensor:
        """
        :param inputs:
            - [0] x_c: Tensor with current forecasts  (batch, seq_len, locations,  d_vars)
            - [1] x_h: Tensor with historical forecasts (batch, lookback, locations, d_vars)
            - [2] y_h: Tensor with historical observations (batch, lookback, 1)
            - [3] m_h (optional): Archive mask (batch, lookback), False for archive windows with missing values
        :param training: Enables dropout. Keras 3 fit() passes training=True only if call() accepts it.
        :return: Tensor for aligned-output:
            - [:, :, 0] Y_h: Tensor with historical observations (batch, lookback)
            - [:, :, 1] W_h: Tensor with historical weights (batch, lookback)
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
        """Extract A2E model configuration"""
        config = super().get_config()
        config.update({
            'seq_len': self.seq_len,
            'lookback': self.lookback,
            'd_model': self.d_model,
            'd_loc': self.d_loc,
            'n_blocks': self.n_blocks,
            'similarity_metric': self.similarity_metric,
            'k': self.k,
            'locations_kernel_size': self.locations_kernel_size,
            'dropout': self.dropout,
            'g_param': self.g_param,
        })
        return config

    @classmethod
    def from_config(cls, config):
        """Create A2E instance from config"""
        return cls(**config)

    def compute_output_shape(self, input_shape):
        batch = input_shape[1][0]
        output_steps = self.k if self.k else self.lookback - self.seq_len + 1
        return (batch, output_steps, 2)

    def build(self, input_shape):
        _, self.lookback, d_loc, d_vars = input_shape[1]

        self.call([
            tf.zeros((1, self.seq_len, d_loc, d_vars)),
            tf.zeros((1, self.lookback, d_loc, d_vars)),
            tf.zeros((1, self.lookback, 1)),
        ])
        super().build(input_shape)
