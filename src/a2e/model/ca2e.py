import tensorflow as tf
from a2e.model.a2e import A2E


@tf.keras.utils.register_keras_serializable(package="A2E")
class CA2E(A2E):
    def __init__(
            self,
            seq_len: int,
            lookback: int,
            d_model: int,
            max_locations: int,
            n_blocks: int,
            similarity_metric: str,
            k: int = False,
            key_stride: int = 1,
            dropout: float = 0,
            g_param: str = "g",
            input_noise: float = 0,
            predictor_dropout: float = 0,
            key_dropout: float = 0,
            name="CA2E",
            *args,
            **kwargs
    ):
        """
        Conditional A2E: one model for several locations. The encoder is conditioned on a learned location
        embedding. Training as in A2E ("encode once, query many"); every step encodes the series of one or more
        locations once, with their location embedding.
        """
        self.max_locations = max_locations  # read by A2E.__init__ (_max_locations) for the encoder
        super().__init__(
            seq_len=seq_len,
            lookback=lookback,
            d_model=d_model,
            n_blocks=n_blocks,
            similarity_metric=similarity_metric,
            k=k,
            key_stride=key_stride,
            dropout=dropout,
            g_param=g_param,
            input_noise=input_noise,
            predictor_dropout=predictor_dropout,
            key_dropout=key_dropout,
            name=name,
            *args,
            **kwargs
        )

    def _max_locations(self):
        """Include location embedding"""
        return self.max_locations

    def _unpack(self, inputs):
        """(idx, x_s, y_s, m_s, loc) -> idx, x_s, y_s, m_s, loc"""
        idx, x_s, y_s, m_s, loc = inputs
        return idx, x_s, y_s, m_s, tf.cast(loc, tf.int32)

    def _query_locations(self, loc, series):
        """Location of the series of every query"""
        return tf.gather(loc, series)

    def call(self, inputs, training=None) -> tf.Tensor:
        """
        :param inputs: as in A2E, with the location IDs of the series as fifth input:
            - [0] idx (queries, 3), [1] x_s (series, time, d_vars), [2] y_s (series, time, 1), [3] m_s (series, time)
            - [4] loc: Location IDs of the series (series,)
        :param training: Enables dropout.
        :return: Tensor for aligned-output (see A2E)
        """
        return super().call(inputs, training=training)

    def get_config(self):
        """Extract CA2E model configuration"""
        config = super().get_config()
        config.update({
            'max_locations': self.max_locations,
        })
        return config

    def _example_inputs(self, d_vars):
        return super()._example_inputs(d_vars) + [tf.zeros((1,), dtype=tf.int32)]
