import tensorflow as tf
from a2e.model.a2e import A2E
from a2e.layer.spatial_encoder import SpatialEncoder


@tf.keras.utils.register_keras_serializable(package="A2E")
class SA2E(A2E):
    def __init__(
            self,
            seq_len: int,
            lookback: int,
            d_model: int,
            d_loc: int,
            n_blocks: int,
            similarity_metric: str,
            k: int = False,
            key_stride: int = 1,
            locations_kernel_size: int = 3,
            dropout: float = 0,
            g_param: str = "g",
            input_noise: float = 0,
            predictor_dropout: float = 0,
            key_dropout: float = 0,
            name="SA2E",
            *args,
            **kwargs
    ):
        """
        Spatial A2E: the encoder reads the forecasts of the location and its d_loc - 1 neighbours (SpatialEncoder:
        convolutions over time and locations, mean over the locations). Training as in A2E ("encode once, query
        many"): every step encodes the whole series of all d_loc locations once, the keys of a sample are rows of
        these embeddings. The archive values are those of the location itself.
        """
        # read by _make_encoder in A2E.__init__
        self.d_loc = d_loc
        self.locations_kernel_size = locations_kernel_size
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

    def _make_encoder(self):
        """Spatial encoder over the location and its neighbours, without location embeddings"""
        return SpatialEncoder(
            d_model=self.d_model,
            seq_len=self.seq_len,
            d_loc=self.d_loc,
            n_blocks=self.n_blocks,
            dropout=self.dropout,
            locations_kernel_size=self.locations_kernel_size,
            max_locations=None,
            name="encoder"
        )

    def call(self, inputs, training=None) -> tf.Tensor:
        """
        :param inputs: as in A2E, with the forecasts of all locations in the series:
            - [0] idx (queries, 3), [2] y_s (series, time, 1), [3] m_s (series, time), see A2E.call
            - [1] x_s: Forecast series (series, time, d_loc, d_vars), the location itself first
        :param training: Enables dropout.
        :return: Tensor for aligned-output (see A2E)
        """
        return super().call(inputs, training=training)

    def get_config(self):
        """Extract SA2E model configuration"""
        config = super().get_config()
        config.update({
            'd_loc': self.d_loc,
            'locations_kernel_size': self.locations_kernel_size,
        })
        return config

    def _example_inputs(self, d_vars):
        idx, x_s, y_s, m_s = super()._example_inputs(d_vars)
        return [idx, tf.zeros((1, self.lookback, self.d_loc, d_vars)), y_s, m_s]
