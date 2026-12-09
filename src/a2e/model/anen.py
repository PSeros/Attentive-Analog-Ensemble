import numpy as np
import tensorflow as tf


def _nan_std(x: tf.Tensor, finite: tf.Tensor) -> tf.Tensor:
    """Standard deviation along axis 0 over the finite values."""
    count = tf.reduce_sum(tf.cast(finite, x.dtype), axis=0)
    mean = tf.reduce_sum(tf.where(finite, x, tf.zeros_like(x)), axis=0) / count
    variance = tf.reduce_sum(tf.where(finite, tf.square(x - mean), tf.zeros_like(x)), axis=0) / count
    return tf.sqrt(variance)


# Fixed ranks with free sizes: one trace for all calls (XLA compiles per concrete shape)
@tf.function(jit_compile=True, input_signature=[tf.TensorSpec([None, None, None], tf.float32),
                                                tf.TensorSpec([None, None, None], tf.float32),
                                                tf.TensorSpec([None], tf.float32)])
def _dissimilarity(current: tf.Tensor, historical: tf.Tensor, weights: tf.Tensor) -> tf.Tensor:
    """
    sum_i weights_i * sqrt(sum_j (current_j,i - historical_j,i)^2), shape (n_current, n_historical).

    XLA-compiled: XLA fuses difference and square into the sum over the window, so the tensor
    (n_current, n_historical, window_size, features) is never stored. Traced once with free sizes (no loop over a
    static number of predictors).
    """
    diff = current[:, None, :, :] - historical[None, :, :, :]               # (current, historical, window, features)
    per_predictor = tf.sqrt(tf.reduce_sum(tf.square(diff), axis=2))         # (n_current, n_historical, features)
    return tf.reduce_sum(per_predictor * weights, axis=-1)


class AnEn(tf.keras.Model):
    """
    Analog Ensemble (AnEn) implementation in TensorFlow with integrated windowing.

    This model handles the full AnEn process with dissimilarity defined by Delle Monache et al. (2013).

    Missing values (NaN): historical windows with a missing forecast or observation are never selected as analogs,
    and the feature standard deviations use the finite values. The ensembles of current windows with missing values
    are undefined; remove them with `EvaluationSplit.query_valid`.

    Rolling archive (fourth input, `a2e.io.anen_inputs(..., rolling=True)`): current window q selects its analogs
    among the first n_usable[q] historical windows. The feature standard deviations then come from the historical
    rows of the first current window, as with its static archive.
    """

    def __init__(self,
                 n_analogs: int = 50,
                 temporal_window: int = 0,
                 learn_weights: bool = False,
                 chunk_size: int = 256,
                 name: str = "AnEn",
                 **kwargs):
        """
        Initialize AnEn model

        Args:
            n_analogs: Number of analogs to select (k)
            temporal_window: Half-width of temporal window (tilde_t)
            learn_weights: Whether feature weights are trainable
            chunk_size: Number of current windows per dissimilarity computation (memory ~ chunk_size * n_historical
                floats); the result does not depend on it
            name: Model name
        """
        super().__init__(name=name, **kwargs)
        self.n_analogs = n_analogs
        self.temporal_window = temporal_window
        self.window_size = 2 * temporal_window + 1
        self.learn_weights = learn_weights
        self.chunk_size = chunk_size

        # Initialize adaptable weights
        self.feature_weights = None
        self.feature_stds = None

    def build(self, input_shape):
        """
        Build model weights
        This will be called automatically by TensorFlow when the model is first used.

        Expected input_shape: (batch_size, time_steps, features) for both
        current_forecast and historical_forecasts
        """
        n_features = input_shape[0][-1]

        # Feature weights (W_i)
        self.feature_weights = self.add_weight(
            name="feature_weights",
            shape=(n_features,),
            initializer="ones",
            trainable=self.learn_weights
        )

        # Feature standard deviations (sigma_i) - computed from historical forecasts
        self.feature_stds = self.add_weight(
            name="feature_stds",
            shape=(n_features,),
            initializer="ones",
            trainable=False
        )

    def create_temporal_windows(self, data: tf.Tensor) -> tf.Tensor:
        """
        Create temporal windows from time series data.

        Args:
            data: (n_samples, features)

        Returns:
            windowed_data: (n_windows, window_size, features)
        """
        return tf.signal.frame(data, frame_length=self.window_size, frame_step=1, axis=0)

    def compute_feature_statistics(self, historical_forecasts: tf.Tensor) -> None:
        """
        Compute and update feature standard deviations from historical data

        Args:
            historical_forecasts: (n_historical, time_steps, features)
        """
        # Compute standard deviation across all windows and time steps within windows (finite values only)
        finite = tf.math.is_finite(historical_forecasts)
        stds = tf.cond(tf.reduce_all(finite),
                       lambda: tf.math.reduce_std(historical_forecasts, axis=0),
                       lambda: _nan_std(historical_forecasts, finite))

        # Avoid division by zero
        stds = tf.maximum(stds, 1e-8)
        self.feature_stds.assign(stds)

    def compute_dissimilarity_matrix(
            self,
            current_windows: tf.Tensor,
            historical_windows: tf.Tensor
    ) -> tf.Tensor:
        """
        Compute weighted multivariate Euclidean distance matrix
        Implementation of equation: ||X_t, X_h|| = sum_i (W_i/sigma_i) * sqrt(sum_j (X_i,t+j - X_i,h+j)^2)

        Args:
            current_windows: (n_current_windows, window_size, features)
            historical_windows: (n_historical_windows, window_size, features)

        Returns:
            dissimilarity_matrix: (n_current_windows, n_historical_windows)

        Computed by `_dissimilarity` (XLA).
        """
        weights_normalized = self.feature_weights / self.feature_stds   # W_i / sigma_i
        return _dissimilarity(tf.cast(current_windows, tf.float32), tf.cast(historical_windows, tf.float32),
                              weights_normalized)

    def select_analogs(
            self,
            dissimilarity_matrix: tf.Tensor,
            historical_observations: tf.Tensor
    ) -> tf.Tensor:
        """
        Select top-k analogs based on dissimilarity scores

        Args:
            dissimilarity_matrix: (n_current_windows, n_historical_windows)
            historical_observations: (n_historical_samples, output_features)
            n_historical_windows: Number of windows per historical sample

        Returns:
            analog_ensemble: (n_current_windows, n_analogs, output_features)
        """
        # Get indices of top-k analogs (smallest dissimilarity)
        _, indices = tf.nn.top_k(-dissimilarity_matrix, k=self.n_analogs)

        # Gather corresponding observations
        analog_ensemble = tf.gather(historical_observations, indices)
        return analog_ensemble

    def call(self, inputs: tf.Tensor, training: bool = None) -> tf.Tensor:
        """
        Forward pass of AnEn model with integrated windowing

        param inputs: Dictionary
            - [0] x_t: current forecast (batch_size, time_steps, features)
            - [1] x_h: historical forecasts (n_historical, time_steps, features)
            - [2] y_h: historical observations (n_historical, output_features)
            - [3] n_usable (optional): number of historical windows each current window may use (n_current_windows,)

        Returns:
            analog_ensemble: (n_current_windows, n_analogs, output_features)
        """
        x_t, x_h, y_h = inputs[:3]
        n_usable = tf.cast(inputs[3], tf.int32) if len(inputs) > 3 else None
        tf.debugging.assert_greater_equal(
            x_t.shape[0], self.window_size,
            message=f"current_forecast first dim has to be at least {self.window_size}"
        )

        # Update feature statistics from historical data (rolling archive: rows of the first current window)
        if n_usable is None:
            self.compute_feature_statistics(x_h)
        else:
            self.compute_feature_statistics(x_h[: int(n_usable[0]) + self.window_size - 1])

        # Create temporal windows
        x_t = self.create_temporal_windows(x_t)
        x_h = self.create_temporal_windows(x_h)

        if self.temporal_window:
            # Align historical observations
            y_h = y_h[self.temporal_window:-self.temporal_window]

        # Historical windows with a missing forecast or observation get an infinite dissimilarity
        h_valid = tf.reduce_all(tf.math.is_finite(x_h), axis=[1, 2]) & tf.reduce_all(
            tf.reshape(tf.math.is_finite(y_h), [tf.shape(y_h)[0], -1]), axis=-1)
        h_valid = tf.expand_dims(h_valid, 0)
        positions = tf.range(tf.shape(x_h)[0])[None, :]

        # Dissimilarity (AnEn equation) and analog selection, in chunks of current windows (rows are independent)
        ensembles = []
        for start in range(0, x_t.shape[0], self.chunk_size):
            dissimilarity = self.compute_dissimilarity_matrix(x_t[start:start + self.chunk_size], x_h)
            valid = h_valid
            if n_usable is not None:
                valid = valid & (positions < n_usable[start:start + self.chunk_size, None])
            dissimilarity = tf.where(valid, dissimilarity, tf.constant(np.inf, dtype=dissimilarity.dtype))
            ensembles.append(self.select_analogs(dissimilarity, y_h))
        analog_ensemble = tf.concat(ensembles, axis=0)

        # Squeeze last dim
        analog_ensemble = tf.squeeze(analog_ensemble, axis=-1)

        return analog_ensemble


if __name__ == "__main__":
    # Example usage
    from experiments.data.data_loader import WindDataLoader
    from a2e.io import plotting
    import matplotlib.pyplot as plt

    loader = WindDataLoader()
    observations, forecasts = loader.get_all_data(
        obs_components=["total"],
        fcst_components=["total"]
    )

    key = "WindSpeed"
    forecast_type = "NWP"
    num_current_forecasts = int((forecasts.shape[0] - 8760 * 2) * 0.3)
    location = 0
    temporal_window = 1

    # Set up Data [time, location, variable]
    l_observations=observations[:,location,:]
    l_forecasts=forecasts[:,location,:]

    x_t = l_forecasts[:200]
    x_h = l_forecasts[num_current_forecasts:]
    y_t = l_observations[:200]
    y_h = l_observations[num_current_forecasts:]

    # Create AnEn model
    model = AnEn(
        n_analogs=100,
        temporal_window=temporal_window,
    )
    model.build((x_t.shape, x_h.shape, y_h.shape))

    # Get analog ensemble
    ensemble = model([x_t, x_h, y_h]).numpy()

    # align y_c with ensemble
    if temporal_window:
        y_t = y_t[temporal_window:-temporal_window]
        x_t = x_t[temporal_window:-temporal_window]

    # Ensure float64 due to a bug in plotting right now!
    y_t = y_t.astype("float64")
    x_t = x_t.astype("float64")
    ensemble = ensemble.astype("float64")

    plotting.plot_values(y_t, x_t, ensemble)
    plt.show()