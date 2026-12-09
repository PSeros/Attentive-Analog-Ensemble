from a2e.pipeline.base import *

class MiniA2EPipeline(BaseTrainingPipeline):
    def __init__(self, *args, **kwargs):
        """
        Training data of MiniA2E: every sample carries its query window and its archive (sliding windows).

        Args:
            forecasts: Historical forecast data
            observations: Historical observation data
            config: model configuration
            test_size: Fraction of data to use for testing
        """
        super().__init__(*args, **kwargs)
        self.num_samples = int(self.num_timesteps - self.config.lookback - self.config.time_to_target)
        self.test_size = int(tf.math.ceil(self.num_samples * self.test_size_fraction))
        self.train_size = int(self.num_samples - self.test_size)

        # Run pipeline setup
        self._validate_inputs()
        self._prepare_dataset()

    def _validate_inputs(self):
        """MiniA2E specific assertions"""
        super()._validate_inputs()
        tf.debugging.assert_equal(
            tf.rank(self.forecasts),
            2,
            message="Forecasts must be 2D for MiniA2E models"
        )
        tf.debugging.assert_equal(
            tf.rank(self.observations),
            2,
            message="Observations must be 2D for MiniA2E models"
        )

    def _extract_sample(self, f_data, a_data, i):
        """Sliding window sample i for training MiniA2E: inputs (x_t, x_h, y_h, m_h), target y_t."""
        i = tf.cast(i, tf.int32)
        # Archive: the forecasts are shifted by `foresight` against the values, so that the window ending in
        # row r carries a_data[r - foresight], the value at its target time (same convention as y_t below).
        fs = self.config.foresight
        x_h = f_data[i + fs: i + self.config.lookback + fs]
        y_h = a_data[i: i + self.config.lookback]

        start = i + self.config.lookback + self.config.time_to_target - self.config.seq_len
        end = i + self.config.lookback + self.config.time_to_target
        x_t = f_data[start + 1: end + 1]

        y_t = a_data[end - self.config.foresight]
        m_h = self._archive_mask(i)  # usable archive windows (missing values)
        return (x_t, x_h, y_h, m_h), y_t
