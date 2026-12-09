import math
import numpy as np
import tensorflow as tf
from abc import ABC, abstractmethod
from a2e.io.config import ModelConfig
from a2e.io.data import finite_rows, valid_windows, window_length


def _complete_rows(x: tf.Tensor) -> tf.Tensor:
    """
    Vectors along the last axis of `x` without missing values, shape (n, 1, ..., last axis) with the rank of `x`;
    `x` itself if it is complete. The rank is kept because the normalizer stores its statistics in the broadcast
    shape of its input (A2E (1, F), CA2E/SA2E (1, 1, F)).
    """
    complete = tf.reduce_all(tf.math.is_finite(x), axis=-1)
    if bool(tf.reduce_all(complete)):
        return x
    rows = tf.boolean_mask(x, complete)
    return tf.reshape(rows, [-1] + [1] * (len(x.shape) - 2) + [x.shape[-1]])


def _fill_missing(x: tf.Tensor) -> tf.Tensor:
    """Placeholder 0 for missing values (NaN)."""
    return tf.where(tf.math.is_finite(x), x, tf.zeros_like(x))


class BaseTrainingPipeline(ABC):
    # Leading axes of the data with one mask entry each: 1 -> (time,), 2 -> (time, locations) (CA2E)
    mask_axes = 1

    def __init__(
            self,
            forecasts: tf.Tensor,
            observations: tf.Tensor,
            config: ModelConfig,
            test_size: float,
            batch_size: int,):
        """
        Base class for TrainingPipelines used to supply a dataset for training.

        Missing values (NaN) are allowed in forecasts and observations, see `_prepare_dataset`.

        Args:
            forecasts (np.ndarray): Historical forecast data.
            observations (np.ndarray): Historical observation data.
            config (ModelConfig): model configuration.
            test_size (float): Fraction of data to use for testing.
        """
        self.forecasts = tf.cast(forecasts, dtype=tf.float32)
        self.observations = tf.cast(observations, dtype=tf.float32)
        self.test_size_fraction = test_size
        self.num_timesteps = self.forecasts.shape[0]
        self.config = config
        self.batch_size = batch_size
        self.train_size = None      # samples of the training period (with and without missing values)
        self.test_size = None       # samples of the test period (with and without missing values)
        self.train_indices = None   # usable samples of the training period
        self.test_indices = None    # usable samples of the test period

        # Initialize datasets
        self.train_dataset = None
        self.test_dataset = None
        self.full_dataset = None
        self._f_norm = None
        self._o_norm = None

        # Masks of missing values, shape (time,) or (time, locations), see _prepare_dataset
        self.window_valid = None
        self.value_valid = None
        self.archive_valid = None
        self._archive_valid = None

        # Initialize Normalizer
        self.f_normalizer = tf.keras.layers.Normalization()
        self.o_normalizer = tf.keras.layers.Normalization()

    def _prepare_dataset(self) -> None:
        """
        Adapts the normalizers, builds the masks of missing values, selects the usable samples and builds the
        datasets.

        Normalization: the statistics are computed from the rows before the validation period
        (`_normalization_rows`), on the rows without missing values. After the normalization, missing values are set
        to 0 (placeholder).

        Missing values (NaN):
        - `window_valid[r]`: the `window_length(config)` rows up to row r have no missing value.
          `value_valid[r]`: the value of row r is observed.
          `archive_valid[r]`: the archive window with the value of row r (ending in row r + foresight) is usable.
        - Each sample carries the archive mask m_h = archive_valid[i : i + lookback]; the cross-attention gives the
          masked archive windows the weight 0, so the placeholders do not reach the loss.
        - Only samples with a valid query window, an observed target and at least one usable archive window are used
          (`train_indices`, `test_indices`). The split into training and test period does not change.
        Without missing values, all masks are True and all samples are used.
        """
        full_f_norm, full_o_norm = self._normalize()
        self._build_masks()
        self._select_samples()

        # Create sequential dataset
        self._f_norm, self._o_norm = full_f_norm, full_o_norm
        self.full_dataset = self._create_dataset(full_f_norm, full_o_norm)

        # Split, batch and prefetch datasets
        train_dataset = self._create_dataset(full_f_norm, full_o_norm, indices=self.train_indices).repeat()
        self.train_dataset = train_dataset.batch(self.batch_size).prefetch(tf.data.AUTOTUNE)

        test_dataset = self._create_dataset(full_f_norm, full_o_norm, indices=self.test_indices).repeat()
        self.test_dataset = test_dataset.batch(self.batch_size).prefetch(tf.data.AUTOTUNE)

    def _train_time_steps(self) -> int:
        """Number of time steps i with a training sample (A2E, SA2E: one sample per time step)."""
        return self.train_size

    def _normalization_rows(self) -> int:
        """
        Number of rows for the normalization statistics: the rows up to the target of the last training sample, i.e.
        the time steps before the validation period. The last training sample i = n - 1 (n = `_train_time_steps`)
        has its query window ending in row end = n - 1 + lookback + time_to_target and its target in row
        end - foresight (features: forecast for the target time; targets: the target value).
        """
        cfg = self.config
        return self._train_time_steps() + cfg.lookback + cfg.time_to_target - cfg.foresight

    def _normalize(self):
        """
        Adapts the normalizers on the complete rows before the validation period, stores their statistics in the
        config and returns the normalized forecasts and observations (placeholder 0 for missing values).
        """
        rows = self._normalization_rows()
        self.f_normalizer.adapt(_complete_rows(self.forecasts[:rows]))
        self.o_normalizer.adapt(_complete_rows(self.observations[:rows]))

        # Normalize full dataset, placeholder 0 for missing values
        full_f_norm = _fill_missing(self.f_normalizer(self.forecasts))
        full_o_norm = _fill_missing(self.o_normalizer(self.observations))

        # Store normalization parameters in config
        self.config.forecast_normalizer_mean = self.f_normalizer.mean.numpy().tolist()
        self.config.forecast_normalizer_variance = self.f_normalizer.variance.numpy().tolist()
        self.config.observation_normalizer_mean = self.o_normalizer.mean.numpy().tolist()
        self.config.observation_normalizer_variance = self.o_normalizer.variance.numpy().tolist()
        return full_f_norm, full_o_norm

    def _build_masks(self) -> None:
        """Masks of missing values `window_valid`, `value_valid`, `archive_valid`, see `_prepare_dataset`."""
        time_steps = self.forecasts.shape[0]
        fs = self.config.foresight
        self.window_valid = valid_windows(finite_rows(self.forecasts, self.mask_axes), window_length(self.config))
        self.value_valid = finite_rows(self.observations, self.mask_axes)
        self.archive_valid = np.zeros_like(self.value_valid)
        self.archive_valid[:time_steps - fs] = self.window_valid[fs:] & self.value_valid[:time_steps - fs]
        self._archive_valid = tf.constant(self.archive_valid)

    def _select_samples(self) -> None:
        """Usable samples of the training and the test period (`train_indices`, `test_indices`)."""
        valid = self._sample_valid().reshape(-1)
        self.train_indices = np.flatnonzero(valid[:self.train_size])
        self.test_indices = self.train_size + np.flatnonzero(valid[self.train_size:])
        if len(self.train_indices) == 0 or len(self.test_indices) == 0:
            raise ValueError(f"No usable samples: {len(self.train_indices)} for training, "
                             f"{len(self.test_indices)} for testing.")
        if not valid.all():
            print(f"Samples with missing values excluded: {self.train_size - len(self.train_indices)} of "
                  f"{self.train_size} (training), {self.test_size - len(self.test_indices)} of {self.test_size} (test)")

    def _sample_valid(self) -> np.ndarray:
        """
        Usable samples, shape (samples per location[, locations]): the query window ending in row
        end = i + lookback + time_to_target is valid, its target value[end - foresight] is observed, and at least one
        archive window used by the model (positions seq_len - 1 ... lookback - 1 of the sample) is usable.
        """
        cfg = self.config
        n = self.num_timesteps - cfg.lookback - cfg.time_to_target
        i = np.arange(n)
        end = i + cfg.lookback + cfg.time_to_target
        query = self.window_valid[end] & self.value_valid[end - cfg.foresight]
        # counts[j]: usable archive windows with value rows < j
        counts = np.concatenate([np.zeros_like(self.archive_valid[:1], dtype=np.int64),
                                 np.cumsum(self.archive_valid, axis=0)])
        archive = counts[i + cfg.lookback] - counts[i + cfg.seq_len - 1] > 0
        return query & archive

    def _archive_mask(self, i, loc=None) -> tf.Tensor:
        """Archive mask m_h of the sample at time i, shape (lookback,), True for usable archive windows."""
        m_h = self._archive_valid[i: i + self.config.lookback]
        return m_h if loc is None else m_h[:, loc]

    def get_train_data(self) -> tf.data.Dataset:
        """Get training dataset."""
        return self.train_dataset

    def get_test_data(self) -> tf.data.Dataset:
        """Get test dataset."""
        return self.test_dataset

    def get_probe_data(self, n: int):
        """
        One fixed batch of `n` usable training samples, evenly spaced over the training period (normalized like the
        training data). Used to monitor attention weights and gradients during training.

        Returns:
            (inputs, targets) of one batch.
        """
        positions = np.unique(np.linspace(0, len(self.train_indices) - 1, n).round().astype(np.int64))
        dataset = self._create_dataset(self._f_norm, self._o_norm, indices=self.train_indices[positions])
        return next(iter(dataset.batch(len(positions))))

    def get_train_steps(self) -> int:
        """Get the number of training steps per epoch."""
        return math.ceil(len(self.train_indices) / self.batch_size)

    def get_test_steps(self) -> int:
        """Get the number of test steps per epoch."""
        return math.ceil(len(self.test_indices) / self.batch_size)

    @abstractmethod
    def _validate_inputs(self):
        # General assertions; missing values are NaN, Inf is not allowed
        tf.debugging.assert_equal(tf.reduce_any(tf.math.is_inf(self.forecasts)), False,
                                  message="Inf in forecasts (missing values have to be NaN)")
        tf.debugging.assert_equal(tf.reduce_any(tf.math.is_inf(self.observations)), False,
                                  message="Inf in observations (missing values have to be NaN)")
        tf.debugging.assert_equal(
            tf.shape(self.forecasts)[0],
            tf.shape(self.observations)[0],
            message="Forecasts and observations must have same length"
        )
        tf.debugging.assert_equal(
            tf.shape(self.forecasts)[-1],
            self.config.d_vars,
            message="Last dimension of forecasts must match number of Features"
        )
        tf.debugging.assert_equal(
            tf.shape(self.observations)[-1],
            1,
            message="Last dimension of observations must be 1"
        )

    def _create_dataset(self, f_data, a_data, indices=None) -> tf.data.Dataset:
        """Index-based dataset over all samples (sample order 0 ... num_samples-1) or over the given indices."""
        if indices is None:
            ds = tf.data.Dataset.range(tf.cast(self.num_samples, tf.int64))  # has to be tf.int64
        else:
            ds = tf.data.Dataset.from_tensor_slices(tf.constant(indices, dtype=tf.int64))
        return ds.map(
            lambda i: self._extract_sample(f_data, a_data, i),
            num_parallel_calls=tf.data.AUTOTUNE
        ).prefetch(tf.data.AUTOTUNE)

    @abstractmethod
    def _extract_sample(self, f_data, a_data, i):
        """Returns (inputs, target) of sample i; the last input is the archive mask m_h (`_archive_mask`)."""
        pass
