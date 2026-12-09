from a2e.pipeline.base import *


def _shift_rows(x, n: int, fill):
    """x[r - n] in row r, `fill` in the first n rows (axis 0)."""
    if n == 0:
        return x
    head = np.full((n,) + x.shape[1:], fill, dtype=x.dtype)
    return np.concatenate([head, x[:-n]], axis=0)


class A2EPipeline(BaseTrainingPipeline):
    def __init__(self, *args, **kwargs):
        """
        Training data of A2E: every step holds whole series and the indices of `batch_size` samples into them.

        Sample i has the query window ending in row end = i + lookback + time_to_target, the target in row
        end - foresight and the archive windows ending in rows i + foresight + seq_len - 1 ... i + foresight +
        lookback - 1, each with the value at its own target time (row of the window end - foresight). Normalization
        and masks of missing values: see BaseTrainingPipeline._prepare_dataset.

        Step inputs (idx, x_s, y_s, m_s), target y_t (see A2E.call):
        - x_s: normalized forecasts of the series; training steps contain only the rows that training samples use
          (`train_span`), test steps the whole series.
        - y_s[:, r]: value of the window ending in row r, m_s[:, r]: that window is usable (`archive_valid`).
        - Training steps: `sites_per_step` random series and `queries_per_site` random usable training samples of each
          (with replacement). One epoch has as many queries as there are usable training samples.
        - Test steps: every usable test sample once per epoch, one series per step, `batch_size` samples per step.

        Args:
            forecasts: Historical forecast data
            observations: Historical observation data
            config: model configuration
            test_size: Fraction of the samples (per series) used for testing
        """
        super().__init__(*args, **kwargs)
        self.num_series = self._get_num_series()
        self.sites_per_step = self._get_sites_per_step()
        self.queries_per_site = max(self.batch_size // self.sites_per_step, 1)

        # Samples are split in time per series: the last `test_size` fraction of each series is the test period
        cfg = self.config
        self.num_samples_per_location = int(self.num_timesteps - cfg.lookback - cfg.time_to_target)
        self.num_test_per_location = int(tf.math.ceil(self.num_samples_per_location * self.test_size_fraction))
        self.num_train_per_location = self.num_samples_per_location - self.num_test_per_location
        self.num_samples = self.num_samples_per_location * self.num_series
        self.test_size = self.num_test_per_location * self.num_series
        self.train_size = self.num_train_per_location * self.num_series

        # Rows used by training samples: query windows up to row n_train - 1 + lookback + time_to_target, archive
        # windows up to row n_train - 2 + lookback + foresight
        self.train_span = self.num_train_per_location + cfg.lookback + max(cfg.time_to_target, cfg.foresight - 1)

        # Usable samples per series, see _prepare_dataset
        self.train_indices_per_series = None
        self.test_indices_per_series = None

        # Run pipeline setup
        self._validate_inputs()
        self._prepare_dataset()

    def _get_num_series(self) -> int:
        """Number of series in the data"""
        return 1

    def _get_sites_per_step(self) -> int:
        """Number of series encoded per training step"""
        return 1

    def _train_time_steps(self) -> int:
        """Number of time steps i with a training sample (per series)."""
        return self.num_train_per_location

    def _validate_inputs(self):
        """A2E specific assertions"""
        super()._validate_inputs()
        tf.debugging.assert_equal(
            tf.rank(self.forecasts),
            2,
            message="Forecasts must be 2D for A2E models"
        )
        tf.debugging.assert_equal(
            tf.rank(self.observations),
            2,
            message="Observations must be 2D for A2E models"
        )

    def _to_series(self, x):
        """(time, ...) -> (1, time, ...); with a location axis (time, locations, ...) -> (locations, time, ...)"""
        x = np.asarray(x)
        return x[None] if self.mask_axes == 1 else np.moveaxis(x, 1, 0)

    def _prepare_dataset(self) -> None:
        """Normalization, masks of missing values and usable samples (BaseTrainingPipeline); series and datasets."""
        f_norm, o_norm = self._normalize()
        self._build_masks()

        # Usable samples per series (positions i on the time axis)
        valid = self._sample_valid().reshape(self.num_samples_per_location, self.num_series)
        n_train = self.num_train_per_location
        self.train_indices_per_series = [np.flatnonzero(valid[:n_train, s]) for s in range(self.num_series)]
        self.test_indices_per_series = [n_train + np.flatnonzero(valid[n_train:, s]) for s in range(self.num_series)]
        self.train_indices = np.concatenate(self.train_indices_per_series)
        self.test_indices = np.concatenate(self.test_indices_per_series)
        empty = [s for s in range(self.num_series)
                 if len(self.train_indices_per_series[s]) == 0 or len(self.test_indices_per_series[s]) == 0]
        if empty:
            raise ValueError(f"Series without usable training or test samples: {empty}")
        if not valid.all():
            print(f"Samples with missing values excluded: {self.train_size - len(self.train_indices)} of "
                  f"{self.train_size} (training), {self.test_size - len(self.test_indices)} of {self.test_size} (test)")

        # Series: forecasts, value and mask of the window ending in each row
        fs = self.config.foresight
        self._x_s = tf.constant(self._to_series(f_norm), tf.float32)                          # (series, time, d_vars)
        self._y_s = tf.constant(self._to_series(_shift_rows(np.asarray(o_norm), fs, 0.0)), tf.float32)  # (.., 1)
        self._m_s = tf.constant(self._to_series(_shift_rows(self.archive_valid, fs, False)))  # (series, time)
        self._f_norm, self._o_norm = f_norm, o_norm

        self.train_dataset = self._create_train_dataset()
        self.test_dataset = self._create_test_dataset()

    def _inputs(self, idx, x_s, y_s, m_s, sites):
        """Model inputs of one step"""
        return idx, x_s, y_s, m_s

    def _create_step(self, x_s, y_s, m_s, sites, i):
        """
        One step from the series `sites` and the sample positions i, shape (len(sites), queries per site).
        Index convention of A2E.call: encoded step j <-> window ending in row j + seq_len - 1.
        """
        cfg = self.config
        x_s, y_s, m_s = tf.gather(x_s, sites), tf.gather(y_s, sites), tf.gather(m_s, sites)
        site = tf.repeat(tf.range(tf.shape(i)[0]), tf.shape(i)[1])           # shape (queries,)
        i = tf.reshape(i, [-1])                                              # shape (queries,)
        end = i + cfg.lookback + cfg.time_to_target                          # row of the query window end
        idx = tf.stack([site, end - cfg.seq_len + 1, i + cfg.foresight], axis=-1)
        y_t = tf.gather_nd(y_s, tf.stack([site, end], axis=-1))[:, 0]       # value of the query window
        return self._inputs(idx, x_s, y_s, m_s, sites), y_t

    def _create_train_dataset(self) -> tf.data.Dataset:
        """Endless training steps: random series and random usable training samples of each."""
        counts = np.array([len(ix) for ix in self.train_indices_per_series])
        table = np.zeros((self.num_series, counts.max()), dtype=np.int32)
        for s, ix in enumerate(self.train_indices_per_series):
            table[s, :len(ix)] = ix
        counts, table = tf.constant(counts, tf.float32), tf.constant(table)
        span = self.train_span
        x_s, y_s, m_s = self._x_s[:, :span], self._y_s[:, :span], self._m_s[:, :span]

        def sample_step(_):
            sites = tf.random.shuffle(tf.range(self.num_series))[:self.sites_per_step]
            u = tf.random.uniform((self.sites_per_step, self.queries_per_site))
            positions = tf.cast(tf.floor(u * tf.gather(counts, sites)[:, None]), tf.int32)
            i = tf.gather(tf.gather(table, sites), positions, batch_dims=1)
            return self._create_step(x_s, y_s, m_s, sites, i)

        ds = tf.data.Dataset.range(1).repeat()
        return ds.map(sample_step, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    def _test_chunks(self):
        """(series, sample positions) of every test step: consecutive usable test samples, `batch_size` per step."""
        return [(s, ix[start: start + self.batch_size])
                for s, ix in enumerate(self.test_indices_per_series)
                for start in range(0, len(ix), self.batch_size)]

    def _create_test_dataset(self) -> tf.data.Dataset:
        """Every usable test sample once per epoch: one series per step."""
        chunks = self._test_chunks()

        def chunk_steps():
            for s, ix in chunks:
                yield np.int32(s), ix.astype(np.int32)

        ds = tf.data.Dataset.from_generator(chunk_steps, output_signature=(
            tf.TensorSpec((), tf.int32), tf.TensorSpec((None,), tf.int32)))
        ds = ds.map(lambda s, ix: self._create_step(self._x_s, self._y_s, self._m_s, s[None], ix[None]),
                    num_parallel_calls=tf.data.AUTOTUNE)
        return ds.repeat().prefetch(tf.data.AUTOTUNE)

    def get_probe_data(self, n: int):
        """
        One fixed step with about `n` usable training samples, evenly spaced over the training samples of
        `sites_per_step` evenly spaced series (normalized like the training data). Used by the TrainingMonitor.

        Returns:
            (inputs, targets) of one step.
        """
        sites = np.unique(np.linspace(0, self.num_series - 1, self.sites_per_step).round().astype(np.int32))
        per_site = max(n // len(sites), 1)
        i = []
        for s in sites:
            ix = self.train_indices_per_series[s]
            i.append(ix[np.linspace(0, len(ix) - 1, per_site).round().astype(np.int64)])
        return self._create_step(self._x_s, self._y_s, self._m_s, tf.constant(sites), tf.constant(np.stack(i),
                                                                                                    tf.int32))

    def get_train_steps(self) -> int:
        """Training steps per epoch: as many queries as usable training samples."""
        return math.ceil(len(self.train_indices) / (self.sites_per_step * self.queries_per_site))

    def get_test_steps(self) -> int:
        """Test steps per epoch: every usable test sample once."""
        return len(self._test_chunks())

    def _create_dataset(self, f_data, a_data, indices=None):
        raise NotImplementedError("A2EPipeline builds whole-series steps, see _create_step.")

    def _extract_sample(self, f_data, a_data, i):
        raise NotImplementedError("A2EPipeline builds whole-series steps, see _create_step.")
