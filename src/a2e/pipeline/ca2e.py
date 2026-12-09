from a2e.pipeline.a2e import *


class CA2EPipeline(A2EPipeline):
    mask_axes = 2  # masks of missing values per time step and location

    def __init__(self, *args, **kwargs):
        """
        Training data of CA2E: one series per location. Every training step holds the series of `sites_per_step`
        random locations and `batch_size // sites_per_step` random usable training samples of each. Samples as in
        A2EPipeline, split in time per location (`test_size` per location). Inputs of a step:
        (idx, x_s, y_s, m_s, loc), see CA2E.call.

        Args:
            forecasts: Historical forecast data (time, locations, d_vars)
            observations: Historical observation data (time, locations, 1)
            config: model configuration
            test_size: Fraction of the samples (per location) used for testing
        """
        super().__init__(*args, **kwargs)

    def _get_num_series(self) -> int:
        """One series per location"""
        return self.config.max_locations

    def _get_sites_per_step(self) -> int:
        """Number of location series encoded per training step"""
        return self.config.sites_per_step or 1

    def _validate_inputs(self):
        """CA2E specific assertions"""
        BaseTrainingPipeline._validate_inputs(self)
        tf.debugging.assert_equal(
            tf.rank(self.forecasts),
            3,
            message="Forecasts must be 3D for CA2E models"
        )
        tf.debugging.assert_equal(
            tf.rank(self.observations),
            3,
            message="Observations must be 3D for CA2E models"
        )
        tf.debugging.assert_equal(
            tf.shape(self.forecasts)[1],
            self.config.max_locations,
            message="Second dimension of forecasts must match number of max_locations"
        )
        tf.debugging.assert_equal(
            tf.shape(self.observations)[1],
            self.config.max_locations,
            message="Second dimension of observations must match number of max_locations"
        )
        if not 1 <= self.sites_per_step <= self.config.max_locations:
            raise ValueError(f"sites_per_step ({self.sites_per_step}) must lie in 1 ... max_locations "
                             f"({self.config.max_locations}).")
        if self.batch_size % self.sites_per_step:
            raise ValueError(f"batch_size ({self.batch_size}) must be a multiple of sites_per_step "
                             f"({self.sites_per_step}).")

    def _inputs(self, idx, x_s, y_s, m_s, sites):
        """Model inputs of one step, with the location IDs of the series"""
        return idx, x_s, y_s, m_s, tf.cast(sites, tf.int32)
