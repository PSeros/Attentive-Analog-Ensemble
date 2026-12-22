from a2e.pipeline.a2e import *


class SA2EPipeline(A2EPipeline):
    def __init__(self, *args, **kwargs):
        """
        Training data of SA2E: one series with the forecasts of the location and its d_loc - 1 neighbours and the
        values of the location itself. Steps, samples and split as in A2EPipeline; x_s has the shape
        (1, time, d_loc, d_vars). A row counts as complete only if the forecasts of all locations are complete
        (spatial encoder).

        Args:
            forecasts: Historical forecast data (time, d_loc, d_vars)
            observations: Historical observation data of the location (time, 1)
            config: model configuration
            test_size: Fraction of the samples used for testing
        """
        super().__init__(*args, **kwargs)

    def _validate_inputs(self):
        """SA2E specific assertions"""
        BaseTrainingPipeline._validate_inputs(self)
        tf.debugging.assert_equal(
            tf.rank(self.forecasts),
            3,
            message="Forecasts must be 3D for SA2E models"
        )
        tf.debugging.assert_equal(
            tf.rank(self.observations),
            2,
            message="Observations must be 2D for SA2E models"
        )
        tf.debugging.assert_equal(
            tf.shape(self.forecasts)[1],
            self.config.d_loc,
            message="Second dimension of forecasts must match number of d_loc"
        )
