"""
Min-max scaler of the forecasts with fixed minimum and maximum, for DeepAnalogs (PyTorch environment only).

DeepAnalogs.Scalers.MinMaxScaler computes minimum and maximum of each variable in `fit` from all forecasts of the
input file. TrainingPeriodMinMaxScaler has the same interface and transformation, x' = (x - min) / (max - min) per
variable, with the minimum and maximum given at construction (prepare_data.SCALER_FILE: the training period of the
station); `fit` keeps them. It is a TorchScript class like the scaler of DeepAnalogs, so it is saved with the
embedding model and applied in the forward pass with add_cpp_routines = True (embed.py).
"""
import torch


@torch.jit.script
class TrainingPeriodMinMaxScaler:
    """
    Min-max scaler for forecasts [parameters, stations, times, lead times]: minimum and maximum of shape
    [parameters, 1, 1, 1].
    """

    def __init__(self, minimum: torch.Tensor, maximum: torch.Tensor):
        self.min = minimum
        self.max = maximum
        self.diff = maximum - minimum

    def fit(self, x: torch.Tensor):
        assert len(x.shape) == 4
        assert x.size(0) == self.min.size(0)

    def transform(self, x):
        x -= self.min
        x /= self.diff
        return x

    def reverse(self, x):
        x *= self.diff
        x += self.min
        return x

    def __str__(self):
        msg = "A torch MinMax scaler of the training period with\n" + \
              "- min: shape {}\n".format(self.min.shape) + \
              "- max: shape {}".format(self.max.shape)
        return msg
