"""
Training of one Deep Analog run: DeepAnalogs.train (the command deep_analogs_train) with the scaling of the forecasts
from the training period.

DeepAnalogs.train fits its MinMaxScaler on all forecasts of the input file (2017-2023, with the validation period).
This script replaces the scaler class by scaler.TrainingPeriodMinMaxScaler with the minimum and maximum of the
station from prepare_data.SCALER_FILE (forecasts before the validation period) and runs DeepAnalogs.train unchanged.

Run from the repository root in the DeepAnalogs environment (run_deepanalog.sh does this for every run):
    .venv-deepanalog/bin/python -m experiments.dwd_ifs.deepanalog.train <run directory>/config.yaml
"""
import sys
import numpy as np
import torch
from DeepAnalogs import Scalers
from DeepAnalogs import train as deep_analogs_train
from DeepAnalogs.utils import read_yaml
from .prepare_data import SCALER_FILE, relative
from .scaler import TrainingPeriodMinMaxScaler


def training_scaler(config: dict):
    """Factory of the scaler of the station of `config`: called by DeepAnalogs.train as ScalerClass()."""
    if config["train"]["scaler_type"] != "MinMaxScaler":
        raise SystemExit(f"scaler_type {config['train']['scaler_type']}: only MinMaxScaler is replaced.")
    if config["data"]["fcst_variables"] is not None:
        raise SystemExit("fcst_variables: the scaling covers all forecast variables of the file.")
    station_index = config["data"]["fcst_stations_index"]
    if len(station_index) != 1:
        raise SystemExit("One station per run.")
    with np.load(SCALER_FILE) as f:
        minimum = torch.tensor(f["minimum"][station_index[0]], dtype=torch.float32)
        maximum = torch.tensor(f["maximum"][station_index[0]], dtype=torch.float32)
        station, end = str(f["station_ids"][station_index[0]]), str(f["end"])
    print(f"Scaling: minimum and maximum of the forecasts of station {station} before {end} "
          f"({relative(SCALER_FILE)})")
    shape = (-1, 1, 1, 1)
    return lambda: TrainingPeriodMinMaxScaler(minimum.reshape(shape), maximum.reshape(shape))


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m experiments.dwd_ifs.deepanalog.train <config.yaml>")
    Scalers.MinMaxScaler = training_scaler(read_yaml(sys.argv[1]))
    sys.argv = ["deep_analogs_train", sys.argv[1]]
    deep_analogs_train.main()


if __name__ == "__main__":
    main()
