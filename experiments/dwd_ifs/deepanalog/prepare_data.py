"""
Input data and training configurations of Deep Analog (Hu et al. 2023) on the DWD/IFS dataset, with the DeepAnalogs
package (https://github.com/uga-gaim/DeepAnalog, commit 6544a80). One model per station.

DeepAnalogs reads forecasts [parameters, stations, times, lead times] and observations [parameters, stations, times]
in the NetCDF format of the Parallel Analog Ensemble (PAnEn). It samples its training triplets with reverse analogs:
for each station, lead time and anchor forecast, the forecasts of the search period at the same station and lead time
are sorted by the distance of their observations to the anchor observation. The most similar ones are positives,
negatives are drawn from the rest (fitness proportionate selection). The embedding network is an LSTM over the lead
time window [c - r, c + r] around the anchor lead time c (AnEnDatasetWithTimeWindow, lstm_radius r).

Predictors: the forecast variables of the dataset (16 IFS HRES variables), no observations, as AnEn and A2E.
Windows (WINDOWS): length T = 2r + 1 with the LSTM radius r, each ending with x_{t+1}:
- T3 (r = 1): x_{t-1}, x_t, x_{t+1}, the window of AnEn (experiments/dwd_ifs/evaluation.py).
- T5 (r = 2): x_{t-3} ... x_{t+1}.
- T7 (r = 3): x_{t-5} ... x_{t+1}.
DeepAnalogs takes only odd windows; the window of A2E (seq_len 6: x_{t-4} ... x_{t+1}) lies between T5 and T7.

Mapping of the hourly series onto this structure:
- Predictors per hour u: x_{u-s} with the shift s = r - 1. The window of radius r around the target time t then holds
  x_{t-2r+1} ... x_{t+1}: it ends with the newest forecast of the A2E windows (foresight 1, time_to_target 2,
  a2e.io.build_features). For T3, s = 0.
- Daily pseudo-runs: the run of day d starts r hours before 00 UTC of day d and has 24 + 2r hourly lead times. The
  lead times r ... 23 + r are the window centers 00 ... 23 UTC of day d. DeepAnalogs drops the outer lead times
  (AnEnDatasetWithTimeWindow), so every hour of day d is an anchor exactly once. Reverse analogs are searched at the
  same lead time, i.e. at the same hour of day on the other days.
- Observations: hourly 10 m wind speed y. DeepAnalogs aligns them to run time + lead time, the target time of a
  window. Missing observations (NaN): an anchor without observation gives no triplets (DeepAnalogs warns once per
  anchor and lead time), search entries without observation are sorted last and are never positives or negatives
  (DeepAnalogs.utils.sort_distance, AnEnDataset._select_fitness). Runs with a missing forecast are removed by
  DeepAnalogs (train.py).

Scaling: DeepAnalogs fits a MinMaxScaler on all forecasts of the file. The training runs (experiments/dwd_ifs/
deepanalog/train.py) use the minimum and maximum of each variable over the hourly forecasts of the station before
VALIDATION_START instead (SCALER_FILE), the data of the training period, as the normalization of A2E
(experiments/dwd_ifs/data.py). Forecasts of the validation and test period can lie outside [0, 1].

Periods (target time = run time + lead time of the window center), those of A2E (experiments/dwd_ifs/data.py):
- The files hold only data before the test period: the runs whose lead times all lie before TEST_START and the
  observations before TEST_START. The test period enters neither the triplets nor the scaling.
- Anchors: all runs of the file (T3: target times 2017-01-02 00 UTC ... 2023-12-30 23 UTC; the run of 2023-12-31
  would need x at 2024-01-01 00 UTC). Anchors with a target time before VALIDATION_START are training samples, the
  others validation samples (early stopping and learning rate schedule of train.py).
- Search: the runs whose window centers all lie before VALIDATION_START (T3: 2017-01-02 ... 2022-12-31).

Hyperparameters: REFERENCE holds the values of Hu et al. (2021, arXiv:2103.04530, Sects. 2.2 and 4) and
DeepAnalogs/Examples/example.yaml. GRID varies the window (T3, T5, T7) and the model dimension (LSTM hidden size =
embedding size: 10, 20); all other values are those of REFERENCE. Tuning: every configuration of GRID on
TUNING_STATIONS, the stations of the A2E hyperparameter searches (hparam_search.py); tuning.py selects the
configuration with the lowest mean CRPS on the validation period 2023, with the ensemble size k selected per station.
The final models are the runs of the selected configuration on all stations; on the tuning stations these are the
tuning runs.

Output:
    data/dwd_ifs/deepanalog/observations.nc, forecasts_<window>.nc, scaler.npz      (all stations)
    dwd_ifs/Trained_Models/DeepAnalog/<configuration>/<station>/config.yaml
        tuning runs: all configurations of GRID on TUNING_STATIONS; final runs (once hyperparameters.json exists):
        the selected configuration on all stations
    dwd_ifs/Trained_Models/DeepAnalog/Smoke/<window>/config.yaml    (first tuning station, 1 epoch, 2 % of the
        triplets)
A configuration of a finished run (file `complete`) is never overwritten; a differing new one is reported.

Run from the repository root in the DeepAnalogs environment (see experiments/dwd_ifs/run_deepanalog.sh):
    .venv-deepanalog/bin/python -m experiments.dwd_ifs.deepanalog.prepare_data                  # files, configs
    .venv-deepanalog/bin/python -m experiments.dwd_ifs.deepanalog.prepare_data --configs-only   # configs only
    .venv-deepanalog/bin/python -m experiments.dwd_ifs.deepanalog.prepare_data --list tuning    # run directories
    .venv-deepanalog/bin/python -m experiments.dwd_ifs.deepanalog.prepare_data --list final 00298 00342
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from ..paths import DATA_DIR, PROJECT_ROOT

REPO_ROOT = PROJECT_ROOT.parent
# Dataset file, periods and window convention of StationData (experiments/dwd_ifs/data.py, which needs TensorFlow)
DATASET_FILE = DATA_DIR / "dwd_ifs" / "dwd_ifs_hres.npz"
VALIDATION_START = "2023-01-01"
TEST_START = "2024-01-01"
FORESIGHT = 1
TIME_TO_TARGET = 2

INPUT_DIR = DATA_DIR / "dwd_ifs" / "deepanalog"
OBSERVATION_FILE = INPUT_DIR / "observations.nc"
SCALER_FILE = INPUT_DIR / "scaler.npz"
MODEL_DIR = PROJECT_ROOT / "dwd_ifs" / "Trained_Models" / "DeepAnalog"

WINDOWS = {"T3": 1, "T5": 2, "T7": 3}  # window -> lstm_radius r, window length 2r + 1
HOURS_PER_RUN = 24
OBSERVATION_PARAMETERS = ["wind_speed_10m"]

# Reference hyperparameters. Stated in Hu et al. (2021, arXiv:2103.04530, Sects. 2.2 and 4): LSTM with 20 hidden
# features and 3 layers, final linear layer (20-dimensional embedding), Adam with learning rate 0.005, dropout 0.015,
# early stopping. All other values from DeepAnalogs/Examples/example.yaml, except fitness_num_negative, epochs and
# patience. lstm_radius is set by the window of the configuration.
REFERENCE = {
    "data": {
        "analogs": 21,                    # positives per anchor (most similar observations)
        "fcst_variables": None,           # all forecast variables of the file
        "obs_weights": None,
        "positive_index": None,
        "triplet_sample_prob": 1.0,
        "triplet_sample_method": "fitness",
        "fitness_num_negative": 2,        # negatives per positive: about 2.6 million training triplets per station
        "dataset_margin": "np.nan",       # no filtering of easy triplets
        "preprocess_workers": 8,          # processes for sorting the reverse analogs
        "intermediate_file": "",
        "julian_weight": 0.0,
        "dataset_class": "AnEnDatasetWithTimeWindow",
        "test_complete_sequence": False,
    },
    "model": {
        "dropout": 0.015,
        "lstm_output": 20,
        "lstm_hidden": 20,
        "lstm_layers": 3,
        "linear_layer_last": True,
        "use_conv_lstm": False,
    },
    "train": {
        "optimizer": "Adam",
        "lr": 0.005,
        "lr_decay": 0,
        "train_batch": 1024,
        "test_batch": 1024,
        "epochs": 50,                     # upper limit; early stopping ends the runs
        "scaler_type": "MinMaxScaler",    # replaced by the scaling of the training period (train.py)
        "y_scaler_type": None,
        "train_loaders": 4,
        "test_loaders": 4,
        "use_cpu": False,
        "train_margin": 0.9,
        "use_amsgrad": False,
        "wdecay": 0.001,
        "momentum": 0,
        "patience": 10,                   # longer than the patience (5) of the learning rate schedule in train.py
    },
}


def configuration_name(window: str, hidden: int) -> str:
    return f"{window}_hidden{hidden}"


# Tuning grid: window and model dimension (LSTM hidden size and size of the embedding, the final linear layer).
# T3_hidden20 is REFERENCE with the window of AnEn.
GRID = {configuration_name(window, hidden): {"window": window, "hidden": hidden}
        for window in WINDOWS for hidden in (10, 20)}
REFERENCE_NAME = configuration_name("T3", 20)
# Tuning stations: the stations of the A2E hyperparameter searches (hparam_search.py, searches windows, variables and
# regularization), one per group of the stations sorted by their mean observed wind speed
TUNING_STATIONS = ["04036", "05327", "05347", "05404", "05440", "05877", "06211", "07410"]
SMOKE = {"station": TUNING_STATIONS[0], "epochs": 1, "triplet_sample_prob": 0.02}


def radius(configuration: str) -> int:
    """LSTM radius r of a configuration of GRID."""
    return WINDOWS[GRID[configuration]["window"]]


def overrides(configuration: str) -> dict:
    """Changes of REFERENCE ({group: {key: value}}) of a configuration of GRID."""
    hidden = GRID[configuration]["hidden"]
    return {"model": {"lstm_radius": radius(configuration), "lstm_hidden": hidden, "lstm_output": hidden}}


# ----------------------------------------------------------------------------------------------------------------
# Dataset, periods and windows
# ----------------------------------------------------------------------------------------------------------------

def dataset_path(path=None) -> Path:
    return Path(path or os.environ.get("A2E_DWD_IFS_FILE", DATASET_FILE))


def load_dataset(path=None, arrays: bool = True) -> SimpleNamespace:
    """
    The dataset file as StationData reads it, without TensorFlow: forecasts (time, station, variable), observations
    (time, station), time_index (UTC), station_ids, variables, lat, lon. With arrays=False without forecasts and
    observations.
    """
    path = dataset_path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: write it with scripts/a2e_export.py of the a2e-data project")
    with np.load(path) as f:
        data = SimpleNamespace(
            path=path,
            time_index=pd.DatetimeIndex(pd.to_datetime(f["time"], unit="s", utc=True), name="time"),
            station_ids=[str(s) for s in f["station_id"]],
            variables=[str(v) for v in f["variables"]],
            lat=np.asarray(f["lat"], dtype=np.float64),
            lon=np.asarray(f["lon"], dtype=np.float64),
        )
        if arrays:
            data.forecasts = f["forecasts"]
            data.observations = f["observations"]
    if not (np.diff(posix_seconds(data.time_index)) == 3600).all():
        raise ValueError(f"{path}: the time axis is not continuous hourly.")
    return data


def period_index(time_index: pd.DatetimeIndex, validation_start: str = VALIDATION_START,
                 test_start: str = TEST_START) -> tuple:
    """Raw time indices of the first hour of the validation and of the test period."""
    validation = time_index.get_loc(pd.Timestamp(validation_start, tz="UTC"))
    test = time_index.get_loc(pd.Timestamp(test_start, tz="UTC"))
    return validation, test


def station_positions(station_ids: list, stations) -> list:
    """Positions of `stations` on the station axis of the dataset; SystemExit for unknown IDs."""
    unknown = [s for s in stations if s not in station_ids]
    if unknown:
        raise SystemExit(f"Stations not in the dataset: {' '.join(unknown)}")
    return [station_ids.index(s) for s in stations]


def shift(radius: int) -> int:
    """Shift s of the predictors: the window of radius r around t ends with x_{t+1}."""
    return radius - 1


def n_flts(radius: int) -> int:
    return HOURS_PER_RUN + 2 * radius


def predictors(forecasts: np.ndarray, shift: int = 0) -> np.ndarray:
    """
    Hourly predictors x_{u-shift}, shape (time, stations, variables), NaN where they lie before the data.

    Args:
        forecasts: shape (time, stations, variables).
    """
    series = np.full(forecasts.shape, np.nan, dtype=np.float32)
    series[shift:] = forecasts[:len(forecasts) - shift]
    return series


def scaling(forecasts: np.ndarray, validation_index: int) -> tuple:
    """
    Minimum and maximum of each variable over the hourly forecasts before the raw time index `validation_index` (the
    training period), shape (stations, variables) each; missing values are ignored.

    Args:
        forecasts: shape (time, stations, variables).
    """
    training = np.asarray(forecasts[:validation_index], dtype=np.float32)
    minimum, maximum = np.nanmin(training, axis=0), np.nanmax(training, axis=0)
    if not (maximum > minimum).all():
        raise ValueError("A forecast variable is constant over the training period of a station.")
    return minimum, maximum


def run_starts(hours: np.ndarray, radius: int, end: int) -> np.ndarray:
    """
    Raw time index of lead time 0 of each daily run: 00 UTC of the day minus `radius` hours. Only runs whose shifted
    predictors lie in the data and whose lead times all lie before the raw time index `end`.

    Args:
        hours: hour of day (UTC) of each raw time step.
    """
    hours = np.asarray(hours)
    starts = np.flatnonzero(hours == 0) - radius
    keep = (starts - shift(radius) >= 0) & (starts + n_flts(radius) <= end)
    return starts[keep]


def run_data(series: np.ndarray, starts: np.ndarray, n_lead_times: int) -> np.ndarray:
    """
    Pseudo-runs [parameters, stations, runs, lead times] with data[p, l, k, j] = series[starts[k] + j, l, p].

    Args:
        series: hourly predictors, shape (time, stations, parameters).
    """
    index = starts[:, None] + np.arange(n_lead_times)[None, :]   # (runs, lead times)
    return np.transpose(series[index], (3, 2, 0, 1))


def run_centers(starts: np.ndarray, radius: int) -> np.ndarray:
    """Raw time index of the window centers (target times) of each run, shape (runs, 24)."""
    return starts[:, None] + radius + np.arange(HOURS_PER_RUN)[None, :]


def runs_before(starts: np.ndarray, radius: int, time_index: int) -> np.ndarray:
    """Runs whose window centers all lie before the raw time index `time_index`."""
    return starts[run_centers(starts, radius)[:, -1] < time_index]


def period_runs(starts: np.ndarray, radius: int, validation_index: int) -> dict:
    """Run start indices of the anchors and of the search, and the split (first validation target)."""
    return {"anchors": starts, "search": runs_before(starts, radius, validation_index), "split": validation_index}


def windows(forecasts: np.ndarray, radius: int):
    """
    Windows x_{t-2r+1} ... x_{t+1} of the target times t = 2r + 2 ... T - 2, the windows of the pseudo-runs and the
    windows of a2e.io.evaluation_split with seq_len 2r + 1 (embedding j: target time j + 2r + 2).

    Args:
        forecasts: hourly forecasts of one station, shape (time, variables).
    Returns:
        target_index (windows,), windows (windows, variables, 1, 2r + 1) as DeepAnalogs passes them to the model.
    """
    forecasts = np.asarray(forecasts, dtype=np.float32)
    target_index = np.arange(2 * radius + 2, len(forecasts) - 1)
    x_index = target_index[:, None] + np.arange(-2 * radius + 1, 2)[None, :]    # x_{t-2r+1} ... x_{t+1}
    data = np.transpose(forecasts[x_index], (0, 2, 1))[:, :, None, :]
    return target_index, np.ascontiguousarray(data)


def validation_targets(radius: int, validation_index: int, test_index: int) -> tuple:
    """
    Raw time indices of the archive and the query targets of the hyperparameter selection, as a2e.io.evaluation_split
    of the data before the test period with the validation period as queries: queries VALIDATION_START ...
    TEST_START - 2 h (x_{t+1} before the test period); archive from the first complete window up to the issue time
    of the last query. Rolling archive (rolling_counts): each query uses the archive targets up to its issue time.
    """
    queries = np.arange(validation_index, test_index - FORESIGHT)
    archive = np.arange(2 * radius + 2, queries[-1] - TIME_TO_TARGET + 1)
    return archive, queries


def rolling_counts(archive: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """
    Number of entries of the ascending archive target indices `archive` known at the issue time t - TIME_TO_TARGET
    of each query target t (a2e.io.rolling_archive).
    """
    return np.searchsorted(archive, np.asarray(queries) - TIME_TO_TARGET, side="right")


def posix_seconds(time_index: pd.DatetimeIndex) -> np.ndarray:
    """Seconds since 1970-01-01 UTC, independent of the resolution of the index."""
    return np.asarray((time_index.tz_convert("UTC") - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1))


# ----------------------------------------------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------------------------------------------

def forecast_file(window: str) -> Path:
    return INPUT_DIR / f"forecasts_{window}.nc"


def run_dir(configuration: str, station: str) -> Path:
    return MODEL_DIR / configuration / station


def smoke_dir(window: str) -> Path:
    return MODEL_DIR / "Smoke" / window


def hyperparameters_file() -> Path:
    """Selected hyperparameters, written by tuning.py."""
    return MODEL_DIR / "hyperparameters.json"


def selected_configuration() -> str | None:
    """Name of the configuration selected by tuning.py, None before the selection."""
    path = hyperparameters_file()
    return json.loads(path.read_text())["configuration"] if path.exists() else None


def relative(path) -> str:
    """Path relative to the repository root (the working directory of the runs), else absolute."""
    path = Path(path)
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.as_posix()


def tuning_runs() -> list:
    return [run_dir(name, station) for name in GRID for station in TUNING_STATIONS]


def final_runs(stations) -> list:
    configuration = selected_configuration()
    if configuration is None:
        raise SystemExit(f"No {relative(hyperparameters_file())}: run the selection (tuning.py) first.")
    return [run_dir(configuration, station) for station in stations]


# ----------------------------------------------------------------------------------------------------------------
# Files and configurations
# ----------------------------------------------------------------------------------------------------------------

def write_netcdf(path, data, parameter_names, station_names, xs, ys, times, flts=None):
    """
    PAnEn NetCDF file (forecasts with `flts`, observations without). The dimensions of Data are reversed as in files
    written by PAnEn; DeepAnalogs.AnEnDict transposes them on reading (reverse_data_dimensions=True).

    Args:
        data: forecasts [parameters, stations, times, lead times] or observations [parameters, stations, times].
        times: seconds since 1970-01-01 UTC. flts: lead times in seconds.
    """
    import netCDF4

    path.parent.mkdir(parents=True, exist_ok=True)
    n_chars = max(len(s) for s in list(parameter_names) + list(station_names))
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("num_parameters", len(parameter_names))
        nc.createDimension("num_stations", len(station_names))
        nc.createDimension("num_times", len(times))
        nc.createDimension("num_chars", n_chars)
        dims = ("num_times", "num_stations", "num_parameters")
        if flts is not None:
            nc.createDimension("num_flts", len(flts))
            dims = ("num_flts",) + dims
            var = nc.createVariable("FLTs", "f8", ("num_flts",))
            var.units = "seconds"
            var[:] = flts
        nc.createVariable("Data", "f4", dims)[:] = np.transpose(data)
        for name, values in (("ParameterNames", parameter_names), ("StationNames", station_names)):
            dim = "num_parameters" if name == "ParameterNames" else "num_stations"
            var = nc.createVariable(name, "S1", (dim, "num_chars"))
            var[:] = netCDF4.stringtochar(np.array(values, dtype=f"S{n_chars}"))
        nc.createVariable("Xs", "f8", ("num_stations",))[:] = xs
        nc.createVariable("Ys", "f8", ("num_stations",))[:] = ys
        var = nc.createVariable("Times", "f8", ("num_times",))
        var.units = "seconds since 1970-01-01 00:00:00 UTC"
        var[:] = times


def netcdf_stations(path) -> list:
    import netCDF4

    with netCDF4.Dataset(path) as nc:
        return [s.strip() for s in netCDF4.chartostring(nc["StationNames"][:]).tolist()]


def check_input_stations(station_ids: list):
    """The input files exist and hold the stations of the dataset in its order (station index of the configs)."""
    for path in [OBSERVATION_FILE, SCALER_FILE] + [forecast_file(window) for window in WINDOWS]:
        if not path.exists():
            raise SystemExit(f"{relative(path)} not found: run prepare_data.py without --configs-only.")
        if path == SCALER_FILE:
            with np.load(path) as f:
                stations = [str(s) for s in f["station_ids"]]
        else:
            stations = netcdf_stations(path)
        if stations != station_ids:
            raise SystemExit(f"{relative(path)} holds other stations than the dataset: run prepare_data.py without "
                             f"--configs-only.")


def yaml_value(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".") if value != int(value) else f"{value:.1f}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(yaml_value(v) for v in value) + "]"
    return "'" + str(value).replace("'", "''") + "'"


def config_yaml(groups: dict, header: str) -> str:
    """YAML text of a DeepAnalogs configuration with the groups io, data, model, train."""
    lines = [f"# {line}" if line else "#" for line in header.splitlines()]
    for group, values in groups.items():
        lines += ["", f"{group}:"] + [f"    {key}: {yaml_value(value)}" for key, value in values.items()]
    return "\n".join(lines) + "\n"


def write_config(out: Path, groups: dict, description: str) -> bool:
    """
    Writes out/config.yaml. Keeps the configuration of a finished run (out/complete) and reports a differing new one.
    """
    header = (f"DeepAnalogs configuration: {description}.\n"
              "Written by experiments/dwd_ifs/deepanalog/prepare_data.py; run from the repository root:\n"
              f"    .venv-deepanalog/bin/python -m experiments.dwd_ifs.deepanalog.train {relative(out / 'config.yaml')}")
    text = config_yaml(groups, header)
    path = out / "config.yaml"
    if (out / "complete").exists():
        if path.read_text() != text:
            print(f"Kept the configuration of the finished run {relative(out)}; the new one differs.")
        return False
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return True


def merge(base: dict, changes: dict) -> dict:
    """Copy of the configuration groups `base` with the values of `changes` ({group: {key: value}})."""
    out = copy.deepcopy(base)
    for group, values in changes.items():
        out[group].update(values)
    return out


def machine_settings() -> dict:
    """use_cpu if PyTorch finds no CUDA device, at most 8 processes for sorting the reverse analogs."""
    try:
        import torch
        use_cpu = not torch.cuda.is_available()
    except ImportError:
        use_cpu = False
    return {"use_cpu": use_cpu,
            "preprocess_workers": min(REFERENCE["data"]["preprocess_workers"], os.cpu_count() or 1)}


def run_groups(window: str, hyperparameters: dict, periods: dict, station_index: int, out: Path,
               machine: dict) -> dict:
    groups = {"io": {"out": relative(out), "forecast": relative(forecast_file(window)),
                     "observation": relative(OBSERVATION_FILE), **periods, "save_as_pure_python_module": False}}
    groups.update(copy.deepcopy(hyperparameters))
    groups["data"].update({"preprocess_workers": machine["preprocess_workers"],
                           "obs_stations_index": [station_index], "fcst_stations_index": [station_index]})
    groups["model"]["lstm_radius"] = WINDOWS[window]
    groups["train"]["use_cpu"] = machine["use_cpu"]
    return groups


def write_configs(window: str, periods: dict, station_ids: list, machine: dict):
    """
    Configurations of the window: tuning runs, smoke run and, once hyperparameters.json exists and selects this
    window, the final runs.
    """
    def write(hyperparameters, station, out, description):
        groups = run_groups(window, hyperparameters, periods, station_ids.index(station), out, machine)
        write_config(out, groups, description)

    names = [name for name in GRID if GRID[name]["window"] == window]
    for name in names:
        for station in TUNING_STATIONS:
            write(merge(REFERENCE, overrides(name)), station, run_dir(name, station), f"{name}, station {station}")

    smoke = merge(REFERENCE, {"data": {"triplet_sample_prob": SMOKE["triplet_sample_prob"]},
                              "train": {"epochs": SMOKE["epochs"]}})
    out = smoke_dir(window)
    (out / "complete").unlink(missing_ok=True)
    write(smoke, SMOKE["station"], out, f"{window}, smoke run, station {SMOKE['station']}")

    selected = selected_configuration()
    if selected is None or selected not in names:
        return
    for station in station_ids:
        write(merge(REFERENCE, overrides(selected)), station, run_dir(selected, station),
              f"{selected}, station {station}")
    print(f"{window}: final configurations of {selected} in {relative(MODEL_DIR / selected)}/<station>/config.yaml")


def check_files(window: str, series: np.ndarray, observations: np.ndarray, starts: np.ndarray,
                station_index: int = 0):
    """Reads the files with DeepAnalogs.AnEnDict as train.py does and compares the data of one station."""
    from DeepAnalogs.AnEnDict import AnEnDict

    r = WINDOWS[window]
    forecasts_nc = AnEnDict(str(forecast_file(window)), "Forecasts", stations_index=[station_index])
    observations_nc = AnEnDict(str(OBSERVATION_FILE), "Observations", stations_index=[station_index])
    np.testing.assert_array_equal(forecasts_nc["Data"], run_data(series[:, [station_index]], starts, n_flts(r)))
    aligned = observations_nc.align_observations(forecasts_nc["Times"], forecasts_nc["FLTs"])
    expected = observations[starts[:, None] + np.arange(n_flts(r)), station_index].astype(np.float32)
    np.testing.assert_array_equal(aligned[0, 0], expected)
    print(f"{window}: check with DeepAnalogs.AnEnDict (station index {station_index}): forecasts and aligned "
          f"observations match.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stations", nargs="*", help="with --list final: station IDs (default all)")
    parser.add_argument("--configs-only", action="store_true", help="write only the configurations")
    parser.add_argument("--list", choices=["tuning", "final"], help="print the run directories and exit")
    args = parser.parse_intermixed_args()

    if args.list:
        if args.list == "tuning":
            runs = tuning_runs()
        else:
            station_ids = load_dataset(arrays=False).station_ids
            station_positions(station_ids, args.stations)
            runs = final_runs(args.stations or station_ids)
        print("\n".join(relative(run) for run in runs))
        return
    if args.stations:
        parser.error("station IDs only with --list final")

    data = load_dataset(arrays=not args.configs_only)
    validation_index, test_index = period_index(data.time_index)
    station_positions(data.station_ids, TUNING_STATIONS)
    seconds = posix_seconds(data.time_index)
    machine = machine_settings()

    def fmt(i):
        return data.time_index[i].strftime("%Y/%m/%d %H:%M:%S")

    if args.configs_only:
        check_input_stations(data.station_ids)
    else:
        observations = data.observations[:test_index]
        write_netcdf(OBSERVATION_FILE, observations.T[None].astype(np.float32), OBSERVATION_PARAMETERS,
                     data.station_ids, data.lon, data.lat, seconds[:test_index])
        print(f"Observations: {relative(OBSERVATION_FILE)}  [parameters, stations, times] = "
              f"[1, {len(data.station_ids)}, {test_index}], {fmt(0)} ... {fmt(test_index - 1)}, "
              f"{np.isnan(observations).mean():.2%} missing")
        minimum, maximum = scaling(data.forecasts, validation_index)
        np.savez(SCALER_FILE, minimum=minimum, maximum=maximum, station_ids=np.array(data.station_ids),
                 variables=np.array(data.variables), end=fmt(validation_index))
        print(f"Scaling: {relative(SCALER_FILE)}  minimum and maximum [stations, variables] = {list(minimum.shape)} "
              f"of the forecasts {fmt(0)} ... {fmt(validation_index - 1)}")

    for window, r in WINDOWS.items():
        starts = run_starts(data.time_index.hour, r, end=test_index)
        runs = period_runs(starts, r, validation_index)
        periods = {"anchor_start": fmt(runs["anchors"][0]), "anchor_end": fmt(runs["anchors"][-1]),
                   "split": fmt(runs["split"]),
                   "search_start": fmt(runs["search"][0]), "search_end": fmt(runs["search"][-1])}
        centers = run_centers(runs["anchors"], r)
        search_centers = run_centers(runs["search"], r)
        # sorted_members of DeepAnalogs: index (int64) and distance (float64) per anchor, lead time and search run
        sorting_gb = 16 * len(runs["anchors"]) * n_flts(r) * len(runs["search"]) / 1e9
        print(f"{window}: {len(runs['anchors'])} anchor runs (targets {fmt(centers[0, 0])} ... "
              f"{fmt(centers[-1, -1])}), {len(runs['search'])} search runs (targets {fmt(search_centers[0, 0])} ... "
              f"{fmt(search_centers[-1, -1])}); anchor hours per station {(centers < runs['split']).sum()} training, "
              f"{(centers >= runs['split']).sum()} validation (split {periods['split']}); sorted reverse analogs "
              f"about {sorting_gb:.1f} GB per run")

        if not args.configs_only:
            series = predictors(data.forecasts, shift(r))
            run_values = run_data(series, starts, n_flts(r))
            n_missing = int((~np.isfinite(run_values)).any(axis=(0, 3)).sum())
            write_netcdf(forecast_file(window), run_values, data.variables, data.station_ids, data.lon, data.lat,
                         seconds[starts], flts=3600.0 * np.arange(n_flts(r)))
            print(f"{window}: forecasts {relative(forecast_file(window))}  [parameters, stations, runs, lead times] "
                  f"= {list(run_values.shape)}, {n_missing} runs x stations with a missing forecast (removed by "
                  f"DeepAnalogs)")
            del run_values
        write_configs(window, periods, data.station_ids, machine)

        if not args.configs_only:
            try:
                import DeepAnalogs  # noqa: F401
            except ImportError:
                print("DeepAnalogs is not installed in this environment: check with AnEnDict skipped.")
                continue
            check_files(window, series, data.observations, starts)

    print(f"Configurations in {relative(MODEL_DIR)} (use_cpu {machine['use_cpu']}, preprocess_workers "
          f"{machine['preprocess_workers']}, {len(GRID)} tuning configurations x {len(TUNING_STATIONS)} stations)")
    if selected_configuration() is None:
        print(f"No {relative(hyperparameters_file())} yet (tuning.py): final configurations not written.")


if __name__ == "__main__":
    main()
