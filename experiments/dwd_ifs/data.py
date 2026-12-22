"""
DWD station observations and ECMWF IFS HRES forecasts at the stations, prepared for training and evaluation.

The dataset file is written by the a2e-data project (scripts/a2e_export.py). Copy it to
experiments/data/dwd_ifs/dwd_ifs_hres.npz or set the environment variable A2E_DWD_IFS_FILE. It holds, for 69
stations and the full hours from 1 January 2017 00 UTC to 31 December 2024 23 UTC:
- observations: 10 m wind speed in m/s, DWD 10-minute mean FF_10 at the full hour, NaN where missing
- forecasts: IFS HRES from the Open-Meteo Historical Forecast API at the nearest grid point, 16 variables
  (wind speed and u/v components at 10 m and 100 m, gusts, 2 m temperature and dew point, mean sea level
  pressure, cloud cover total/low/mid/high, precipitation, shortwave radiation), see `StationData.variables`

Periods of the target times t (UTC):
    archive      2017-2018: the first `lookback` hours (two years) only serve as archive of the first samples
    training     2019-01-01 04:00 to 2022-12-31 23:00
    validation   2023 (early stopping and checkpoint: `test_size` of Api.train)
    test         2024-01-01 00:00 to 2024-12-31 22:00 (evaluation only)
Training uses the data before the test period, so the test period does not enter training, early stopping or
normalization. The normalization statistics are computed from the time steps before the validation period. In the
evaluation, the archive of each test query holds all earlier windows whose value is known at its issue time (rolling
archive: a2e.io.evaluation_split, a2e.io.rolling_archive; experiments/dwd_ifs/evaluation.py).

Missing observations are masked by the a2e package: training samples without target are not used, archive windows
without value get the weight 0 (training) or are removed (evaluation).

Usage:
    data = StationData()
    for station in data.stations_from_argv():                                   # A2E: one model per station
        features, targets, validation_fraction = data.training_inputs(config, station)
        api.train(forecasts=features, observations=targets, test_size=validation_fraction, ...)

    features, targets, validation_fraction = data.training_inputs(config, stations)   # CA2E: (time, stations, ...)

    features, targets, validation_fraction = data.training_inputs(config, station)    # SA2E: (time, d_loc, ...),
                                                    # locations config.location_ids (the station and its neighbours)

    features, targets, split = data.test_split(config, station)                 # evaluation of one station
    queries = data.test_queries(split, station)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import a2e

from .paths import DATA_DIR, PROJECT_ROOT, ModelPathBundle

DWD_IFS_FILE = DATA_DIR / "dwd_ifs" / "dwd_ifs_hres.npz"
DWD_IFS_DIR = PROJECT_ROOT / "dwd_ifs"
TRAINED_MODELS_DIR = DWD_IFS_DIR / "Trained_Models"
EVALUATION_DIR = DWD_IFS_DIR / "evaluation"

VALIDATION_START = "2023-01-01"
TEST_START = "2024-01-01"

# Common test queries of all methods: target observed and complete forecasts in the longest input window
# (seq_len and receptive field 76 of the A2E models)
EVALUATION_WINDOW = SimpleNamespace(seq_len=76, foresight=1, time_to_target=2)

STATION_COLUMNS = ("name", "state", "lat", "lon", "height", "cell_lat", "cell_lon", "cell_elevation",
                   "distance_km", "height_difference_m")


def model_paths(model_type: str, model_name: str, station: str | None = None,
                tag: str | None = None) -> ModelPathBundle:
    """Paths of a trained model in dwd_ifs/Trained_Models/<model type>[/<tag>][/<station>]."""
    directory = TRAINED_MODELS_DIR / model_type
    directory = directory / tag if tag else directory
    directory = directory / station if station is not None else directory
    return {
        "directory": directory,
        "model": directory / f"{model_name}.keras",
        "config": directory / f"{model_name}_config.json",
        "history": directory / f"{model_name}_history.json",
        "evaluation": directory / f"{model_name}_evaluation",
    }


class StationData:
    """
    Forecasts (time, station, variable), observations (time, station, 1), time axis and station table.

    Args:
        path: Dataset file. Default: A2E_DWD_IFS_FILE or experiments/data/dwd_ifs/dwd_ifs_hres.npz.
        variables: Forecast variables in this order, default all of the file.
        validation_start, test_start: First target time of the validation and the test period (UTC).
    """

    def __init__(self, path=None, variables=None, validation_start: str = VALIDATION_START,
                 test_start: str = TEST_START):
        path = Path(path or os.environ.get("A2E_DWD_IFS_FILE", DWD_IFS_FILE))
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: write it with scripts/a2e_export.py of the a2e-data project")
        with np.load(path) as f:
            arrays = {key: f[key] for key in f.files}
        self.path = path
        self.meta = json.loads(str(arrays["meta"]))
        self.time_index = pd.DatetimeIndex(pd.to_datetime(arrays["time"], unit="s", utc=True), name="time")
        available = [str(v) for v in arrays["variables"]]
        self.variables = list(variables) if variables is not None else available
        unknown = sorted(set(self.variables) - set(available))
        if unknown:
            raise ValueError(f"Unknown variables {unknown}; available: {available}")
        self.units = {str(v): str(u) for v, u in zip(available, arrays["units"])}
        columns = [available.index(v) for v in self.variables]
        self.forecasts = arrays["forecasts"][:, :, columns]           # (time, station, variable)
        self.observations = arrays["observations"][:, :, None]        # (time, station, 1)
        self.stations = pd.DataFrame({c: arrays[c] for c in STATION_COLUMNS},
                                     index=pd.Index([str(s) for s in arrays["station_id"]], name="station_id"))
        self.validation_start = pd.Timestamp(validation_start, tz="UTC")
        self.test_start = pd.Timestamp(test_start, tz="UTC")
        if not (self.time_index[0] < self.validation_start < self.test_start <= self.time_index[-1]):
            raise ValueError("The periods do not lie inside the time axis of the dataset.")

    @property
    def station_ids(self) -> list[str]:
        return list(self.stations.index)

    @property
    def n_variables(self) -> int:
        return len(self.variables)

    def position(self, station: str) -> int:
        """Position of a station on the station axis (location index of CA2E)."""
        return self.stations.index.get_loc(str(station))

    def stations_from_argv(self, argv=None) -> list[str]:
        """Station IDs from the command line (e.g. `00298 00342`), default all stations of the dataset."""
        argv = sys.argv[1:] if argv is None else argv
        if not argv:
            return self.station_ids
        unknown = [s for s in argv if s not in self.stations.index]
        if unknown:
            raise SystemExit(f"Stations not in the dataset: {' '.join(unknown)}")
        return list(argv)

    def nearest_stations(self, station: str, n: int) -> list[str]:
        """
        The n stations of the dataset nearest to `station`, nearest first: great-circle distance between their IFS
        grid points (cell_lat, cell_lon), the points of the forecasts.
        """
        if not 0 <= n < len(self.stations):
            raise ValueError(f"{n} neighbours requested, the dataset has {len(self.stations)} stations.")
        distance = self.grid_distances_km(station).drop(str(station))
        return list(distance.sort_values(kind="stable").index[:n])

    def grid_distances_km(self, station: str) -> pd.Series:
        """Great-circle distance in km from the IFS grid point of `station` to the grid points of all stations."""
        lat, lon = np.radians(self.stations["cell_lat"].to_numpy()), np.radians(self.stations["cell_lon"].to_numpy())
        i = self.position(station)
        a = np.sin((lat - lat[i]) / 2) ** 2 + np.cos(lat[i]) * np.cos(lat) * np.sin((lon - lon[i]) / 2) ** 2
        return pd.Series(2 * 6371.0 * np.arcsin(np.sqrt(a)), index=self.stations.index, name="distance_km")

    @staticmethod
    def spatial_locations(config, station: str) -> list[str]:
        """Stations of the location axis of an SA2E model: config.location_ids, the station itself first."""
        ids = config.location_ids
        if not ids or ids[0] != str(station):
            raise ValueError(f"SA2E needs config.location_ids starting with the station {station}, got {ids}.")
        if len(ids) != config.d_loc:
            raise ValueError(f"config.location_ids has {len(ids)} stations, config.d_loc is {config.d_loc}.")
        return list(ids)

    def location_index(self, config, station: str) -> int:
        """Location index of a station in a CA2E model: position in config.location_ids (stations of the training)."""
        if config.location_ids is None:
            return self.position(station)
        if str(station) not in config.location_ids:
            raise ValueError(f"Station {station} is not among the {len(config.location_ids)} stations of the model.")
        return config.location_ids.index(str(station))

    def inputs(self, config, station, end: int | None = None):
        """
        Features and targets (a2e.io.build_features) from the raw rows before `end`, for one station
        (time, d_vars) or for a list of stations (time, stations, d_vars). SA2E (config.model_type): features of the
        stations of config.location_ids (time, d_loc, d_vars), the station itself first, targets of the station
        (time, 1). With an observation channel only if config.d_vars exceeds the number of forecast variables.
        """
        observation_inputs = config.d_vars > self.n_variables
        if getattr(config, "model_type", None) == "SA2E":
            s = [self.position(x) for x in self.spatial_locations(config, station)]
            return a2e.io.build_features(self.forecasts[:end, s], self.observations[:end, s], config,
                                         target_location=0, observation_inputs=observation_inputs)
        s = self.position(station) if isinstance(station, str) else [self.position(x) for x in station]
        return a2e.io.build_features(self.forecasts[:end, s], self.observations[:end, s], config,
                                     observation_inputs=observation_inputs)

    def training_inputs(self, config, station):
        """
        Features and targets for Api.train from the data before the test period, and the validation fraction, for
        one station (A2E, SA2E) or a list of stations (CA2E).

        Sample i of the A2E pipeline has the target time t = i + lookback + 2 time_to_target (raw rows), per
        station. The validation samples are those with t in the validation period. `validation_fraction` gives
        exactly their number as `test_size` of the pipeline: ceil(n_samples * validation_fraction) = n_validation.

        Returns:
            features, targets, validation_fraction
        """
        end = self.time_index.get_loc(self.test_start)
        features, targets = self.inputs(config, station, end=end)
        n_samples = int(features.shape[0]) - config.lookback - config.time_to_target
        target_times = self.time_index[np.arange(n_samples) + config.lookback + 2 * config.time_to_target]
        n_validation = int(np.sum(target_times >= self.validation_start))
        if not 0 < n_validation < n_samples:
            raise ValueError(f"{n_validation} validation samples of {n_samples}: check lookback and the periods.")
        return features, targets, (n_validation - 0.5) / n_samples

    def test_split(self, config, station: str):
        """
        Features and targets of the whole period and the evaluation split of the test period: queries with target
        times from test_start to the last hour with a forecast for t + foresight, static archive before them (the
        rolling archive of the evaluation starts with it: a2e.io.rolling_archive).

        Returns:
            features, targets, a2e.io.EvaluationSplit
        """
        features, targets = self.inputs(config, station)
        first_query_row = self.time_index.get_loc(self.test_start) - config.time_to_target
        test_size = int(features.shape[0]) - first_query_row
        return features, targets, a2e.io.evaluation_split(features, targets, config, test_size)

    def validation_split(self, config, station: str):
        """
        Features and targets of the rows before the test period and the evaluation split of the validation period:
        queries with target times from validation_start to the last hour with a forecast for t + foresight before
        test_start, static archive before them (rolling archive: a2e.io.rolling_archive). Rows of the test period
        are not read.

        Returns:
            features, targets, a2e.io.EvaluationSplit
        """
        features, targets = self.inputs(config, station, end=self.time_index.get_loc(self.test_start))
        first_query_row = self.time_index.get_loc(self.validation_start) - config.time_to_target
        test_size = int(features.shape[0]) - first_query_row
        return features, targets, a2e.io.evaluation_split(features, targets, config, test_size)

    def test_queries(self, split: a2e.io.EvaluationSplit, station: str) -> np.ndarray:
        """
        Positions of the common test queries in `split`: target observed and no missing forecast in the
        EVALUATION_WINDOW.seq_len rows of the query window. ValueError if one of them is not usable in `split`.
        """
        s = self.position(station)
        t = split.target_index                                      # target times (raw rows)
        fs, length = EVALUATION_WINDOW.foresight, EVALUATION_WINDOW.seq_len
        observed = np.isfinite(self.observations[t, s, 0])
        complete = a2e.io.valid_windows(np.isfinite(self.forecasts[:, s]).all(axis=-1), length)
        common = observed & complete[t + fs]
        if not np.all(split.query_valid[common]):
            raise ValueError(f"Station {station}: {np.sum(~split.query_valid[common])} common queries are not "
                             f"usable for this model.")
        return np.flatnonzero(common)
