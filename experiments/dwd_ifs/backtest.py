"""
Evaluation of the trained and selected models of the DWD/IFS dataset over the whole series of target times from
2019-01-01 to 2025-12-31, for the course of the scores over the years (e.g. at stations with a drifting relation
between observation and forecast).

Models: the same as in the evaluation of the test period (experiments/dwd_ifs/evaluation.py), unchanged:
    A2E, CA2E    models of a tag (option --tag, default FINAL_TAG), softmax top-k (option --k, default 100)
    AnEn         predictor weights 1, k = 100
    AnEn_FS      predictor weights and k of the forward selection (AnEn_Train.py)
    IFS          raw forecast wind_speed_10m
    Persistence  most recent observation at the issue time
    PeEn         k most recent observations, k from dwd_ifs/evaluation/peen_k_selection.csv (baselines_metrics.py)

Queries: the common queries of evaluation.py (StationData.test_queries) with target times from START on.
Archive: the rolling archive of evaluation.py (option --rolling there) from the first query on: each query uses all
windows whose value is known at its own issue time. The archive starts in 2017 and grows from two years (first query)
to eight years (end of 2025).
Normalization as in the evaluation of the test period: A2E and CA2E use the statistics stored with the model,
AnEn and AnEn_FS the predictor standard deviations of the static test archive (windows before 2025). The values of
2025 therefore equal those of <model>_rolling in evaluation/ (A2E, CA2E, AnEn, AnEn_FS) and of IFS, Persistence and
PeEn; `--summary` compares them.

Periods of the target times (column `period`), with the role of the data for the models:
    training    2019-2023  training targets of A2E and CA2E (in-sample for them)
    validation  2024       early stopping and structure selection of A2E and CA2E, predictor weights and k of
                           AnEn_FS, k of PeEn
    test        2025       not used by any model
AnEn with weights 1, IFS and Persistence have no parameters fitted on the data.

Run from the repository root (inference only; per station about seven times the queries of the test evaluation):
    uv run -m experiments.dwd_ifs.backtest                                   # all models, all stations
    uv run -m experiments.dwd_ifs.backtest 02429 00704 00642                 # these stations
    uv run -m experiments.dwd_ifs.backtest --models AnEn AnEn_FS 02429       # these models
    uv run -m experiments.dwd_ifs.backtest --summary                         # yearly scores of all results
    uv run -m experiments.dwd_ifs.backtest --summary 02429 00704             # with these stations listed singly
Existing per-sample files are skipped (option --overwrite computes them again).

Results:
    dwd_ifs/evaluation/backtest/<model>/<model>_<station>.npz   per sample: time, y, ens_mean, bias, crps, scrps, pit
    dwd_ifs/evaluation/backtest/backtest_yearly.csv             station, model, year, period, n, Bias, RMSE, CRPS,
                                                                SCRPS (--summary)
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import argparse
import json
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import tensorflow as tf
import a2e
from ..evaluation.common import K, METRICS, scores, summary
from .AnEn_Train import paths as anen_fs_paths
from .data import StationData, EVALUATION_DIR, TEST_START, VALIDATION_START
from .evaluation import (ANEN_CHUNK_SIZE, ANEN_WINDOW, anen_test_split, ifs_ensemble, load_api, member_ensemble,
                         model_ensemble, model_label, recent_observations, trained_paths)

START = "2019-01-01"          # first target time: first training target of A2E and CA2E (two years of archive)
FINAL_TAG = "T6_n5_d64"
MODELS = ["AnEn", "AnEn_FS", "A2E", "CA2E", "IFS", "Persistence", "PeEn"]
ARCHIVE_MODELS = ("AnEn", "AnEn_FS", "A2E", "CA2E")   # their test results with the rolling archive: <model>_rolling
BACKTEST_DIR = EVALUATION_DIR / "backtest"
YEARLY_CSV = BACKTEST_DIR / "backtest_yearly.csv"
PEEN_K_CSV = EVALUATION_DIR / "peen_k_selection.csv"


class ReferenceStatisticsAnEn(a2e.model.AnEn):
    """AnEn whose predictor standard deviations come from fixed reference rows (shape (n, features))."""

    def __init__(self, reference, **kwargs):
        super().__init__(**kwargs)
        self.reference = reference

    def compute_feature_statistics(self, historical_forecasts):
        super().compute_feature_statistics(self.reference)


def test_archive_rows(data, settings, station, test_start) -> int:
    """Number of rows up to the newest window of the static archive whose first query has the target time
    `test_start`."""
    start = data.test_start
    data.test_start = test_start
    try:
        _, _, split = data.test_split(settings, station)
    finally:
        data.test_start = start
    return split.last_archive_row + 1


def anen_ensemble(data, station, test_start, weights=None, k: int = K):
    """
    AnEn ensembles of the queries of data.test_split with the rolling archive. The predictor standard deviations
    are those of the static archive of the test period starting at `test_start`, as in evaluation.anen_ensemble.
    """
    features, targets, split, queries = anen_test_split(data, station)
    settings = SimpleNamespace(**ANEN_WINDOW, d_vars=data.n_variables)
    reference = features[: test_archive_rows(data, settings, station, test_start)]
    window = ANEN_WINDOW["foresight"]
    inputs = a2e.io.anen_inputs(features, targets, split, temporal_window=window, rolling=True)
    model = ReferenceStatisticsAnEn(reference, n_analogs=k, temporal_window=window, chunk_size=ANEN_CHUNK_SIZE)
    model.build(tuple(x.shape for x in inputs))
    if weights is not None:
        model.feature_weights.assign(np.asarray(weights, dtype=np.float32))
    return member_ensemble(tf.gather(model(inputs), queries), split, queries)


def anen_fs_selection(data, station):
    """Predictor weights (order of data.variables) and k of the forward selection, None without selection."""
    path = anen_fs_paths(station)["json"]
    if not path.exists():
        return None
    selection = json.loads(path.read_text())
    if sorted(selection["weights"]) != sorted(data.variables):
        raise SystemExit(f"Station {station}: the predictors of {path} differ from those of the dataset.")
    return [selection["weights"][v] for v in data.variables], selection["k"]


def peen_k() -> int:
    if not PEEN_K_CSV.exists():
        raise SystemExit(f"{PEEN_K_CSV} not found: run experiments.dwd_ifs.baselines_metrics first.")
    return int(pd.read_csv(PEEN_K_CSV, index_col=0)["CRPS_validation"].idxmin())


def per_sample_path(label: str, station: str):
    return BACKTEST_DIR / label / f"{label}_{station}.npz"


def save(label, station, data, ensemble) -> dict:
    """Per-sample scores of `ensemble` (SCRPS NaN for one member) into the backtest folder; returns the means."""
    sample_scores = scores(ensemble, pit_seed=data.position(station))
    if ensemble.values.shape[-1] == 1:
        sample_scores["scrps"] = np.full_like(sample_scores["scrps"], np.nan)
    path = per_sample_path(label, station)
    path.parent.mkdir(parents=True, exist_ok=True)
    times = data.time_index[ensemble.target_index].tz_localize(None).values.astype("datetime64[s]")
    np.savez(path, time=times, **sample_scores)
    return summary(sample_scores)


def run(stations, models, tag, k, overwrite):
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    data = StationData()
    test_start = data.test_start
    data.test_start = pd.Timestamp(START, tz="UTC")   # queries of StationData.test_split from START on
    labels = {m: model_label(m, tag, k) if m in ("A2E", "CA2E") else m for m in models}
    ca2e_api = None
    if "CA2E" in models:
        paths = trained_paths("CA2E", tag)
        if paths is None:
            raise SystemExit(f"No trained CA2E model with tag {tag}.")
        ca2e_api = load_api(paths)
    k_peen = peen_k() if "PeEn" in models else None

    for station in data.stations_from_argv(stations):
        for model in models:
            label = labels[model]
            if per_sample_path(label, station).exists() and not overwrite:
                print(f"Station {station}, {label}: exists, skipped")
                continue
            start = time.perf_counter()
            if model == "A2E":
                paths = trained_paths("A2E", tag, station)
                if paths is None:
                    print(f"Station {station}, {label}: no trained model, skipped")
                    continue
                ensemble = model_ensemble(load_api(paths), data, station, k, rolling=True)
            elif model == "CA2E":
                if station not in ca2e_api.config.location_ids:
                    print(f"Station {station}, {label}: not among the stations of the CA2E model, skipped")
                    continue
                ensemble = model_ensemble(ca2e_api, data, station, k, rolling=True)
            elif model == "AnEn":
                ensemble = anen_ensemble(data, station, test_start)
            elif model == "AnEn_FS":
                selection = anen_fs_selection(data, station)
                if selection is None:
                    print(f"Station {station}, {label}: no forward selection, skipped")
                    continue
                ensemble = anen_ensemble(data, station, test_start, weights=selection[0], k=selection[1])
            else:
                _, _, split, queries = anen_test_split(data, station)
                members = recent_observations(data, station, split.target_index[queries], k_peen or 1)
                ensemble = member_ensemble(members[:, :1] if model == "Persistence" else members, split, queries)
                if model == "IFS":
                    ensemble = ifs_ensemble(data, station, ensemble)
            means = save(label, station, data, ensemble)
            print(f"Station {station}, {label} ({len(ensemble.queries)} queries, {time.perf_counter() - start:.0f} s)"
                  " - " + ", ".join(f"{m}: {means[m]:.4f}" for m in METRICS))


def period(year: int) -> str:
    validation, test = pd.Timestamp(VALIDATION_START).year, pd.Timestamp(TEST_START).year
    return "test" if year >= test else "validation" if year >= validation else "training"


def yearly_scores() -> pd.DataFrame:
    """Station means per year of all per-sample files in the backtest folder."""
    rows = []
    for path in sorted(BACKTEST_DIR.glob("*/*.npz")):
        label = path.parent.name
        station = path.stem[len(label) + 1:]
        with np.load(path) as f:
            frame = pd.DataFrame({key: f[key] for key in ("bias", "crps", "scrps")},
                                 index=pd.DatetimeIndex(f["time"]))
        for year, group in frame.groupby(frame.index.year):
            sample_scores = {key: group[key].to_numpy() for key in group}
            rows.append({"station": station, "model": label, "year": year, "period": period(year), "n": len(group),
                         **summary(sample_scores)})
    return pd.DataFrame(rows)


def check_test_period(table: pd.DataFrame):
    """Largest difference of the per-sample CRPS in 2025 to the evaluation of the test period."""
    for label in sorted(table.model.unique()):
        reference = f"{label}_rolling" if label.split("_")[0] in ARCHIVE_MODELS else label
        differences = []
        for station in sorted(table.station[table.model == label].unique()):
            other = EVALUATION_DIR / reference / "per_sample" / f"{reference}_{station}.npz"
            if not other.exists():
                continue
            with np.load(per_sample_path(label, station)) as f, np.load(other) as g:
                mine = pd.Series(f["crps"], index=f["time"])
                theirs = pd.Series(g["crps"], index=g["time"])
            common = mine.index.intersection(theirs.index)
            differences.append(float(np.max(np.abs(mine[common] - theirs[common]))) if len(common) else np.nan)
        if differences:
            print(f"  {label:24s} vs {reference:28s} {len(differences):3d} stations, max |dCRPS| "
                  f"{np.nanmax(differences):.2e}")
        else:
            print(f"  {label:24s} no results of {reference} in {EVALUATION_DIR}")


def report(stations):
    table = yearly_scores()
    if table.empty:
        raise SystemExit(f"No results in {BACKTEST_DIR}.")
    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(YEARLY_CSV, index=False)
    pd.set_option("display.width", 200)
    complete = table.groupby("station").model.nunique() == table.model.nunique()
    common = complete[complete].index
    for metric in ("CRPS", "Bias"):
        mean = table[table.station.isin(common)].pivot_table(index="model", columns="year", values=metric)
        print(f"\n{metric}, mean over the {len(common)} stations with results of all models")
        print(mean.round(3).to_string())
    for station in stations:
        part = table[table.station == station]
        if part.empty:
            print(f"\nStation {station}: no results")
            continue
        for metric in ("CRPS", "Bias"):
            print(f"\n{metric}, station {station}")
            print(part.pivot_table(index="model", columns="year", values=metric).round(3).to_string())
    print("\nTest period 2025 against the evaluation of the test period:")
    check_test_period(table)
    print(f"\nWritten to {YEARLY_CSV}")


def main():
    parser = argparse.ArgumentParser(description="Evaluation of the fixed models over the target times from "
                                                 f"{START} on, with the rolling archive.")
    parser.add_argument("stations", nargs="*", help="station IDs, default all stations")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS, help="models, default all")
    parser.add_argument("--tag", default=FINAL_TAG, help=f"tag of the A2E and CA2E models, default {FINAL_TAG}")
    parser.add_argument("--k", type=int, default=K, help=f"ensemble members of A2E and CA2E, default {K}")
    parser.add_argument("--overwrite", action="store_true", help="compute existing per-sample files again")
    parser.add_argument("--summary", action="store_true",
                        help="yearly scores of all results (stations: listed singly)")
    args = parser.parse_args()
    if args.summary:
        report(args.stations)
    else:
        run(args.stations, args.models, args.tag, args.k, args.overwrite)


if __name__ == "__main__":
    main()
