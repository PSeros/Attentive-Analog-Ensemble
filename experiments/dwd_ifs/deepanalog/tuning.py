"""
Selection of the Deep Analog hyperparameters from the tuning runs (prepare_data.GRID: window x model dimension on
prepare_data.TUNING_STATIONS) on the validation period 2023 of the DWD/IFS dataset.

- Tuning runs: the periods of the final runs (prepare_data): training anchors 2017-2022, validation anchors 2023
  (early stopping, learning rate schedule), search 2017-2022.
- Model: the epoch with the lowest validation loss.
- Queries: the common queries (target observed, complete forecasts in the EVALUATION_SEQ_LEN rows of the query
  window, as StationData.test_queries) with target times 2023-01-01 00 UTC ... 2023-12-31 22 UTC.
- Archive (rolling): for each query all earlier windows whose value is known at its issue time, without windows with
  a missing observation or forecast (prepare_data.validation_targets and rolling_counts, as a2e.io.evaluation_split
  and a2e.io.rolling_archive).
- Ensemble: the k nearest embeddings (Euclidean distance), equal weights, for each k in K_GRID.
- Scores: Bias, RMSE of the ensemble mean, CRPS, SCRPS (as a2e.metrics, tests/test_dwd_ifs_deepanalog.py).
- Selection: for each configuration and station the k with the lowest CRPS, as the evaluation with k selected on the
  validation period (deepanalog_metrics.py --k station, experiments/dwd_ifs/evaluation.py); the configuration with the
  lowest mean of these CRPS over the tuning stations.

The test period 2024 is used neither for training nor for the selection.

Output:
    dwd_ifs/Trained_Models/DeepAnalog/tuning_scores.csv      scores per configuration, station and k
    dwd_ifs/Trained_Models/DeepAnalog/hyperparameters.json   selected configuration (input of prepare_data)

Run from the repository root in the DeepAnalogs environment, after all tuning runs:
    .venv-deepanalog/bin/python -m experiments.dwd_ifs.deepanalog.tuning
"""
import argparse
import json
import numpy as np
import pandas as pd
from .prepare_data import (FORESIGHT, GRID, MODEL_DIR, REFERENCE_NAME, TUNING_STATIONS, hyperparameters_file,
                           load_dataset, period_index, radius, relative, rolling_counts, run_dir, station_positions,
                           validation_targets)

# Candidates of the ensemble size k selected on the validation period: K_GRID of experiments/dwd_ifs/evaluation.py
# (TensorFlow environment), the k candidates of AnEn_FS
K_GRID = [10, 20, 30, 50, 75, 100, 150, 200, 300, 400]
# Length of the query window of the common queries: EVALUATION_WINDOW.seq_len of experiments/dwd_ifs/data.py
EVALUATION_SEQ_LEN = 76
METRICS = ["Bias", "RMSE", "CRPS", "SCRPS"]


def nearest_neighbours(query: np.ndarray, archive: np.ndarray, values: np.ndarray, k: int,
                       chunk: int = 512, n_usable: np.ndarray | None = None) -> np.ndarray:
    """
    Values of the k archive entries with the smallest Euclidean distance to each query, nearest first, shape
    (n_queries, k). `n_usable` (rolling archive): query i uses only the first n_usable[i] archive entries (at least k).
    """
    query, archive = np.asarray(query, dtype=np.float64), np.asarray(archive, dtype=np.float64)
    if n_usable is not None and np.min(n_usable) < k:
        raise ValueError(f"A query has fewer than k = {k} usable archive entries.")
    archive_sq = np.sum(archive ** 2, axis=1)
    positions = np.arange(len(archive))
    out = np.empty((len(query), k), dtype=np.asarray(values).dtype)
    for start in range(0, len(query), chunk):
        q = query[start:start + chunk]
        distance = np.sum(q ** 2, axis=1)[:, None] + archive_sq[None, :] - 2.0 * q @ archive.T
        if n_usable is not None:
            distance[positions[None, :] >= np.asarray(n_usable[start:start + chunk])[:, None]] = np.inf
        index = np.argpartition(distance, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(distance, index, axis=1), axis=1, kind="stable")
        out[start:start + chunk] = values[np.take_along_axis(index, order, axis=1)]
    return out


def scores(members: np.ndarray, y: np.ndarray) -> dict:
    """Equally weighted members (n, k) and targets (n,) -> Bias, RMSE (ensemble mean), CRPS, SCRPS."""
    k = members.shape[1]
    ms = np.sort(members, 1).astype(np.float64)
    i = np.arange(1, k + 1)
    spread = (2.0 / k ** 2) * (ms * (2 * i - k - 1)).sum(1)    # E|X - X'|
    error = np.abs(ms - y[:, None]).mean(1)                      # E|X - y|
    e = ms.mean(1) - y
    spread_g = spread + 1e-8
    return {"Bias": e.mean(), "RMSE": np.sqrt((e ** 2).mean()), "CRPS": (error - 0.5 * spread).mean(),
            "SCRPS": (error / spread_g + 0.5 * np.log(spread_g)).mean()}


def usable(target: np.ndarray, observations: np.ndarray, embeddings: np.ndarray, first_target: int) -> np.ndarray:
    """Targets with an observed value and a complete window (finite embedding)."""
    return np.isfinite(observations[target]) & np.isfinite(embeddings[target - first_target]).all(axis=1)


def complete_windows(row_valid: np.ndarray, length: int) -> np.ndarray:
    """a2e.io.valid_windows: True for the rows r in which a window of `length` rows with valid rows ends."""
    invalid = np.cumsum(~np.asarray(row_valid, dtype=bool), axis=0)
    before = np.zeros_like(invalid)
    before[length:] = invalid[:-length]
    return (invalid - before) == 0


def common_queries(queries: np.ndarray, observations: np.ndarray, forecasts: np.ndarray) -> np.ndarray:
    """
    The common queries among the targets `queries` (StationData.test_queries): target observed and no missing
    forecast in the EVALUATION_SEQ_LEN rows of the query window, which ends with x_{t+1}.

    Args:
        observations: hourly observations of the station (time,); forecasts: (time, variables).
    """
    complete = complete_windows(np.isfinite(forecasts).all(axis=-1), EVALUATION_SEQ_LEN)
    return queries[np.isfinite(observations[queries]) & complete[queries + FORESIGHT]]


def validation_k_scores(embeddings: np.ndarray, target_index: np.ndarray, forecasts: np.ndarray,
                        observations: np.ndarray, r: int, validation_index: int, test_index: int) -> list:
    """
    Scores of the common validation queries of one station for each k in K_GRID, rolling archive, one dict per k.

    Args:
        embeddings, target_index: embeddings of the windows (embed.embed_run) and their target times (raw rows).
        forecasts (time, variables), observations (time,): hourly data of the station.
        r: LSTM radius of the configuration.
    """
    archive, queries = validation_targets(r, validation_index, test_index)
    if archive[0] < target_index[0] or queries[-1] > target_index[-1]:
        raise ValueError("The embeddings do not cover the validation targets.")
    y = np.asarray(observations, dtype=np.float32)
    archive = archive[usable(archive, y, embeddings, target_index[0])]
    queries = common_queries(queries, y, forecasts)
    if not usable(queries, y, embeddings, target_index[0]).all():
        raise ValueError("A common query has no complete window.")
    members = nearest_neighbours(embeddings[queries - target_index[0]], embeddings[archive - target_index[0]],
                                 y[archive], k=max(K_GRID), n_usable=rolling_counts(archive, queries))
    targets = y[queries].astype(np.float64)
    return [{"k": k, "queries": len(queries), "archive": int(rolling_counts(archive, queries[:1])[0]),
             **scores(members[:, :k], targets)} for k in K_GRID]


def validation_scores(run, forecasts: np.ndarray, observations: np.ndarray, r: int, validation_index: int,
                      test_index: int) -> list:
    """Scores of the validation queries of one station for each k in K_GRID with the best epoch of a tuning run."""
    from .embed import embed_run, epochs_trained  # PyTorch: DeepAnalogs environment only
    result = embed_run(run, forecasts[:test_index], r)
    rows = validation_k_scores(result["embeddings"], result["target_index"], forecasts, observations, r,
                               validation_index, test_index)
    return [{"epoch": result["epoch"], "epochs_trained": epochs_trained(run),
             "validation_loss": result["validation_loss"], **row} for row in rows]


def selection_table(table: pd.DataFrame) -> pd.DataFrame:
    """
    Per configuration: mean over the stations of the scores with the k of the lowest CRPS of each station (k_mean:
    mean of these k), sorted by CRPS.
    """
    best = table.loc[table.groupby(["configuration", "station"], sort=False)["CRPS"].idxmin()]
    out = best.groupby("configuration", sort=False)[METRICS + ["epoch"]].mean()
    out["k_mean"] = best.groupby("configuration", sort=False)["k"].mean()
    wins = best.pivot(index="station", columns="configuration", values="CRPS").rank(axis=1).eq(1).sum()
    out["best_stations"] = wins.reindex(out.index)
    return out.sort_values("CRPS")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()

    runs = [(name, station, run_dir(name, station)) for name in GRID for station in TUNING_STATIONS]
    missing = [relative(run) for _, _, run in runs if not (run / "complete").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(runs)} tuning runs are not finished:\n  " + "\n  ".join(missing))

    data = load_dataset()
    validation_index, test_index = period_index(data.time_index)
    positions = dict(zip(TUNING_STATIONS, station_positions(data.station_ids, TUNING_STATIONS)))
    print(f"Validation queries {data.time_index[validation_index]} ... {data.time_index[test_index - 1 - FORESIGHT]}, "
          f"rolling archive, k in {K_GRID}")

    rows = []
    for name, station, run in runs:
        p = positions[station]
        result = validation_scores(run, data.forecasts[:, p], data.observations[:, p], radius(name),
                                   validation_index, test_index)
        rows += [{"configuration": name, "station": station, **row} for row in result]
        best = min(result, key=lambda row: row["CRPS"])
        print(f"{name} station {station}: epoch {best['epoch']}/{best['epochs_trained']}, k = {best['k']}, "
              + ", ".join(f"{m} {best[m]:.4f}" for m in METRICS))
    table = pd.DataFrame(rows)
    out = MODEL_DIR / "tuning_scores.csv"
    table.to_csv(out, index=False)

    mean = selection_table(table)
    print(f"\nMean over the tuning stations {', '.join(TUNING_STATIONS)}, k per station (sorted by CRPS):")
    print(mean.to_string(float_format=lambda v: f"{v:.4f}"))

    selected = mean.index[0]
    hyperparameters_file().write_text(json.dumps({
        "configuration": selected,
        "window": GRID[selected]["window"],
        "lstm_radius": radius(selected),
        "hidden": GRID[selected]["hidden"],
        "reference_configuration": REFERENCE_NAME,
        "tuning_stations": TUNING_STATIONS,
        "k_grid": K_GRID,
        "mean_tuning_scores": {name: {m: float(mean.loc[name, m]) for m in METRICS + ["k_mean"]}
                               for name in mean.index},
    }, indent=2) + "\n")
    print(f"\nSelected: {selected} (CRPS {mean.loc[selected, 'CRPS']:.4f}; reference {REFERENCE_NAME}: "
          f"{mean.loc[REFERENCE_NAME, 'CRPS']:.4f}) -> {relative(hyperparameters_file())}")
    print(f"Scores per run and k: {relative(out)}")


if __name__ == "__main__":
    main()
