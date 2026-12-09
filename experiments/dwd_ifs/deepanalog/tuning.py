"""
Selection of the Deep Analog hyperparameters of a context from the tuning runs (prepare_data.GRID on
prepare_data.TUNING_STATIONS) on the validation period 2024 of the DWD/IFS dataset.

- Tuning runs: the periods of the final runs (prepare_data): training anchors 2017-2023, validation anchors 2024
  (early stopping, learning rate schedule), search 2017-2023.
- Model: the epoch with the lowest validation loss.
- Queries: target times 2024-01-01 00 UTC ... 2024-12-31 22 UTC. Archive: all earlier windows whose value is known at
  the issue time of the first query (targets up to 2023-12-31 22 UTC), as a2e.io.evaluation_split
  (prepare_data.validation_targets). Queries and archive windows with a missing observation or forecast are left out.
  Ensemble: k = 100 nearest embeddings (Euclidean distance), equal weights, as deepanalog_metrics.py.
- Scores: Bias, RMSE of the ensemble mean, CRPS, SCRPS (as a2e.metrics, tests/test_dwd_ifs_deepanalog.py).
- Selection: the configuration with the lowest CRPS (mean over the tuning stations; one station, 00282).

The test period 2025 is used neither for training nor for the selection.

Output:
    dwd_ifs/Trained_Models/DeepAnalog/<context>/tuning_scores.csv      scores per configuration and station
    dwd_ifs/Trained_Models/DeepAnalog/<context>/hyperparameters.json   selected configuration (input of prepare_data)

Run from the repository root in the DeepAnalogs environment, after all tuning runs:
    .venv-deepanalog/bin/python -m experiments.dwd_ifs.deepanalog.tuning T3
"""
import argparse
import json
import numpy as np
import pandas as pd
from .prepare_data import (CONTEXTS, GRID, REFERENCE_NAME, TUNING_STATIONS, context_dir, hyperparameters_file,
                           load_dataset, period_index, relative, run_dir, station_positions, validation_targets)

K = 100   # ensemble members, as the evaluation (experiments/evaluation/common.py)
METRICS = ["Bias", "RMSE", "CRPS", "SCRPS"]


def nearest_neighbours(query: np.ndarray, archive: np.ndarray, values: np.ndarray, k: int = K,
                       chunk: int = 512) -> np.ndarray:
    """Values of the k archive entries with the smallest Euclidean distance to each query, shape (n_queries, k)."""
    query, archive = np.asarray(query, dtype=np.float64), np.asarray(archive, dtype=np.float64)
    archive_sq = np.sum(archive ** 2, axis=1)
    out = np.empty((len(query), k), dtype=np.asarray(values).dtype)
    for start in range(0, len(query), chunk):
        q = query[start:start + chunk]
        distance = np.sum(q ** 2, axis=1)[:, None] + archive_sq[None, :] - 2.0 * q @ archive.T
        index = np.argpartition(distance, k - 1, axis=1)[:, :k]
        out[start:start + chunk] = values[index]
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


def validation_scores(run, forecasts: np.ndarray, observations: np.ndarray, radius: int, validation_index: int,
                      test_index: int) -> dict:
    """Scores of the validation queries of one station with the best epoch of a tuning run."""
    from .embed import embed_run, epochs_trained  # PyTorch: DeepAnalogs environment only
    result = embed_run(run, forecasts[:test_index], radius)
    target_index, emb = result["target_index"], result["embeddings"]
    archive, queries = validation_targets(radius, validation_index, test_index)
    if archive[0] < target_index[0] or queries[-1] > target_index[-1]:
        raise ValueError(f"{relative(run)}: the embeddings do not cover the validation targets.")
    y = np.asarray(observations, dtype=np.float32)
    archive = archive[usable(archive, y, emb, target_index[0])]
    queries = queries[usable(queries, y, emb, target_index[0])]
    members = nearest_neighbours(emb[queries - target_index[0]], emb[archive - target_index[0]], y[archive])
    return {"epoch": result["epoch"], "epochs_trained": epochs_trained(run),
            "validation_loss": result["validation_loss"], "queries": len(queries), "archive": len(archive),
            **scores(members, y[queries].astype(np.float64))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("context", choices=list(CONTEXTS))
    args = parser.parse_args()
    context, radius = args.context, CONTEXTS[args.context]

    runs = [(name, station, run_dir(context, name, station)) for name in GRID for station in TUNING_STATIONS]
    missing = [relative(run) for _, _, run in runs if not (run / "complete").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(runs)} tuning runs are not finished:\n  " + "\n  ".join(missing))

    data = load_dataset()
    validation_index, test_index = period_index(data.time_index)
    positions = dict(zip(TUNING_STATIONS, station_positions(data.station_ids, TUNING_STATIONS)))
    archive, queries = validation_targets(radius, validation_index, test_index)
    time_index = data.time_index
    print(f"{context}: queries {time_index[queries[0]]} ... {time_index[queries[-1]]} ({len(queries)}), "
          f"archive {time_index[archive[0]]} ... {time_index[archive[-1]]} ({len(archive)}), k = {K}")

    rows = []
    for name, station, run in runs:
        p = positions[station]
        result = validation_scores(run, data.forecasts[:, p], data.observations[:, p], radius, validation_index,
                                   test_index)
        rows.append({"context": context, "configuration": name, "station": station, **result})
        print(f"{name} station {station}: epoch {result['epoch']}/{result['epochs_trained']}, "
              + ", ".join(f"{m} {result[m]:.4f}" for m in METRICS))
    table = pd.DataFrame(rows)
    out = context_dir(context) / "tuning_scores.csv"
    table.to_csv(out, index=False)

    mean = table.groupby("configuration", sort=False)[METRICS + ["epoch"]].mean().sort_values("CRPS")
    wins = (table.pivot(index="station", columns="configuration", values="CRPS")
            .rank(axis=1).eq(1).sum().reindex(mean.index))
    mean["best_stations"] = wins
    print(f"\nMean over the tuning stations {', '.join(TUNING_STATIONS)} (sorted by CRPS):")
    print(mean.to_string(float_format=lambda v: f"{v:.4f}"))

    selected = mean.index[0]
    hyperparameters_file(context).write_text(json.dumps({
        "context": context,
        "lstm_radius": radius,
        "configuration": selected,
        "overrides": GRID[selected],
        "reference_configuration": REFERENCE_NAME,
        "tuning_stations": TUNING_STATIONS,
        "mean_tuning_scores": {name: {m: float(mean.loc[name, m]) for m in METRICS} for name in mean.index},
    }, indent=2) + "\n")
    print(f"\nSelected: {selected} (CRPS {mean.loc[selected, 'CRPS']:.4f}; reference {REFERENCE_NAME}: "
          f"{mean.loc[REFERENCE_NAME, 'CRPS']:.4f}) -> {relative(hyperparameters_file(context))}")
    print(f"Scores per run: {relative(out)}")


if __name__ == "__main__":
    main()
