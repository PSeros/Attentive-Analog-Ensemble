"""
Evaluation of Deep Analog (Hu et al. 2023) on the test period (2025) of the DWD/IFS dataset: k = 100 nearest
neighbours of the query embedding in the archive (Euclidean distance, equal weights).

Embeddings from experiments/dwd_ifs/deepanalog/embed.py with the configuration selected on the validation period
(Trained_Models/DeepAnalog/<context>/hyperparameters.json): one per window x_{t-2r+1} ... x_{t+1} of the context
(T3: r = 1, the window of AnEn; T75: r = 37). Queries and archive as for A2E and AnEn
(experiments/dwd_ifs/evaluation.py): the common test queries, and all earlier windows whose value is known at the issue
time of the first query, without windows with missing values (a2e.io.evaluation_split with seq_len 2r + 1).

Run from the repository root (after embed.py in the DeepAnalogs environment):
    .venv/bin/python -m experiments.dwd_ifs.deepanalog_metrics T3                  # all stations
    .venv/bin/python -m experiments.dwd_ifs.deepanalog_metrics T3 00282 00298      # these stations

Results:
    dwd_ifs/evaluation/metrics_evaluation.csv (Model DeepAnalog_<context>)
    dwd_ifs/evaluation/DeepAnalog_<context>/per_sample/DeepAnalog_<context>_<station>.npz
"""
import sys
from types import SimpleNamespace
import numpy as np
from .data import StationData
from .evaluation import K, METRICS, member_ensemble, report, score
from .deepanalog.prepare_data import CONTEXTS, FORESIGHT, TIME_TO_TARGET, final_runs, relative
from .deepanalog.tuning import nearest_neighbours


def window_settings(context: str, d_vars: int) -> SimpleNamespace:
    """Window of a context with the index convention of a2e.io.build_features (seq_len 2r + 1)."""
    return SimpleNamespace(seq_len=2 * CONTEXTS[context] + 1, foresight=FORESIGHT, time_to_target=TIME_TO_TARGET,
                           d_vars=d_vars)


def deepanalog_ensemble(data: StationData, station: str, embeddings: np.ndarray, target_index: np.ndarray,
                        context: str):
    """Deep Analog ensembles of the common test queries from the embeddings of all windows of the station."""
    settings = window_settings(context, data.n_variables)
    features, targets, split = data.test_split(settings, station)
    queries = data.test_queries(split, station)
    # Embedding j of evaluation_split belongs to the window ending in row j + seq_len - 1, target time
    # j + seq_len - 1 + time_to_target
    expected = np.arange(int(features.shape[0]) - settings.seq_len + 1) + settings.seq_len - 1 + TIME_TO_TARGET
    if not np.array_equal(target_index, expected):
        raise ValueError(f"Station {station}: the embeddings do not cover the windows of the evaluation split.")
    query = embeddings[split.query][queries]
    archive = embeddings[split.archive][split.archive_valid]
    y_h = np.asarray(split.y_h, dtype=np.float32)[split.archive_valid]
    return member_ensemble(nearest_neighbours(query, archive, y_h, k=K), split, queries)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in CONTEXTS:
        raise SystemExit(f"Usage: python -m experiments.dwd_ifs.deepanalog_metrics {{{','.join(CONTEXTS)}}} "
                         f"[station ...]")
    context = sys.argv[1]
    model = f"DeepAnalog_{context}"
    data = StationData()
    stations = data.stations_from_argv(sys.argv[2:])
    results = {model: {}}
    for station, run in zip(stations, final_runs(context, stations)):
        path = run / "embeddings.npz"
        if not path.exists():
            print(f"Station {station}: no embeddings ({relative(path)}), skipped")
            continue
        stored = np.load(path)
        ensemble = deepanalog_ensemble(data, station, stored["embeddings"], stored["target_index"], context)
        results[model][station] = score(model, station, data, ensemble)
        print(f"Station {station} (epoch {int(stored['epoch'])}, {len(ensemble.queries)} queries) - "
              + ", ".join(f"{m}: {results[model][station][m]:.4f}" for m in METRICS))
    report(results)


if __name__ == "__main__":
    main()
