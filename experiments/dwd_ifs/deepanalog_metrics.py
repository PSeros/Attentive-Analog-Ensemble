"""
Evaluation of Deep Analog (Hu et al. 2023) on the test period (2024) of the DWD/IFS dataset: the k nearest neighbours
of the query embedding in the archive (Euclidean distance, equal weights), k = 500, (--k station) selected per station
on the validation period 2023 from GLOBAL_K_GRID or (--k global) one k for all stations selected on the validation
period from GLOBAL_K_GRID, as for A2E and CA2E (experiments/dwd_ifs/evaluation.py).

Embeddings from experiments/dwd_ifs/deepanalog/embed.py with the configuration selected on the validation period
(Trained_Models/DeepAnalog/hyperparameters.json): one per window x_{t-2r+1} ... x_{t+1} (radius r of the selected
window). Queries and archive as for A2E and AnEn (experiments/dwd_ifs/evaluation.py): the common queries, and for
each query all earlier windows whose value is known at its issue time, without windows with missing values (rolling
archive: a2e.io.evaluation_split and a2e.io.rolling_archive with seq_len 2r + 1).

Run from the repository root (after embed.py in the DeepAnalogs environment):
    uv run -m experiments.dwd_ifs.deepanalog_metrics                    # all stations, k = 500
    uv run -m experiments.dwd_ifs.deepanalog_metrics --k station            # k selected on the validation period
    uv run -m experiments.dwd_ifs.deepanalog_metrics --k global         # one k for all stations (validation period)
    uv run -m experiments.dwd_ifs.deepanalog_metrics 00298 00342        # these stations

Results:
    dwd_ifs/evaluation/metrics_evaluation.csv (Model DeepAnalog_k<k>, DeepAnalog_kstation, DeepAnalog_kglobal)
    dwd_ifs/evaluation/<model>/per_sample/<model>_<station>.npz
    dwd_ifs/evaluation/k_selection/DeepAnalog_kstation.csv (--k station), DeepAnalog_kglobal.csv (--k global)
"""
import argparse
from types import SimpleNamespace
import numpy as np
import a2e
from .data import StationData
from .evaluation import (GLOBAL_K_GRID, K, K_ALL, K_CURVE, K_GLOBAL, K_GRID, K_STATION, METRICS, k_option, k_scores,
                         member_ensemble, model_label, period_split, report, score, select_global_k, select_k,
                         write_k_selection)
from .deepanalog.prepare_data import (FORESIGHT, TIME_TO_TARGET, final_runs, radius, relative,
                                      selected_configuration)
from .deepanalog.tuning import nearest_neighbours

MODEL = "DeepAnalog"


def window_settings(r: int, d_vars: int) -> SimpleNamespace:
    """Window of LSTM radius r with the index convention of a2e.io.build_features (seq_len 2r + 1)."""
    return SimpleNamespace(seq_len=2 * r + 1, foresight=FORESIGHT, time_to_target=TIME_TO_TARGET, d_vars=d_vars)


def deepanalog_ensemble(data: StationData, station: str, embeddings: np.ndarray, target_index: np.ndarray, r: int,
                        k: int = K, period: str = "test"):
    """
    Deep Analog ensembles of the common queries of the test (or validation) period from the embeddings of all windows
    of the station, archive up to the issue time of each query, members ordered by distance.
    """
    settings = window_settings(r, data.n_variables)
    features, targets, split = period_split(data, settings, station, period)
    queries = data.test_queries(split, station)
    # Embedding j of evaluation_split belongs to the window ending in row j + seq_len - 1, target time
    # j + seq_len - 1 + time_to_target; the validation split holds the first windows
    expected = np.arange(int(features.shape[0]) - settings.seq_len + 1) + settings.seq_len - 1 + TIME_TO_TARGET
    if not np.array_equal(target_index[:len(expected)], expected):
        raise ValueError(f"Station {station}: the embeddings do not cover the windows of the evaluation split.")
    embeddings = embeddings[:len(expected)]
    query = embeddings[split.query][queries]
    rolling = a2e.io.rolling_archive(features, targets, settings, split)
    archive = embeddings[rolling.archive][rolling.archive_valid]
    y_h = np.asarray(rolling.y_h, dtype=np.float32)[rolling.archive_valid]
    n_usable = rolling.usable_counts()[queries]
    return member_ensemble(nearest_neighbours(query, archive, y_h, k=k, n_usable=n_usable), split, queries)


def main():
    parser = argparse.ArgumentParser(description="Evaluation of Deep Analog on the test period.")
    parser.add_argument("stations", nargs="*", help="station IDs, default all stations")
    parser.add_argument("--k", type=k_option, default=K,
                        help=f"analogs, 'station' (selected per station on the validation period from "
                             f"{GLOBAL_K_GRID}) or "
                             f"'global' (one k for all stations from {GLOBAL_K_GRID}), default {K}")
    args = parser.parse_args()
    if args.k in (K_ALL, K_CURVE):
        parser.error("--k all and --k curve (A2E, CA2E) are not evaluated for Deep Analog")
    configuration = selected_configuration()
    if configuration is None:
        raise SystemExit("No Trained_Models/DeepAnalog/hyperparameters.json: run the selection (tuning.py) first.")
    r = radius(configuration)
    model = model_label(MODEL, k=args.k)
    data = StationData()
    stations = data.stations_from_argv(args.stations)
    results, selections = {model: {}}, {}
    print(f"{model}: configuration {configuration}")

    k_global = None
    if args.k == K_GLOBAL:
        runs = dict(zip(data.station_ids, final_runs(data.station_ids)))

        def validation_crps(station):
            stored = np.load(runs[station] / "embeddings.npz")
            ensemble = deepanalog_ensemble(data, station, stored["embeddings"], stored["target_index"], r,
                                           max(GLOBAL_K_GRID), period="validation")
            return k_scores(ensemble, GLOBAL_K_GRID)

        with_model = [s for s in data.station_ids if (runs[s] / "embeddings.npz").exists()]
        k_global = select_global_k(validation_crps, with_model, model)

    for station, run in zip(stations, final_runs(stations)):
        path = run / "embeddings.npz"
        if not path.exists():
            print(f"Station {station}: no embeddings ({relative(path)}), skipped")
            continue
        stored = np.load(path)
        embeddings, target_index = stored["embeddings"], stored["target_index"]
        k = k_global if args.k == K_GLOBAL else args.k
        if k == K_STATION:
            crps = k_scores(deepanalog_ensemble(data, station, embeddings, target_index, r, max(GLOBAL_K_GRID),
                                                period="validation"), GLOBAL_K_GRID)
            k = select_k(crps)
            selections[station] = (k, crps)
        ensemble = deepanalog_ensemble(data, station, embeddings, target_index, r, k)
        results[model][station] = score(model, station, data, ensemble)
        print(f"Station {station} (epoch {int(stored['epoch'])}, k = {k}, {len(ensemble.queries)} queries) - "
              + ", ".join(f"{m}: {results[model][station][m]:.4f}" for m in METRICS))
    report(results)
    write_k_selection(model, selections)


if __name__ == "__main__":
    main()
