"""
Evaluation of AnEn with the predictor weights and k of the forward selection (AnEn_Train.py, selected on the
validation period 2023) on the test period (2024) of the DWD/IFS dataset.

Predictors, window t ± 1, queries and archive as for the AnEn with equal weights (anen_metrics.py,
experiments/dwd_ifs/evaluation.py); only the predictor weights and k differ.
k (option --k):
    fs (default)  the k of the forward selection of each station (model AnEn_FS)
    global        one k for all stations with a forward selection: the k of GLOBAL_K_GRID with the lowest mean
                  validation CRPS of the AnEn with the weights of each station (evaluation.select_global_k; model
                  AnEn_FS_kglobal). The weights stay those of the forward selection, which scored every candidate
                  with its best k of AnEn_Train.KS.
    N             N analogs at every station (model AnEn_FS_k<N>)

Run from the repository root (after AnEn_Train.py):
    uv run -m experiments.dwd_ifs.anen_fs_metrics                  # all stations, k of the forward selection
    uv run -m experiments.dwd_ifs.anen_fs_metrics 00298 00342      # these stations
    uv run -m experiments.dwd_ifs.anen_fs_metrics --k global       # one k for all stations (validation period)

Results:
    dwd_ifs/evaluation/metrics_evaluation.csv (Model AnEn_FS, AnEn_FS_kglobal, AnEn_FS_k<N>)
    dwd_ifs/evaluation/<model>/per_sample/<model>_<station>.npz
    dwd_ifs/evaluation/k_selection/AnEn_FS_kglobal.csv (--k global: validation CRPS per station and k; column k: the
        global k)
"""
import argparse
import json
import time
from .AnEn_Train import paths
from .data import StationData
from .evaluation import GLOBAL_K_GRID, METRICS, anen_ensemble, k_scores, report, score, select_global_k

MODEL = "AnEn_FS"


def k_option(text: str):
    """Value of --k: "fs", "global" or a positive number of analogs."""
    if text in ("fs", "global"):
        return text
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"k must be 'fs', 'global' or a positive integer, not {text!r}")
    return int(text)


def forward_selection(data, station: str):
    """Result of the forward selection of a station and its weights in the order of data.variables; None without."""
    path = paths(station)["json"]
    if not path.exists():
        return None
    selection = json.loads(path.read_text())
    if sorted(selection["weights"]) != sorted(data.variables):
        raise SystemExit(f"Station {station}: the predictors of {path} differ from those of the dataset.")
    return selection, [selection["weights"][v] for v in data.variables]


def main():
    parser = argparse.ArgumentParser(description="Evaluation of AnEn_FS on the test period.")
    parser.add_argument("stations", nargs="*", help="station IDs, default all stations")
    parser.add_argument("--k", type=k_option, default="fs",
                        help=f"'fs' (k of the forward selection, default), 'global' (one k for all stations from "
                             f"{GLOBAL_K_GRID}, validation period) or a number of analogs")
    args = parser.parse_args()
    label = MODEL if args.k == "fs" else f"{MODEL}_kglobal" if args.k == "global" else f"{MODEL}_k{args.k}"

    data = StationData()
    k_global = None
    if args.k == "global":
        def validation_crps(station):
            _, weights = forward_selection(data, station)
            ensemble = anen_ensemble(data, station, weights=weights, k=max(GLOBAL_K_GRID), period="validation")
            return k_scores(ensemble, GLOBAL_K_GRID)

        with_selection = [s for s in data.station_ids if paths(s)["json"].exists()]
        k_global = select_global_k(validation_crps, with_selection, label)

    results = {label: {}}
    for station in data.stations_from_argv(args.stations):
        found = forward_selection(data, station)
        if found is None:
            print(f"Station {station}: no forward selection ({paths(station)['json']}), skipped")
            continue
        selection, weights = found
        k = selection["k"] if args.k == "fs" else k_global if args.k == "global" else args.k
        start = time.perf_counter()
        ensemble = anen_ensemble(data, station, weights=weights, k=k)
        results[label][station] = score(label, station, data, ensemble)
        print(f"Station {station} ({len(selection['steps'])} predictors, k = {k}, {len(ensemble.queries)} "
              f"queries, {time.perf_counter() - start:.0f} s) - "
              + ", ".join(f"{m}: {results[label][station][m]:.4f}" for m in METRICS))

    report(results)


if __name__ == "__main__":
    main()
