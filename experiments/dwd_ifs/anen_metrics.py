"""
Evaluation of the Analog Ensemble (AnEn) on the test period (2024) of the DWD/IFS dataset.

Predictors: all forecast variables of the dataset in the window t ± 1 (x_{t-1}, x_t, x_{t+1}), no observations.
Predictor weights 1, analogs with equal weights. Queries and archive as for A2E, see
experiments/dwd_ifs/evaluation.py.

k (model AnEn): ANEN_K = 50 analogs at every station (experiments/dwd_ifs/evaluation.py), the k selected with
--select-k: for every station of the dataset the mean CRPS of the AnEn with each k of GLOBAL_K_GRID on the validation period
2023, evaluated like the test (StationData.validation_split: common queries 2023-01-01 00:00 ... 2023-12-31 22:00,
rolling archive, rows of the test period not read); selected is the k with the lowest mean of these CRPS over all
stations, also when only some stations are evaluated (evaluation.select_global_k; stations with all k in
k_selection/AnEn.csv are not evaluated again). --k N: N analogs (model AnEn_k<N> for N other than ANEN_K).

Run from the repository root:
    .venv/bin/python -m experiments.dwd_ifs.anen_metrics                  # all stations, k = ANEN_K
    .venv/bin/python -m experiments.dwd_ifs.anen_metrics 00298 00342      # these stations
    .venv/bin/python -m experiments.dwd_ifs.anen_metrics --select-k       # selection on 2023, then the test
    .venv/bin/python -m experiments.dwd_ifs.anen_metrics --k 500          # k = 500 (model AnEn_k500)

Results:
    dwd_ifs/evaluation/metrics_evaluation.csv (Model AnEn, AnEn_k<N>)
    dwd_ifs/evaluation/<model>/per_sample/<model>_<station>.npz
    dwd_ifs/evaluation/k_selection/AnEn.csv (--select-k: validation CRPS per station and k; column k: the global k)
"""
import argparse
import time
from .data import StationData
from .evaluation import ANEN_K, GLOBAL_K_GRID, METRICS, anen_ensemble, k_scores, report, score, select_global_k

MODEL = "AnEn"


def positive_int(text: str) -> int:
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"k must be a positive integer, not {text!r}")
    return int(text)


def validation_crps(data, station: str, ks=GLOBAL_K_GRID) -> dict:
    """Mean validation CRPS of the AnEn of one station for each k in `ks` ({k: CRPS})."""
    return k_scores(anen_ensemble(data, station, k=max(ks), period="validation"), ks)


def main():
    parser = argparse.ArgumentParser(description="Evaluation of AnEn on the test period.")
    parser.add_argument("stations", nargs="*", help="station IDs, default all stations")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--k", type=positive_int, default=ANEN_K,
                       help=f"analogs at every station, default ANEN_K = {ANEN_K} (model AnEn; other k: AnEn_k<k>)")
    group.add_argument("--select-k", action="store_true",
                       help=f"select one k from {GLOBAL_K_GRID} on the validation period over all stations, then "
                            f"evaluate")
    args = parser.parse_args()

    data = StationData()
    stations = data.stations_from_argv(args.stations)
    print(f"AnEn predictors ({data.n_variables}): {', '.join(data.variables)}")
    k = (select_global_k(lambda station: validation_crps(data, station), data.station_ids, MODEL) if args.select_k
         else args.k)
    if args.select_k and k != ANEN_K:
        print(f"Warning: the selected k = {k} differs from ANEN_K = {ANEN_K} of experiments/dwd_ifs/evaluation.py, "
              f"which the other AnEn evaluations use.")
    label = MODEL if k == ANEN_K else f"{MODEL}_k{k}"

    results = {label: {}}
    for station in stations:
        start = time.perf_counter()
        ensemble = anen_ensemble(data, station, k=k)
        results[label][station] = score(label, station, data, ensemble)
        print(f"Station {station} ({len(ensemble.queries)} queries, k = {k}, {time.perf_counter() - start:.0f} s) - "
              + ", ".join(f"{m}: {results[label][station][m]:.4f}" for m in METRICS))

    report(results)


if __name__ == "__main__":
    main()
