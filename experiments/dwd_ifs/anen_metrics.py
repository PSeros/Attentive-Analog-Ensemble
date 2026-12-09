"""
Evaluation of the Analog Ensemble (AnEn) on the test period (2025) of the DWD/IFS dataset.

Predictors: all forecast variables of the dataset in the window t ± 1 (x_{t-1}, x_t, x_{t+1}), no observations.
Predictor weights 1, k = 100 analogs with equal weights. Queries and archive as for A2E, see
experiments/dwd_ifs/evaluation.py.

Run from the repository root:
    .venv/bin/python -m experiments.dwd_ifs.anen_metrics                  # all stations
    .venv/bin/python -m experiments.dwd_ifs.anen_metrics 00282 00298      # these stations
    uv run -m experiments.dwd_ifs.anen_metrics --rolling                  # rolling archive (Model AnEn_rolling)

Results:
    dwd_ifs/evaluation/metrics_evaluation.csv (Model AnEn, AnEn_rolling)
    dwd_ifs/evaluation/AnEn[_rolling]/per_sample/AnEn[_rolling]_<station>.npz
"""
import argparse
import time
from .data import StationData
from .evaluation import METRICS, anen_ensemble, report, score

parser = argparse.ArgumentParser(description="Evaluation of AnEn on the test period.")
parser.add_argument("stations", nargs="*", help="station IDs, default all stations")
parser.add_argument("--rolling", action="store_true", help="archive up to the issue time of each query")
args = parser.parse_args()
MODEL = "AnEn_rolling" if args.rolling else "AnEn"

data = StationData()
print(f"AnEn predictors ({data.n_variables}): {', '.join(data.variables)}")
results = {MODEL: {}}
for station in data.stations_from_argv(args.stations):
    start = time.perf_counter()
    ensemble = anen_ensemble(data, station, rolling=args.rolling)
    results[MODEL][station] = score(MODEL, station, data, ensemble)
    print(f"Station {station} ({len(ensemble.queries)} queries, {time.perf_counter() - start:.0f} s) - "
          + ", ".join(f"{m}: {results[MODEL][station][m]:.4f}" for m in METRICS))

report(results)
