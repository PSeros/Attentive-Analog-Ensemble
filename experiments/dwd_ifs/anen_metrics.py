"""
Evaluation of the Analog Ensemble (AnEn) on the test period (2025) of the DWD/IFS dataset.

Predictors: all forecast variables of the dataset in the window t ± 1 (x_{t-1}, x_t, x_{t+1}), no observations.
Predictor weights 1, k = 100 analogs with equal weights. Queries and archive as for A2E, see
experiments/dwd_ifs/evaluation.py.

Run from the repository root:
    .venv/bin/python -m experiments.dwd_ifs.anen_metrics                  # all stations
    .venv/bin/python -m experiments.dwd_ifs.anen_metrics 00282 00298      # these stations

Results:
    dwd_ifs/evaluation/metrics_evaluation.csv (Model AnEn)
    dwd_ifs/evaluation/AnEn/per_sample/AnEn_<station>.npz
"""
import time
from .data import StationData
from .evaluation import METRICS, anen_ensemble, report, score

data = StationData()
print(f"AnEn predictors ({data.n_variables}): {', '.join(data.variables)}")
results = {"AnEn": {}}
for station in data.stations_from_argv():
    start = time.perf_counter()
    ensemble = anen_ensemble(data, station)
    results["AnEn"][station] = score("AnEn", station, data, ensemble)
    print(f"Station {station} ({len(ensemble.queries)} queries, {time.perf_counter() - start:.0f} s) - "
          + ", ".join(f"{m}: {results['AnEn'][station][m]:.4f}" for m in METRICS))

report(results)
