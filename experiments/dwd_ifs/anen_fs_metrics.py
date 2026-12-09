"""
Evaluation of AnEn with the predictor weights and k of the forward selection (AnEn_Train.py, selected on the
validation period 2024) on the test period (2025) of the DWD/IFS dataset.

Predictors, window t ± 1, queries and archive as for the AnEn with equal weights (anen_metrics.py,
experiments/dwd_ifs/evaluation.py); only the predictor weights and k differ.

Run from the repository root (after AnEn_Train.py):
    .venv/bin/python -m experiments.dwd_ifs.anen_fs_metrics                  # all stations
    .venv/bin/python -m experiments.dwd_ifs.anen_fs_metrics 00282 00298      # these stations

Results:
    dwd_ifs/evaluation/metrics_evaluation.csv (Model AnEn_FS)
    dwd_ifs/evaluation/AnEn_FS/per_sample/AnEn_FS_<station>.npz
"""
import json
import time
from .AnEn_Train import paths
from .data import StationData
from .evaluation import METRICS, anen_ensemble, report, score

MODEL = "AnEn_FS"

data = StationData()
results = {MODEL: {}}
for station in data.stations_from_argv():
    path = paths(station)["json"]
    if not path.exists():
        print(f"Station {station}: no forward selection ({path}), skipped")
        continue
    selection = json.loads(path.read_text())
    if sorted(selection["weights"]) != sorted(data.variables):
        raise SystemExit(f"Station {station}: the predictors of {path} differ from those of the dataset.")
    weights = [selection["weights"][v] for v in data.variables]
    start = time.perf_counter()
    ensemble = anen_ensemble(data, station, weights=weights, k=selection["k"])
    results[MODEL][station] = score(MODEL, station, data, ensemble)
    print(f"Station {station} ({len(selection['steps'])} predictors, k = {selection['k']}, {len(ensemble.queries)} "
          f"queries, {time.perf_counter() - start:.0f} s) - "
          + ", ".join(f"{m}: {results[MODEL][station][m]:.4f}" for m in METRICS))

report(results)
