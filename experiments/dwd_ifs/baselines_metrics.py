"""
Reference forecasts on the test period (2025) of the DWD/IFS dataset: raw IFS HRES forecast, persistence and
persistence ensemble (PeEn). Definitions, queries and scores: experiments/dwd_ifs/evaluation.py.

PeEn: k from K_GRID with the lowest CRPS on the validation period (2024): target times with an observed value, mean
over all stations of the dataset of the station means. The selection does not depend on the stations given on the
command line.

Run from the repository root:
    .venv/bin/python -m experiments.dwd_ifs.baselines_metrics                  # all stations
    .venv/bin/python -m experiments.dwd_ifs.baselines_metrics 00282 00298      # these stations

Results:
    dwd_ifs/evaluation/metrics_evaluation.csv (Models IFS, Persistence, PeEn)
    dwd_ifs/evaluation/<model>/per_sample/<model>_<station>.npz
    dwd_ifs/evaluation/peen_k_selection.csv (k, mean CRPS on the validation period)
"""
import numpy as np
import pandas as pd
import tensorflow as tf
import a2e
from .data import StationData, EVALUATION_DIR
from .evaluation import anen_test_split, ifs_ensemble, member_ensemble, recent_observations, report, score

K_GRID = [1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48]
K_SELECTION_CSV = EVALUATION_DIR / "peen_k_selection.csv"


def mean_crps(members: np.ndarray, y: np.ndarray) -> float:
    x = tf.constant(members, tf.float32)
    return float(np.mean(-a2e.metrics.computation.compute_crps(x, tf.ones_like(x) / x.shape[-1],
                                                                tf.constant(y, tf.float32)).numpy()))


def peen_k_selection(data: StationData) -> pd.DataFrame:
    """Mean CRPS of PeEn(k) on the validation period for every k in K_GRID."""
    rows = np.arange(data.time_index.get_loc(data.validation_start), data.time_index.get_loc(data.test_start))
    crps = np.zeros((len(K_GRID), len(data.station_ids)))
    for s, station in enumerate(data.station_ids):
        y = data.observations[rows, s, 0]
        target_index = rows[np.isfinite(y)]
        members = recent_observations(data, station, target_index, max(K_GRID))
        for i, k in enumerate(K_GRID):
            crps[i, s] = mean_crps(members[:, :k], y[np.isfinite(y)])
    return pd.DataFrame({"k": K_GRID, "CRPS_validation": crps.mean(axis=1)}).set_index("k")


data = StationData()

k_selection = peen_k_selection(data)
k_best = int(k_selection["CRPS_validation"].idxmin())
K_SELECTION_CSV.parent.mkdir(parents=True, exist_ok=True)
k_selection.to_csv(K_SELECTION_CSV)
print(k_selection.round(4).to_string())
print(f"PeEn: k = {k_best}\n")

results = {"IFS": {}, "Persistence": {}, "PeEn": {}}
for station in data.stations_from_argv():
    _, _, split, queries = anen_test_split(data, station)
    target_index = split.target_index[queries]
    members = recent_observations(data, station, target_index, k_best)
    ensembles = {
        "Persistence": member_ensemble(members[:, :1], split, queries),
        "PeEn": member_ensemble(members, split, queries),
    }
    if "wind_speed_10m" in data.variables:
        ensembles["IFS"] = ifs_ensemble(data, station, ensembles["PeEn"])
    for model, ensemble in ensembles.items():
        results[model][station] = score(model, station, data, ensemble)
    print(f"Station {station} ({len(queries)} queries) - CRPS "
          + ", ".join(f"{model}: {results[model][station]['CRPS']:.4f}" for model in ensembles))

report(results)
