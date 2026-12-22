"""
AnEn with predictor weights and number of analogs k selected by forward selection on the validation period (2023) of
the DWD/IFS dataset, one selection per station.

AnEn as in anen_metrics.py (experiments/dwd_ifs/evaluation.py): dissimilarity of Delle Monache et al. (2013) over the
forecast variables of the dataset in the window t ± 1,
    sum_f (w_f / sigma_f) * sqrt(sum_{j=-1..1} (x_{f,t+j} - x_{f,h+j})^2),
sigma_f from the archive (a2e.model.AnEn), k analogs with equal weights. Only the ratios of the predictor weights
change the ranking of the analogs; the weights sum to 1.

Forward selection: the predictors are added one at a time.
1. Every predictor alone.
2. Every further step adds one of the remaining predictors f with the share a of the total weight,
   w = (1 - a) * w_selected + a * e_f with a in SHARES (0.1 ... 0.9); the selected predictors keep their ratios.
3. Every candidate is scored with the mean CRPS for each k in KS. The candidate and k with the lowest CRPS are kept if
   they lower the CRPS of the previous step by at least MIN_DELTA (the min_delta of the A2E early stopping); otherwise
   the selection ends. It also ends when all predictors are selected.
With two predictors, steps 1 and 2 give the brute-force grid of the weight share in steps of 0.1.
The AnEn with equal weights over all predictors and k = ANEN_K (anen_metrics.py) is scored with the same queries for
comparison.

Periods: queries = the target times of the validation period (2023-01-01 00 UTC ... 2023-12-31 22 UTC), archive = all
earlier windows whose value is known at the issue time of the first query (targets up to 2022-12-31 22 UTC), as
a2e.io.evaluation_split and a2e.io.anen_inputs on the data before the test period. Queries and archive windows with a
missing value are left out. The test period 2024 is used only by the evaluation (anen_fs_metrics.py).

Run from the repository root (dissimilarities on the GPU if TensorFlow finds one; on a laptop CPU about 30 to 40 min
per station, i.e. 0.2 ms per candidate and query with about 900 candidates and 8800 queries):
    .venv/bin/python -m experiments.dwd_ifs.AnEn_Train                    # all stations of the dataset
    .venv/bin/python -m experiments.dwd_ifs.AnEn_Train 00298 00342        # these stations
    .venv/bin/python -m experiments.dwd_ifs.AnEn_Train --chunk-size 128   # less GPU memory (default 256 queries)
    .venv/bin/python -m experiments.dwd_ifs.AnEn_Train --reference-only   # only the equal-weights reference with
                                                                          # k = ANEN_K in the existing JSON files

Output per station (dwd_ifs/Trained_Models/AnEn/<station>/; a station with a JSON file is skipped):
    AnEn_FS_<station>.json              weights, k, selection steps, validation scores of a2e.model.AnEn
    AnEn_FS_<station>_candidates.csv    mean CRPS of every candidate and k of every step
Summary of all selected stations: dwd_ifs/Trained_Models/AnEn/AnEn_FS_weights.csv
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import argparse
import json
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import tensorflow as tf
import a2e
from .scores import scores, summary
from .data import StationData, TRAINED_MODELS_DIR
from .evaluation import ANEN_CHUNK_SIZE, ANEN_K, ANEN_WINDOW, K_GRID, METRICS, member_ensemble

KS = K_GRID               # k candidates (evaluation.py)
KMAX = max(KS)
SHARES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MIN_DELTA = 1e-4
CHUNK_SIZE = 256           # queries per dissimilarity computation (memory ~ chunk * archive * variables * 4 bytes)
MODEL_DIR = TRAINED_MODELS_DIR / "AnEn"
EQUAL_WEIGHTS_KEY = f"validation_scores_equal_weights_k{ANEN_K}"   # reference: AnEn with weights 1, k = ANEN_K


def equal_weights_scores(result: dict) -> tuple[int, dict]:
    """k and validation scores of the equal-weights reference in an AnEn_FS JSON (ANEN_K at its run)."""
    key = next(key for key in result if key.startswith("validation_scores_equal_weights_k"))
    return int(key.rsplit("_k", 1)[1]), result[key]
REFERENCE = "equal weights"


def paths(station: str) -> dict:
    directory = MODEL_DIR / station
    return {"directory": directory, "json": directory / f"AnEn_FS_{station}.json",
            "candidates": directory / f"AnEn_FS_{station}_candidates.csv"}


def anen_settings(data) -> SimpleNamespace:
    return SimpleNamespace(**ANEN_WINDOW, d_vars=data.n_variables)


def validation_split(data, station):
    """
    AnEn inputs and evaluation split of the validation period: queries = target times validation_start ...
    test_start - 2 h, archive = windows known at the issue time of the first query (data before the test period).

    Returns:
        inputs ([current features, archive features, archive targets] of a2e.io.anen_inputs), split
    """
    settings = anen_settings(data)
    validation_index = data.time_index.get_loc(data.validation_start)
    test_index = data.time_index.get_loc(data.test_start)
    features, targets = data.inputs(settings, station, end=test_index)
    split = a2e.io.evaluation_split(features, targets, settings, test_size=test_index - validation_index - 1)
    if split.target_index[0] != validation_index:
        raise ValueError(f"Station {station}: the queries do not start at the validation period.")
    inputs = a2e.io.anen_inputs(features, targets, split, temporal_window=ANEN_WINDOW["foresight"])
    return inputs, split


def selection_inputs(inputs, split) -> dict:
    """
    Windows (n, 3, variables) of the usable queries and archive entries, divided by the standard deviations of
    a2e.model.AnEn, and their values: (w / sigma) * sqrt(sum (a - b)^2) = w * sqrt(sum ((a - b) / sigma)^2).
    """
    x_t, x_h, y_h = inputs
    model = a2e.model.AnEn(n_analogs=1, temporal_window=1)
    model.build(tuple(x.shape for x in inputs))
    model.compute_feature_statistics(x_h)
    sigma = model.feature_stds.numpy()
    query = tf.signal.frame(x_t, 3, 1, axis=0).numpy() / sigma
    archive = tf.signal.frame(x_h, 3, 1, axis=0).numpy() / sigma
    values = np.asarray(y_h, dtype=np.float32)[1:-1, 0]       # value of the window center (a2e.model.AnEn)
    archive_valid = np.isfinite(archive).all(axis=(1, 2)) & np.isfinite(values)
    query_valid = np.asarray(split.query_valid)
    if archive_valid.sum() < KMAX:
        raise ValueError(f"Only {archive_valid.sum()} usable archive windows, fewer than k = {KMAX}.")
    return {"query": query[query_valid].astype(np.float32), "archive": archive[archive_valid].astype(np.float32),
            "values": values[archive_valid], "targets": np.asarray(split.y_t, dtype=np.float32)[query_valid],
            "queries": np.flatnonzero(query_valid)}


@tf.function
def distances(query, archive):
    """sqrt(sum_j (q - h)^2) per variable of standardized windows, shape (n_query, n_archive, variables)."""
    n_variables = query.shape[-1]
    return tf.stack([tf.sqrt(tf.reduce_sum(tf.square(query[:, None, :, f] - archive[None, :, :, f]), axis=-1))
                     for f in range(n_variables)], axis=-1)


def crps_sum(members, y):
    """Sum over the queries of the CRPS of equally weighted members (n, k) for targets y (n,), float64."""
    k = members.shape[1]
    ms = tf.cast(tf.sort(members, axis=1), tf.float64)
    i = tf.range(1, k + 1, dtype=tf.float64)
    spread = (2.0 / k ** 2) * tf.reduce_sum(ms * (2.0 * i - k - 1.0), axis=1)       # E|X - X'|
    error = tf.reduce_mean(tf.abs(ms - tf.cast(y, tf.float64)[:, None]), axis=1)     # E|X - y|
    return tf.reduce_sum(error - 0.5 * spread)


@tf.function(reduce_retracing=True)
def candidate_crps(d_selected, d_new, share, values, y):
    """CRPS sums for each k in KS of the dissimilarity (1 - share) * d_selected + share * d_new."""
    dissimilarity = (1.0 - share) * d_selected + share * d_new
    index = tf.math.top_k(-dissimilarity, k=KMAX).indices                           # nearest first
    members = tf.gather(values, index)
    return tf.stack([crps_sum(members[:, :k], y) for k in KS])


def forward_selection(inputs: dict, variables: list, chunk_size: int = CHUNK_SIZE, min_delta: float = MIN_DELTA,
                      log=print) -> dict:
    """
    Forward selection of the predictor weights and k (module docstring) on the windows of `selection_inputs`.

    Returns:
        weights (variables,), k, crps, steps (selected predictor, share, k, CRPS per step), candidates (DataFrame),
        reference (mean CRPS per k with equal weights)
    """
    query = tf.constant(inputs["query"])
    archive = tf.constant(inputs["archive"])
    values = tf.constant(inputs["values"])
    targets = inputs["targets"]
    n_query, n_variables = len(targets), len(variables)
    weights = np.zeros(n_variables)
    remaining = list(range(n_variables))
    best = np.inf
    steps, rows, reference = [], [], None
    while remaining:
        step = len(steps) + 1
        if step == 1:  # every predictor alone; equal weights over all predictors as reference
            candidates = [(f, 1.0) for f in remaining] + [(None, 0.0)]
            selected = np.full(n_variables, 1.0 / n_variables)
        else:
            candidates = [(f, a) for f in remaining for a in SHARES]
            selected = weights
        start_time = time.perf_counter()
        sums = np.zeros((len(candidates), len(KS)))
        selected_tf = tf.constant(selected, dtype=tf.float32)
        for start in range(0, n_query, chunk_size):
            y = tf.constant(targets[start:start + chunk_size])
            d = distances(query[start:start + chunk_size], archive)
            d_selected = tf.tensordot(d, selected_tf, axes=1)
            chunk_sums = [candidate_crps(d_selected, d_selected if f is None else d[..., f],
                                         tf.constant(a, tf.float32), values, y) for f, a in candidates]
            sums += tf.stack(chunk_sums).numpy()
        crps = sums / n_query
        for (f, a), row in zip(candidates, crps):
            name = REFERENCE if f is None else variables[f]
            rows += [{"step": step, "predictor": name, "share": a, "k": k, "CRPS": v} for k, v in zip(KS, row)]
        if step == 1:
            reference = dict(zip(KS, crps[-1]))
            crps = crps[:-1]
            candidates = candidates[:-1]
        c, ki = np.unravel_index(np.argmin(crps), crps.shape)
        f, a = candidates[c]
        log(f"  step {step}: {variables[f]} (share {a:.1f}, k = {KS[ki]}) CRPS {crps[c, ki]:.5f}, "
            f"{len(candidates)} candidates in {time.perf_counter() - start_time:.0f} s")
        if crps[c, ki] > best - min_delta:
            log(f"  no improvement by at least {min_delta:g}: selection ends after {len(steps)} predictors")
            break
        best = crps[c, ki]
        weights = (1.0 - a) * weights + a * np.eye(n_variables)[f] if step > 1 else np.eye(n_variables)[f]
        remaining.remove(f)
        steps.append({"step": step, "predictor": variables[f], "share": a, "k": KS[ki], "CRPS": float(best),
                      "weights": {v: float(w) for v, w in zip(variables, weights) if w > 0}})
    return {"weights": weights, "k": steps[-1]["k"], "crps": steps[-1]["CRPS"], "steps": steps,
            "candidates": pd.DataFrame(rows), "reference": reference}


def validation_scores(inputs, split, queries, weights, k) -> dict:
    """Bias, RMSE, CRPS, SCRPS of a2e.model.AnEn with `weights` and `k` on the usable validation queries."""
    model = a2e.model.AnEn(n_analogs=k, temporal_window=ANEN_WINDOW["foresight"], chunk_size=ANEN_CHUNK_SIZE)
    model.build(tuple(x.shape for x in inputs))
    model.feature_weights.assign(np.asarray(weights, dtype=np.float32))
    ensemble = member_ensemble(tf.gather(model(inputs), queries), split, queries)
    return summary(scores(ensemble, pit_seed=0))


def update_reference(data, station: str) -> bool:
    """
    Replaces the equal-weights reference of the AnEn_FS JSON of `station` by the one with k = ANEN_K (same queries and
    archive as the selection); the selection itself is kept. False if the JSON already holds it.
    """
    path = paths(station)["json"]
    result = json.loads(path.read_text())
    if EQUAL_WEIGHTS_KEY in result:
        return False
    inputs, split = validation_split(data, station)
    windows = selection_inputs(inputs, split)
    reference = validation_scores(inputs, split, windows["queries"], np.ones(data.n_variables), ANEN_K)
    curve = result.get("reference_crps", {}).get(str(ANEN_K))
    if curve is not None and abs(reference["CRPS"] - curve) > 1e-4:
        print(f"  Warning: CRPS of a2e.model.AnEn {reference['CRPS']:.5f} differs from the reference of the selection "
              f"{curve:.5f}")
    out = {}
    for key, value in result.items():
        if key.startswith("validation_scores_equal_weights_k"):
            key, value = EQUAL_WEIGHTS_KEY, {m: float(reference[m]) for m in METRICS}
        out[key] = value
    path.write_text(json.dumps(out, indent=2) + "\n")
    return True


def write_summary():
    """Weights, k and validation CRPS of all stations with a selection: AnEn_FS_weights.csv."""
    rows = []
    for path in sorted(MODEL_DIR.glob("*/AnEn_FS_*.json")):
        result = json.loads(path.read_text())
        k_equal, equal = equal_weights_scores(result)
        rows.append({"station_id": result["station"], "k": result["k"], "n_predictors": len(result["steps"]),
                     "CRPS_validation": result["validation_scores"]["CRPS"],
                     "k_equal_weights": k_equal, "CRPS_validation_equal_weights": equal["CRPS"],
                     **{f"w_{v}": w for v, w in result["weights"].items()}})
    if rows:
        table = pd.DataFrame(rows).set_index("station_id")
        table.to_csv(MODEL_DIR / "AnEn_FS_weights.csv")
        print(f"\n{len(table)} stations: mean validation CRPS {table['CRPS_validation'].mean():.4f} "
              f"(equal weights, k = {'/'.join(map(str, sorted(table['k_equal_weights'].unique())))}: "
              f"{table['CRPS_validation_equal_weights'].mean():.4f}), "
              f"k {table['k'].min()} ... {table['k'].max()}, {table['n_predictors'].mean():.1f} predictors on average"
              f" -> {MODEL_DIR / 'AnEn_FS_weights.csv'}")


def main():
    parser = argparse.ArgumentParser(description="Forward selection of the AnEn predictor weights and k per station.")
    parser.add_argument("stations", nargs="*", help="station IDs, default all stations of the dataset")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help=f"queries per chunk, default {CHUNK_SIZE}")
    parser.add_argument("--min-delta", type=float, default=MIN_DELTA, help=f"default {MIN_DELTA}")
    parser.add_argument("--reference-only", action="store_true",
                        help=f"only replace the equal-weights reference of the existing selections by k = {ANEN_K}")
    args = parser.parse_args()
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)   # GPU memory as needed (other trainings on the GPU)

    data = StationData()
    stations = data.stations_from_argv(args.stations)
    print(f"{len(stations)} stations, {data.n_variables} predictors: {', '.join(data.variables)}")
    print(f"Shares {SHARES}, k {KS}, min_delta {args.min_delta:g}, "
          f"devices: {', '.join(d.name for d in tf.config.list_logical_devices()) or 'CPU'}")
    if args.reference_only:
        for station in stations:
            if not paths(station)["json"].exists():
                print(f"Station {station}: no selection, skipped")
            elif update_reference(data, station):
                print(f"Station {station}: equal-weights reference with k = {ANEN_K} written")
            else:
                print(f"Station {station}: equal-weights reference with k = {ANEN_K} already present")
        write_summary()
        return
    for n, station in enumerate(stations, 1):
        p = paths(station)
        if p["json"].exists():
            print(f"Station {station}: already selected, skipped ({p['json']})")
            continue
        start = time.perf_counter()
        inputs, split = validation_split(data, station)
        windows = selection_inputs(inputs, split)
        print(f"\nStation {station} {data.stations.loc[station, 'name']} ({n}/{len(stations)}): "
              f"{len(windows['targets'])} validation queries, {len(windows['values'])} archive windows")
        result = forward_selection(windows, data.variables, args.chunk_size, args.min_delta)
        validation = validation_scores(inputs, split, windows["queries"], result["weights"], result["k"])
        reference = validation_scores(inputs, split, windows["queries"], np.ones(data.n_variables), ANEN_K)
        if abs(validation["CRPS"] - result["crps"]) > 1e-4:
            print(f"  Warning: CRPS of a2e.model.AnEn {validation['CRPS']:.5f} differs from the selection "
                  f"{result['crps']:.5f}")
        p["directory"].mkdir(parents=True, exist_ok=True)
        result["candidates"].to_csv(p["candidates"], index=False)
        p["json"].write_text(json.dumps({
            "station": station,
            "variables": data.variables,
            "weights": {v: float(w) for v, w in zip(data.variables, result["weights"])},
            "k": int(result["k"]),
            "steps": result["steps"],
            "validation_scores": {m: float(validation[m]) for m in METRICS},
            EQUAL_WEIGHTS_KEY: {m: float(reference[m]) for m in METRICS},
            "reference_crps": {str(k): float(v) for k, v in result["reference"].items()},
            "validation_queries": int(len(windows["targets"])),
            "archive_windows": int(len(windows["values"])),
            "periods": {"queries": [str(data.time_index[split.target_index[0]]),
                                    str(data.time_index[split.target_index[-1]])],
                        "archive_end": str(data.time_index[split.last_archive_row + ANEN_WINDOW["time_to_target"]])},
            "settings": {"shares": SHARES, "ks": KS, "min_delta": args.min_delta},
            "seconds": round(time.perf_counter() - start, 1),
        }, indent=2) + "\n")
        print(f"Station {station}: {len(result['steps'])} predictors, k = {result['k']}, validation "
              + ", ".join(f"{m} {validation[m]:.4f}" for m in METRICS)
              + f" (equal weights, k = {ANEN_K}: CRPS {reference['CRPS']:.4f}), {time.perf_counter() - start:.0f} s")
    write_summary()


if __name__ == "__main__":
    main()
