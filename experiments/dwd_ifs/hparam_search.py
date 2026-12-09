"""
Grid search over model and training parameters of A2E on the DWD/IFS dataset.

The search is defined by the settings block below (NAME, SEARCH, REFERENCE, MODEL, TRAINING, STATIONS). SEARCH is a
list of grids; every combination of the values of one grid is one variant, and the variants of all grids are run
(duplicates once). Keys of the grids:
    "window"                    (seq_len, n_blocks); the receptive field of the encoder must equal seq_len
    "variables"                 name of an input variable set in VARIABLE_SETS (default: all variables)
    keys of settings.MODEL      e.g. "d_model", "dropout", "similarity_metric" (pairwise metrics only)
    fields of settings.Training e.g. "learning_rate", "batch_size", "epochs"
All other values come from settings.MODEL and settings.TRAINING["A2E"], changed by MODEL and TRAINING.

Encoder: each block stacks L dilated causal convolutions (kernel 2), L = smallest value with n_blocks · 2^L >= seq_len,
and the receptive field is 1 + n_blocks · (2^L − 1). With L = 1 (one convolution per block), seq_len = n_blocks + 1,
so n_blocks can be at most seq_len − 1. Valid pairs: a2e.layer.encoder.receptive_field(seq_len, n_blocks) == seq_len.

Stations: STATIONS, or N_STATIONS stations stratified by the mean observed wind speed before the validation period:
the stations are sorted by this mean, split into N_STATIONS groups of equal size and one station is drawn per group
(STATION_SEED). The selection uses no data of the validation or test period.

Selection criterion: CRPS on the validation period 2024, evaluated like the test: queries with target times in 2024
(common queries, StationData.test_queries), static archive of all earlier windows (archive end before 2024),
softmax over the top-k logits for k in KS ("all": every archive window). Rows from 2025 on are not read. The
Keras validation loss of the training (rolling archive of `lookback` windows) is reported as well.
Reference values on the same period: AnEn with equal weights (k = 100) and AnEn with the predictor weights and k of
the forward selection (AnEn_Train.py, validation_scores of AnEn_FS_<station>.json, NaN if missing). The forward
selection was fitted on this period, so its validation CRPS is optimistic.

Jobs: one training and validation evaluation per (station, variant), ordered by station, so that paired comparisons
of all variants are available station by station. A job is skipped if its result file exists; a model with history
JSON is not trained again. Files of an interrupted training (model without history JSON) are removed and the training
starts over. Each job sets the random seed, so its result does not depend on the order of the jobs.

A search keeps its stations, the keys of SEARCH, MODEL, TRAINING and KS in search.json. Under the same NAME, values and
grids with the same keys can be added to SEARCH (the finished variants are kept); other changes need a new NAME.

Run from the repository root on the server:
    uv run -m experiments.dwd_ifs.hparam_search run                  # all jobs
    uv run -m experiments.dwd_ifs.hparam_search summary              # tables of the finished jobs
Parallel workers on one GPU (GPU memory grows as needed), every n-th job each:
    for i in 1 2 3 4; do
      uv run -m experiments.dwd_ifs.hparam_search run --part $i/4 > logs/dwd_ifs/hparam_search_$i.log 2>&1 &
    done; wait

Output:
    dwd_ifs/Trained_Models/A2E/hparam_search/<NAME>/<variant>/<station>/   models, configs, histories
    dwd_ifs/evaluation/hparam_search/<NAME>/search.json                    stations and settings
    dwd_ifs/evaluation/hparam_search/<NAME>/results/<variant>_<station>.csv   scores per k of one job
    dwd_ifs/evaluation/hparam_search/<NAME>/summary_k<k>.csv               tables of `summary`
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import argparse
import itertools
import json
import time
from dataclasses import asdict, fields, replace

import numpy as np
import pandas as pd
import tensorflow as tf
import a2e
from a2e.layer.encoder import receptive_field

from . import settings
from .data import StationData, model_paths, EVALUATION_DIR, TRAINED_MODELS_DIR

# ---------------------------------------------------------------------------------------------------------------------
# Settings of the search: edit here, then `run` and `summary`
# ---------------------------------------------------------------------------------------------------------------------
NAME = "variables"                  # output folder; a new name starts a new search
SEARCH = [                          # grids; every combination within a grid is one variant
    {"window": [(6, 5)], "d_model": [32, 64], "variables": ["all", "fs10", "wind7", "fs_station"]},
]
REFERENCE = {"window": (6, 5), "d_model": 64, "variables": "all"}  # variant the gains refer to (final configuration)
WIND = ["wind_speed_10m", "u_10m", "v_10m", "wind_speed_100m", "u_100m", "v_100m", "wind_gusts_10m"]
VARIABLE_SETS = {                   # input variables of the key "variables" (window: (seq_len, n_blocks))
    "all": None,                    # all 16 variables of the dataset
    "fs10": WIND + ["temperature_2m", "cloud_cover_low", "shortwave_radiation"],  # chosen at >= 39 of 71 stations
    "wind7": WIND,                  # by the AnEn forward selection (validation 2024); wind7: wind variables only
    "fs_station": "forward_selection",  # variables with weight > 0 in the AnEn forward selection of the station
}
MODEL = {}                          # fixed changes of settings.MODEL for all variants, e.g. {"dropout": 0.2}
TRAINING = {"learning_rate": 1e-3}  # fixed changes of settings.TRAINING["A2E"] for all variants, e.g. {"epochs": 150}
STATIONS = None                     # None: N_STATIONS stations stratified by mean wind before 2024; or list of IDs
N_STATIONS = 8
STATION_SEED = 42
KS = [100, 500, None]               # top-k of the validation evaluation, None: all archive windows
# ---------------------------------------------------------------------------------------------------------------------
# Finished searches (results and summaries in dwd_ifs/evaluation/hparam_search/<name>/):
#   windows: SEARCH = [{"window": [(3, 2), (6, 5)], "d_model": [16, 32, 64]},
#                      {"window": [(16, 5), (76, 5)], "d_model": [16, 32]}],
#            REFERENCE = {"window": (76, 5), "d_model": 32}; variant names T<seq_len>b<n_blocks>_d<d_model>

MODEL_TYPE = "A2E"
CHUNK = 256                         # queries per similarity computation (memory only)
SEARCH_DIR = EVALUATION_DIR / "hparam_search"
TRAINING_FIELDS = {f.name for f in fields(settings.Training)}
ABBREVIATIONS = {"d_model": "d", "dropout": "do", "learning_rate": "lr", "batch_size": "bs", "similarity_metric": "",
                 "g_param": "g", "variables": "v"}
SPECIAL_KEYS = {"window", "variables"}  # search keys that are neither model nor training settings


def k_label(k) -> str:
    return "all" if k is None else str(k)


def search_keys() -> list[str]:
    """Keys of all grids of SEARCH, in order of appearance."""
    return list(dict.fromkeys(key for grid in SEARCH for key in grid))


def check_search():
    keys = search_keys()
    unknown = [key for key in keys if key not in SPECIAL_KEYS and key not in settings.MODEL
               and key not in TRAINING_FIELDS]
    if unknown:
        raise SystemExit(f"Unknown keys in SEARCH: {unknown}; allowed: {sorted(SPECIAL_KEYS)}, "
                         f"{sorted(settings.MODEL)}, {sorted(TRAINING_FIELDS)}")
    unknown_sets = [name for grid in SEARCH for name in grid.get("variables", []) if name not in VARIABLE_SETS]
    if unknown_sets:
        raise SystemExit(f"Unknown variable sets {unknown_sets}; defined in VARIABLE_SETS: {sorted(VARIABLE_SETS)}")
    if any(list(grid) != keys for grid in SEARCH):
        raise SystemExit(f"Every grid of SEARCH needs the keys {keys} in this order.")
    for seq_len, n_blocks in (window for grid in SEARCH for window in grid.get("window", [])):
        rf = receptive_field(seq_len, n_blocks)
        if rf != seq_len:
            raise SystemExit(f"window ({seq_len}, {n_blocks}): receptive field {rf} differs from seq_len {seq_len}.")


def variants() -> list[dict]:
    """Variants of all grids, duplicates once."""
    result = []
    for grid in SEARCH:
        for values in itertools.product(*grid.values()):
            variant = dict(zip(grid, values))
            if variant not in result:
                result.append(variant)
    return result


def variant_name(variant: dict) -> str:
    parts = []
    for key, value in variant.items():
        if key == "window":
            parts.append(f"T{value[0]}_n{value[1]}")
        else:
            parts.append(ABBREVIATIONS.get(key, key) + (f"{value:g}" if isinstance(value, float) else str(value)))
    return "_".join(parts)


def variant_columns(variant: dict) -> dict:
    """Parameters of a variant as result columns (window -> seq_len, n_blocks)."""
    columns = {}
    for key, value in variant.items():
        if key == "window":
            columns.update(seq_len=value[0], n_blocks=value[1])
        else:
            columns[key] = value
    return columns


def model_and_training(variant: dict, data: StationData):
    """ModelConfig and Training of a variant."""
    model = {**settings.MODEL, **MODEL}
    training = replace(settings.TRAINING[MODEL_TYPE], **TRAINING)
    for key, value in variant.items():
        if key == "window":
            model.update(seq_len=value[0], n_blocks=value[1])
        elif key == "variables":
            continue                                       # see variant_data
        elif key in TRAINING_FIELDS:
            training = replace(training, **{key: value})
        else:
            model[key] = value
    config = a2e.io.ModelConfig(model_type=MODEL_TYPE, d_vars=data.n_variables, seed=settings.SEED,
                                key_stride=training.key_stride, **model)
    return config, training


def variable_list(name, station: str, data: StationData):
    """Input variables of the set `name` at a station (None: all variables of the dataset)."""
    variables = VARIABLE_SETS[name]
    if variables == "forward_selection":
        path = TRAINED_MODELS_DIR / "AnEn" / station / f"AnEn_FS_{station}.json"
        weights = json.loads(path.read_text())["weights"]
        return [v for v in data.variables if weights.get(v, 0) > 0]
    return variables


def variant_data(variant: dict, station: str, data: StationData, cache: dict) -> StationData:
    """StationData with the input variables of the variant (`data` for all variables)."""
    variables = variable_list(variant.get("variables", "all"), station, data)
    if variables is None:
        return data
    key = tuple(variables)
    if key not in cache:
        cache[key] = StationData(variables=variables)
    return cache[key]


def select_stations(data: StationData) -> list[str]:
    """STATIONS, or one station per group of the stations sorted by their mean observed wind before validation."""
    if STATIONS:
        return data.stations_from_argv(list(STATIONS))
    end = data.time_index.get_loc(data.validation_start)
    mean_wind = np.nanmean(data.observations[:end, :, 0], axis=0)
    groups = np.array_split(np.argsort(mean_wind, kind="stable"), N_STATIONS)
    rng = np.random.default_rng(STATION_SEED)
    return sorted(data.station_ids[int(rng.choice(group))] for group in groups)


def job_paths(variant: str, config, station: str):
    return model_paths(MODEL_TYPE, f"{MODEL_TYPE}_{config.similarity_metric}_{station}", station,
                       tag=f"hparam_search/{NAME}/{variant}")


def train(data, training, config, paths, station):
    """Trains one model like A2E_Train.py; files of an interrupted run are removed first."""
    if paths["history"].exists():
        return
    for key in ("model", "config"):
        if paths[key].exists():
            print(f"  removing {paths[key]} (interrupted run, no history JSON)")
            paths[key].unlink()
    paths["directory"].mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(settings.SEED)
    features, targets, validation_fraction = data.training_inputs(config, station)
    api = a2e.io.Api(config=config)
    api.train(forecasts=features, observations=targets, save_path=str(paths["model"]),
              test_size=validation_fraction, **settings.train_kwargs(training))


def validation_scores(api, data: StationData, station: str) -> list[dict]:
    """
    Scores on the validation period with the evaluation of the test (static archive, top-k), one dict per k.
    Only rows before test_start are used.
    """
    config = api.config
    end = data.time_index.get_loc(data.test_start)
    features, targets = data.inputs(config, station, end=end)
    first_query_row = data.time_index.get_loc(data.validation_start) - config.time_to_target
    split = a2e.io.evaluation_split(features, targets, config, int(features.shape[0]) - first_query_row)
    queries = data.test_queries(split, station)
    times = data.time_index[split.target_index[queries]]
    if times[0] < data.validation_start or times[-1] >= data.test_start:
        raise ValueError(f"Station {station}: queries from {times[0]} to {times[-1]} outside the validation period.")

    embeddings = api.embed(features, verbose=False)
    embeddings = tf.reshape(embeddings, [-1, embeddings.shape[-1]])
    query = tf.gather(embeddings[split.query], queries)
    keys = tf.boolean_mask(embeddings[split.archive], split.archive_valid)
    values = tf.reshape(tf.boolean_mask(split.y_h, split.archive_valid), [-1])
    y_all = tf.reshape(tf.gather(split.y_t, queries), [-1])
    attention = api.model.cross_attention
    computation = a2e.metrics.computation

    per_k = {k_label(k): {"crps": [], "scrps": [], "bias": []} for k in KS}
    for i in range(0, int(query.shape[0]), CHUNK):
        y = y_all[i:i + CHUNK]
        logits = attention.pairwise_scores(query[i:i + CHUNK], keys)            # (chunk, archive)
        archive_values = tf.broadcast_to(values[None, :], tf.shape(logits))
        for k in KS:
            x, w = attention.attend(logits, archive_values, k=k or False)
            scores = per_k[k_label(k)]
            scores["crps"].append(-computation.compute_crps(x, w, y).numpy().ravel())
            scores["scrps"].append(-computation.compute_scrps(x, w, y).numpy().ravel())
            scores["bias"].append(computation.compute_bias(x, w, y).numpy().ravel())

    rows = []
    for k, scores in per_k.items():
        bias = np.concatenate(scores["bias"])
        rows.append({"k": k, "CRPS": float(np.mean(np.concatenate(scores["crps"]))),
                     "SCRPS": float(np.mean(np.concatenate(scores["scrps"]))),
                     "Bias": float(np.mean(bias)), "RMSE": float(np.sqrt(np.mean(bias ** 2))),
                     "n_queries": len(queries), "n_archive": int(keys.shape[0]),
                     "first_target": str(times[0]), "last_target": str(times[-1])})
    return rows


def training_summary(paths) -> dict:
    """Best epoch, epochs, Keras validation loss and CRPS (m/s) of the best epoch, g at the end, training time."""
    history = json.loads(paths["history"].read_text())
    logs = history["history"]
    best = history["best_epoch"] - (history.get("initial_epoch") or 0) - 1
    saved = json.loads(paths["config"].read_text())
    std = float(np.sqrt(saved["observation_normalizer_variance"][0][0]))
    return {"best_epoch": history["best_epoch"], "epochs_trained": history["epochs_trained"],
            "val_loss": history["best_val_loss"], "val_crps_keras": logs["val_crps"][best] * std,
            "g_end": logs["g"][-1] if logs.get("g") and logs["g"][-1] is not None else np.nan,
            "training_time_s": history["training_time_s"]}


def anen_references(station: str) -> dict:
    """Validation CRPS of AnEn (equal weights, k = 100) and AnEn_FS from the forward selection, NaN if missing."""
    path = TRAINED_MODELS_DIR / "AnEn" / station / f"AnEn_FS_{station}.json"
    if not path.exists():
        return {"AnEn": np.nan, "AnEn_FS": np.nan}
    selection = json.loads(path.read_text())
    return {"AnEn": selection["validation_scores_equal_weights_k100"]["CRPS"],
            "AnEn_FS": selection["validation_scores"]["CRPS"]}


def check_search_file(data: StationData, stations: list[str]):
    """Writes search.json or checks that the existing one has the same settings (values in SEARCH may be added)."""
    searched = set(search_keys()) | ({"seq_len", "n_blocks"} if "window" in search_keys() else set())
    content = json.loads(json.dumps({
        "stations": stations, "search_keys": search_keys(), "model": {**settings.MODEL, **MODEL},
        "training": asdict(replace(settings.TRAINING[MODEL_TYPE], **TRAINING)), "ks": [k_label(k) for k in KS],
        "validation_start": str(data.validation_start), "test_start": str(data.test_start),
        **({"variable_sets": {name: VARIABLE_SETS[name] for grid in SEARCH for name in grid["variables"]}}
           if "variables" in search_keys() else {})}))
    path = SEARCH_DIR / NAME / "search.json"
    if path.exists():
        existing = json.loads(path.read_text())

        def fixed(settings_file: dict) -> dict:
            """Settings without the values that every variant sets (searched model and training keys)."""
            return {key: ({k: v for k, v in value.items() if k not in searched} if key in ("model", "training")
                          else value) for key, value in settings_file.items()}

        existing, compared = fixed(existing), fixed(content)
        changed = sorted(key for key in compared if existing.get(key) != compared[key])
        if changed:
            raise SystemExit(f"{path}: {', '.join(changed)} changed. Start a new search with another NAME.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2))


def run(part: int, n_parts: int):
    check_search()
    data = StationData()
    stations = select_stations(data)
    check_search_file(data, stations)
    results_dir = SEARCH_DIR / NAME / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)   # several workers on one GPU

    all_variants = variants()
    jobs = [(station, variant) for station in stations for variant in all_variants]
    cache = {}                                             # StationData per variable set
    mine = jobs[part - 1::n_parts]
    print(f"Search {NAME}: {len(all_variants)} variants x {len(stations)} stations = {len(jobs)} jobs, "
          f"part {part}/{n_parts} with {len(mine)} jobs")
    print("Stations: " + ", ".join(f"{s} {data.stations.loc[s, 'name']}" for s in stations))
    print("Variants: " + ", ".join(variant_name(v) for v in all_variants))
    for n, (station, variant) in enumerate(mine, 1):
        name = variant_name(variant)
        result = results_dir / f"{name}_{station}.csv"
        if result.exists():
            print(f"[{n}/{len(mine)}] {name} {station}: done, skipped")
            continue
        start = time.perf_counter()
        vdata = variant_data(variant, station, data, cache)
        config, training = model_and_training(variant, vdata)
        print(f"\n[{n}/{len(mine)}] {name} {station}: {variant}, {vdata.n_variables} variables | {training}")
        paths = job_paths(name, config, station)
        train(vdata, training, config, paths, station)

        api = a2e.io.Api(a2e.io.ModelConfig.load_from_json(paths["config"]))
        api.model = tf.keras.models.load_model(paths["model"], compile=False)
        info = {"variant": name, **variant_columns(variant), "station": station, "n_variables": vdata.n_variables,
                **training_summary(paths), **anen_references(station)}
        rows = [{**info, **scores} for scores in validation_scores(api, vdata, station)]
        pd.DataFrame(rows).to_csv(result, index=False)
        print(f"[{n}/{len(mine)}] {name} {station}: val CRPS "
              + ", ".join(f"k={r['k']}: {r['CRPS']:.4f}" for r in rows)
              + f" | AnEn_FS {info['AnEn_FS']:.4f} | {time.perf_counter() - start:.0f} s"
              + f" | all workers: {jobs_done(results_dir, jobs)}/{len(jobs)} jobs done")
        tf.keras.backend.clear_session()


def jobs_done(results_dir, jobs) -> int:
    """Number of jobs with a result file (all workers)."""
    return sum((results_dir / f"{variant_name(variant)}_{station}.csv").exists() for station, variant in jobs)


def summary():
    directory = SEARCH_DIR / NAME
    files = sorted((directory / "results").glob("*.csv"))
    if not files:
        raise SystemExit(f"No results in {directory / 'results'}")
    stations = json.loads((directory / "search.json").read_text())["stations"]
    jobs = [(station, variant) for station in stations for variant in variants()]
    print(f"Search {NAME}: {jobs_done(directory / 'results', jobs)}/{len(jobs)} jobs done")
    results = pd.concat([pd.read_csv(f, dtype={"station": str, "k": str}) for f in files], ignore_index=True)
    parameters = [c for c in variant_columns(variants()[0]) if c in results.columns]
    reference = variant_name(REFERENCE)
    if "n_variables" in results.columns:
        parameters.append("n_variables")
    pd.set_option("display.width", 250)
    for k, by_k in results.groupby("k", sort=False):
        crps = by_k.pivot(index="station", columns="variant", values="CRPS")
        complete = crps.dropna()                                   # stations with a result of every variant
        stations = list(complete.index)
        first = by_k.drop_duplicates("variant").set_index("variant")
        per_station = by_k.set_index(["variant", "station"])
        anen = by_k.drop_duplicates("station").set_index("station").loc[stations, ["AnEn", "AnEn_FS"]]
        rows = []
        for variant in complete.columns:
            row = {"variant": variant, **first.loc[variant, parameters].to_dict(), "CRPS": complete[variant].mean()}
            if "n_variables" in parameters:                # mean over the stations (fs_station differs per station)
                row["n_variables"] = per_station.loc[variant].loc[stations, "n_variables"].mean()
            for label, ref in [("ref", complete[reference] if reference in complete else None),
                               ("AnEn_FS", anen["AnEn_FS"]), ("AnEn", anen["AnEn"])]:
                if ref is None or ref.isna().all():
                    continue
                gain = 1 - complete[variant] / ref                 # > 0: lower CRPS than the reference
                n = int(gain.notna().sum())
                row[f"gain_vs_{label}"] = gain.mean()
                row[f"se_vs_{label}"] = gain.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                row[f"better_than_{label}"] = f"{int((gain > 0).sum())}/{n}"
            sel = per_station.loc[variant].loc[stations]
            row.update({"val_loss": sel["val_loss"].mean(), "best_epoch": sel["best_epoch"].mean(),
                        "train_min": sel["training_time_s"].mean() / 60})
            rows.append(row)
        table = pd.DataFrame(rows).sort_values("CRPS").set_index("variant")
        table.to_csv(directory / f"summary_k{k}.csv")
        missing = sorted(set(results["station"]) - set(stations))
        print(f"\nk = {k}: validation 2024, mean over {len(stations)} stations with all {complete.shape[1]} variants"
              + (f" (incomplete: {', '.join(missing)})" if missing else "")
              + f"; gain = 1 - CRPS / CRPS_reference, se over stations; ref = {reference}")
        print(f"AnEn: {anen['AnEn'].mean():.4f}, AnEn_FS: {anen['AnEn_FS'].mean():.4f} (fitted on this period)")
        print(table.round(4).to_string())
    print(f"\nWritten to {directory}")


def main():
    parser = argparse.ArgumentParser(description="Grid search of A2E, settings at the top of hparam_search.py.")
    parser.add_argument("command", choices=["run", "summary"])
    parser.add_argument("--part", default="1/1", help="i/n: every n-th job starting with the i-th (parallel workers)")
    args = parser.parse_args()
    if args.command == "summary":
        summary()
        return
    part, n_parts = (int(x) for x in args.part.split("/"))
    if not 1 <= part <= n_parts:
        parser.error("--part must be i/n with 1 <= i <= n")
    run(part, n_parts)


if __name__ == "__main__":
    main()
