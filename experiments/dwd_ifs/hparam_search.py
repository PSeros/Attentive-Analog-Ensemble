"""
Grid search over model and training parameters of A2E and SA2E on the DWD/IFS dataset.

The searches are defined in SEARCHES below, one entry per search name: model type (A2E or SA2E), grids (search),
reference variant, fixed changes of the model and training settings, stations. The command line selects a search with
--name (default DEFAULT_SEARCH). The grids are a list; every combination of the values of one grid is one variant, and the
variants of all grids are run (duplicates once). Keys of the grids:
    "window"                    (seq_len, n_blocks); the receptive field of the encoder must equal seq_len
    "variables"                 name of an input variable set in VARIABLE_SETS (default: all variables)
    "seed"                      random seed of the training (default settings.SEED); repeats with other seeds
                                measure the seed noise, see `summary`
    keys of settings.MODEL     e.g. "d_model", "dropout", "similarity_metric" (pairwise metrics only),
                                "input_noise", "predictor_dropout", "key_dropout" (regularization of the training)
    fields of settings.Training e.g. "learning_rate", "batch_size", "epochs", "weight_decay"
    keys of settings.SPATIAL   SA2E only: "neighbours" (nearest stations of the dataset as further locations, 0: the
                                station alone), "locations_kernel_size" (odd kernel over the location axis)
All other values come from settings.MODEL, settings.SPATIAL and settings.TRAINING[<model type>], changed by the model
and training entries of the search.

Encoder: each block stacks L dilated causal convolutions (kernel 2), L = smallest value with n_blocks · 2^L >= seq_len,
and the receptive field is 1 + n_blocks · (2^L − 1). With L = 1 (one convolution per block), seq_len = n_blocks + 1,
so n_blocks can be at most seq_len − 1. Valid pairs: a2e.layer.encoder.receptive_field(seq_len, n_blocks) == seq_len.
SA2E (spatial encoder): every convolution has the kernel (2, locations_kernel_size) over (time, locations), and the
projection to d_model the kernel (1, d_loc) with "same" padding. The features of the station (position 0 of the location
axis) depend on the locations 0 ... min(d_loc, 1 + floor(d_loc / 2) + n_blocks · L · (locations_kernel_size − 1) / 2)
− 1; the embedding is the mean over all positions of the location axis, so it depends on every location. With T6_n5
(L = 1) and kernel 3, the features of the station depend on all locations up to d_loc = 12.

Stations: the stations of the search, or N_STATIONS stations stratified by the mean observed wind speed before the
validation period: the stations are sorted by this mean, split into N_STATIONS groups of equal size and one station is
drawn per group (STATION_SEED). The selection uses no data of the validation or test period.

Selection criterion: CRPS on the validation period, evaluated like the test: queries with target times in the
validation period (common queries, StationData.test_queries), rolling archive (each query uses all earlier windows
whose value is known at its issue time, a2e.io.rolling_archive), softmax over the top-k logits for k in KS ("all":
every usable archive window). Rows of the test period are not read. The Keras validation loss of the training
(rolling archive of `lookback` windows) is reported as well.
In-sample diagnostic (INSAMPLE_START, None: off): the same evaluation on the training targets from INSAMPLE_START to
the validation period (rolling archive from INSAMPLE_START on), columns <metric>_insample; `summary` reports their
mean and gap = mean over the stations of CRPS / CRPS_insample - 1, the generalization gap of the variant. The
difficulty of the two years differs, so only differences of the gap between variants are meaningful.
Reference values on the same period: AnEn with equal weights (k of the evaluation) and AnEn with the predictor weights and k of
the forward selection (AnEn_Train.py, validation_scores of AnEn_FS_<station>.json, NaN if missing). The forward
selection was fitted on this period, so its validation CRPS is optimistic.
Seeds: all variants of one setting share the seed of the reference run, so the seed noise of this single run is in
every gain but not in se. With "seed" in SEARCH and several seeds of the reference, `summary` adds a table per k of the
settings (variants without the seed): CRPS averaged over the seeds of each station, gain over the reference averaged
the same way, and the seed noise (standard deviation of the CRPS over the seeds of a station, relative, mean over the
stations).

Jobs: one training and validation evaluation per (station, variant), ordered by station, so that paired comparisons
of all variants are available station by station. A job is skipped if its result file exists; a model with history
JSON is not trained again. Files of an interrupted training (model without history JSON) are removed and the training
starts over. Each job sets the random seed, so its result does not depend on the order of the jobs.

A search keeps its model type, stations, the keys of its grids, model and training settings and KS in search.json.
Under the same name, values and grids with the same keys can be added (the finished variants are kept); other changes
need a new name.

Run from the repository root on the server:
    uv run -m experiments.dwd_ifs.hparam_search run                            # all jobs of DEFAULT_SEARCH
    uv run -m experiments.dwd_ifs.hparam_search run --name sa2e_neighbours     # all jobs of this search
    uv run -m experiments.dwd_ifs.hparam_search summary --name sa2e_neighbours # tables of the finished jobs
Parallel workers on one GPU (GPU memory grows as needed), every n-th job each:
    for i in 1 2 3 4; do
      uv run -m experiments.dwd_ifs.hparam_search run --name sa2e_neighbours --part $i/4 \
        > logs/dwd_ifs/hparam_search_$i.log 2>&1 &
    done; wait

Output:
    dwd_ifs/Trained_Models/<model type>/hparam_search/<NAME>/<variant>/<station>/   models, configs, histories
    dwd_ifs/evaluation/hparam_search/<NAME>/search.json                    stations and settings
    dwd_ifs/evaluation/hparam_search/<NAME>/results/<variant>_<station>.csv   scores per k of one job
    dwd_ifs/evaluation/hparam_search/<NAME>/summary_k<k>.csv               tables of `summary`
    dwd_ifs/evaluation/hparam_search/<NAME>/summary_seeds_k<k>.csv         tables over the seeds (see Seeds)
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
from .AnEn_Train import equal_weights_scores

# ---------------------------------------------------------------------------------------------------------------------
# Searches: edit here, then `run --name <name>` and `summary --name <name>`
# ---------------------------------------------------------------------------------------------------------------------
DEFAULT_SEARCH = "sa2e_neighbours"  # search of the command line without --name
SEEDS = [1, 2]                      # further seeds of stage 2 of "regularization"
# Stations of the A2E hyperparameter searches, also the tuning stations of Deep Analog (deepanalog/prepare_data.py)
TUNING_STATIONS = ["04036", "05327", "05347", "05404", "05440", "05877", "06211", "07410"]
_REGULARIZATION = {"weight_decay": [0.004], "input_noise": [0.0], "predictor_dropout": [0.0], "key_dropout": [0.0],
                   "learning_rate": [1e-3], "seed": [settings.SEED]}
SEARCHES = {
    # Window (seq_len, n_blocks; the receptive field equals seq_len) and d_model of A2E with the training settings of
    # A2E. Reference: T76_n5 with d_model 32, the earlier default configuration.
    "windows": dict(
        model_type="A2E",
        search=[
            {"window": [(3, 2), (6, 5)], "d_model": [16, 32, 64]},
            {"window": [(16, 5), (76, 5)], "d_model": [16, 32]},
        ],
        reference={"window": (76, 5), "d_model": 32},
        model={},
        training={},
        stations=None,
    ),
    # Stage 1: one factor at a time around T6_n5_d64, validation period 2024 (reference: weight decay 0.004 = Keras
    # default, no input noise, no predictor or key dropout, learning rate 1e-3). Result (k = 100, 8 stations): only
    # weight decay 0.1 (+0.47 % ± 0.13) and 0.3 (+0.35 % ± 0.16) and learning rate 3e-4 (+0.36 % ± 0.13) gain more
    # than 2 se; input noise, predictor and key dropout are neutral or worse. Stage 2: learning rate 3e-4 with weight
    # decay (AdamW decays per step by lr · wd: wd 0.3 at lr 3e-4 is about wd 0.1 at lr 1e-3), and two more seeds of the
    # reference and of the winners (the single reference run of stage 1 is in every gain, its seed noise not in se).
    "regularization": dict(
        model_type="A2E",
        search=[
            {**_REGULARIZATION, "weight_decay": [0.004, 0.03, 0.1, 0.3, 1.0, 3.0]},  # AdamW: w -= lr · wd · w
            {**_REGULARIZATION, "input_noise": [0.05, 0.1, 0.2, 0.4]},        # std, units of the normalized forecasts
            {**_REGULARIZATION, "predictor_dropout": [0.1, 0.2, 0.3, 0.5]},   # of 16 variables, one mask per step
            {**_REGULARIZATION, "key_dropout": [0.1, 0.25, 0.5, 0.75]},       # of the 17515 archive windows of a query
            {**_REGULARIZATION, "learning_rate": [1e-4, 3e-4, 3e-3]},         # initial value, then the decay
            # Stage 2
            {**_REGULARIZATION, "learning_rate": [3e-4], "weight_decay": [0.1, 0.3, 1.0]},
            {**_REGULARIZATION, "seed": SEEDS},                                # reference
            {**_REGULARIZATION, "weight_decay": [0.1], "seed": SEEDS},
            {**_REGULARIZATION, "learning_rate": [3e-4], "seed": SEEDS},
            {**_REGULARIZATION, "weight_decay": [0.1], "learning_rate": [3e-4], "seed": SEEDS},  # best of lr x wd
        ],
        reference={"weight_decay": 0.004, "input_noise": 0.0, "predictor_dropout": 0.0, "key_dropout": 0.0,
                   "learning_rate": 1e-3, "seed": settings.SEED},
        model={"seq_len": 6, "n_blocks": 5, "d_model": 64},   # configuration at the time of the search
        training={"epochs": 200},   # room for lr 1e-4; early stopping ends the other runs before
        stations=None,
    ),
    # SA2E: number of neighbours (nearest stations of the dataset, median distance of the grid points 41 km to the
    # nearest, 99 km to the 5th and 128 km to the 8th) and kernel over the location axis, with the configuration of
    # A2E (settings.py). Reference: no neighbours (d_loc = 1, the encoder of A2E as a spatial encoder).
    # Kernel 1: the locations are combined only by the projection (kernel (1, d_loc)) and the mean over the locations.
    "sa2e_neighbours": dict(
        model_type="SA2E",
        search=[
            {"neighbours": [0], "locations_kernel_size": [3]},
            {"neighbours": [2, 5, 8], "locations_kernel_size": [1, 3]},
        ],
        reference={"neighbours": 0, "locations_kernel_size": 3},
        model={},
        training={},
        stations=TUNING_STATIONS,
    ),
}
WIND = ["wind_speed_10m", "u_10m", "v_10m", "wind_speed_100m", "u_100m", "v_100m", "wind_gusts_10m"]
VARIABLE_SETS = {                   # input variables of the key "variables" (window: (seq_len, n_blocks))
    "all": None,                    # all 16 variables of the dataset
    "fs10": WIND + ["temperature_2m", "cloud_cover_low", "shortwave_radiation"],  # chosen at >= 39 of 71 stations
    "wind7": WIND,                  # by the AnEn forward selection (validation period); wind7: wind variables only
    "fs_station": "forward_selection",  # variables with weight > 0 in the AnEn forward selection of the station
}
N_STATIONS = 8                      # searches without stations: stratified selection, see select_stations
STATION_SEED = 42
KS = [100, 500, None]               # top-k of the validation evaluation, None: all archive windows
INSAMPLE_START = "2022-01-01"       # in-sample diagnostic on the training targets from here on (None: off)
# ---------------------------------------------------------------------------------------------------------------------
# Finished searches before SEARCHES (results and summaries in dwd_ifs/evaluation/hparam_search/<name>/):
#   variables: SEARCH = [{"window": [(6, 5)], "d_model": [32, 64], "variables": ["all", "fs10", "wind7", "fs_station"]}],
#              REFERENCE = {"window": (6, 5), "d_model": 64, "variables": "all"}

# Settings of the selected search (select_search)
NAME = MODEL_TYPE = SEARCH = REFERENCE = MODEL = TRAINING = STATIONS = None


def select_search(name: str) -> None:
    """Sets NAME, MODEL_TYPE, SEARCH, REFERENCE, MODEL, TRAINING and STATIONS to the search `name` of SEARCHES."""
    global NAME, MODEL_TYPE, SEARCH, REFERENCE, MODEL, TRAINING, STATIONS
    if name not in SEARCHES:
        raise SystemExit(f"Unknown search {name!r}; defined in SEARCHES: {sorted(SEARCHES)}")
    entry = SEARCHES[name]
    NAME, MODEL_TYPE = name, entry["model_type"]
    SEARCH, REFERENCE = entry["search"], entry["reference"]
    MODEL, TRAINING, STATIONS = entry["model"], entry["training"], entry["stations"]


select_search(DEFAULT_SEARCH)

CHUNK = 256                         # queries per similarity computation (memory only)
SEARCH_DIR = EVALUATION_DIR / "hparam_search"
TRAINING_FIELDS = {f.name for f in fields(settings.Training)}
ABBREVIATIONS = {"d_model": "d", "dropout": "do", "learning_rate": "lr", "batch_size": "bs", "similarity_metric": "",
                 "g_param": "g", "variables": "v", "weight_decay": "wd", "input_noise": "in",
                 "predictor_dropout": "pd", "key_dropout": "kd", "seed": "s", "neighbours": "nb",
                 "locations_kernel_size": "lk"}
# Values of model and training keys that searches before these keys existed used implicitly (check_search_file)
LEGACY_DEFAULTS = {"weight_decay": 0.004, "input_noise": 0.0, "predictor_dropout": 0.0, "key_dropout": 0.0}
SPECIAL_KEYS = {"window", "variables", "seed"}  # search keys that are neither model nor training settings


def k_label(k) -> str:
    return "all" if k is None else str(k)


def search_keys() -> list[str]:
    """Keys of all grids of SEARCH, in order of appearance."""
    return list(dict.fromkeys(key for grid in SEARCH for key in grid))


def spatial_keys() -> set:
    """Keys of settings.SPATIAL, search keys of SA2E only."""
    return set(settings.SPATIAL) if MODEL_TYPE == "SA2E" else set()


def check_search():
    keys = search_keys()
    unknown = [key for key in keys if key not in SPECIAL_KEYS and key not in settings.MODEL
               and key not in TRAINING_FIELDS and key not in spatial_keys()]
    if unknown:
        raise SystemExit(f"Unknown keys in the search {NAME}: {unknown}; allowed: {sorted(SPECIAL_KEYS)}, "
                         f"{sorted(settings.MODEL)}, {sorted(TRAINING_FIELDS)}, {sorted(spatial_keys())}")
    for grid in SEARCH:
        if any(n < 0 for n in grid.get("neighbours", [])):
            raise SystemExit(f"neighbours must be >= 0: {grid['neighbours']}")
        if any(k < 1 or k % 2 == 0 for k in grid.get("locations_kernel_size", [])):
            raise SystemExit(f"locations_kernel_size must be odd: {grid['locations_kernel_size']}")
    unknown_sets = [name for grid in SEARCH for name in grid.get("variables", []) if name not in VARIABLE_SETS]
    if unknown_sets:
        raise SystemExit(f"Unknown variable sets {unknown_sets}; defined in VARIABLE_SETS: {sorted(VARIABLE_SETS)}")
    if any(list(grid) != keys for grid in SEARCH):
        raise SystemExit(f"Every grid of the search {NAME} needs the keys {keys} in this order.")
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


def model_and_training(variant: dict, data: StationData, station: str = None):
    """ModelConfig and Training of a variant; SA2E: with the location axis of `station` (settings.set_spatial)."""
    model = {**settings.MODEL, **MODEL}
    spatial = dict(settings.SPATIAL)
    training = replace(settings.TRAINING[MODEL_TYPE], **TRAINING)
    for key, value in variant.items():
        if key == "window":
            model.update(seq_len=value[0], n_blocks=value[1])
        elif key in ("variables", "seed"):
            continue                                       # see variant_data and below
        elif key in TRAINING_FIELDS:
            training = replace(training, **{key: value})
        elif key in spatial_keys():
            spatial[key] = value
        else:
            model[key] = value
    config = a2e.io.ModelConfig(model_type=MODEL_TYPE, d_vars=data.n_variables,
                                seed=int(variant.get("seed", settings.SEED)), key_stride=training.key_stride, **model)
    if MODEL_TYPE == "SA2E":
        settings.set_spatial(config, data, station, **spatial)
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
    tf.keras.utils.set_random_seed(config.seed)
    features, targets, validation_fraction = data.training_inputs(config, station)
    api = a2e.io.Api(config=config)
    api.train(forecasts=features, observations=targets, save_path=str(paths["model"]),
              test_size=validation_fraction, **settings.train_kwargs(training))


def validation_scores(api, data: StationData, station: str) -> list[dict]:
    """
    Scores on the validation period with the evaluation of the test (rolling archive, top-k), one dict per k.
    Only rows before test_start are used.
    """
    return period_scores(api, data, station, data.validation_start, data.test_start)


def period_scores(api, data: StationData, station: str, start, end) -> list[dict]:
    """
    Scores of the queries with target times from `start` to before `end`, evaluated like the test: common queries,
    rolling archive (each query uses all windows whose value is known at its issue time), top-k. One dict per k.
    Only rows before `end` are used.
    """
    config = api.config
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    features, targets = data.inputs(config, station, end=data.time_index.get_loc(end))
    first_query_row = data.time_index.get_loc(start) - config.time_to_target
    split = a2e.io.evaluation_split(features, targets, config, int(features.shape[0]) - first_query_row)
    queries = data.test_queries(split, station)
    times = data.time_index[split.target_index[queries]]
    if times[0] < start or times[-1] >= end:
        raise ValueError(f"Station {station}: queries from {times[0]} to {times[-1]} outside {start} to {end}.")

    embeddings = api.embed(features, verbose=False)
    embeddings = tf.reshape(embeddings, [-1, embeddings.shape[-1]])
    query = tf.gather(embeddings[split.query], queries)
    rolling = a2e.io.rolling_archive(features, targets, config, split)
    n_usable = tf.constant(rolling.usable_counts()[queries], tf.int32)
    keys = tf.boolean_mask(embeddings[rolling.archive], rolling.archive_valid)
    values = tf.reshape(tf.boolean_mask(rolling.y_h, rolling.archive_valid), [-1])
    positions = tf.range(tf.shape(keys)[0])[None, :]
    y_all = tf.reshape(tf.gather(split.y_t, queries), [-1])
    attention = api.model.cross_attention
    computation = a2e.metrics.computation

    per_k = {k_label(k): {"crps": [], "scrps": [], "bias": []} for k in KS}
    for i in range(0, int(query.shape[0]), CHUNK):
        y = y_all[i:i + CHUNK]
        logits = attention.pairwise_scores(query[i:i + CHUNK], keys)            # (chunk, archive)
        archive_values = tf.broadcast_to(values[None, :], tf.shape(logits))
        key_mask = positions < n_usable[i:i + CHUNK, None]                      # rolling archive
        for k in KS:
            x, w = attention.attend(logits, archive_values, k=k or False, key_mask=key_mask)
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
                     "n_queries": len(queries), "n_archive": int(n_usable[0]),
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
    """Validation CRPS of AnEn (equal weights, k of AnEn_Train) and AnEn_FS from the forward selection, NaN if missing."""
    path = TRAINED_MODELS_DIR / "AnEn" / station / f"AnEn_FS_{station}.json"
    if not path.exists():
        return {"AnEn": np.nan, "AnEn_FS": np.nan}
    selection = json.loads(path.read_text())
    return {"AnEn": equal_weights_scores(selection)[1]["CRPS"],
            "AnEn_FS": selection["validation_scores"]["CRPS"]}


def check_search_file(data: StationData, stations: list[str]):
    """Writes search.json or checks that the existing one has the same settings (values in SEARCH may be added)."""
    searched = set(search_keys()) | ({"seq_len", "n_blocks"} if "window" in search_keys() else set())
    content = json.loads(json.dumps({
        "model_type": MODEL_TYPE, "stations": stations, "search_keys": search_keys(),
        "model": {**settings.MODEL, **MODEL}, **({"spatial": settings.SPATIAL} if MODEL_TYPE == "SA2E" else {}),
        "training": asdict(replace(settings.TRAINING[MODEL_TYPE], **TRAINING)), "ks": [k_label(k) for k in KS],
        "validation_start": str(data.validation_start), "test_start": str(data.test_start),
        "insample_start": INSAMPLE_START,
        **({"variable_sets": {name: VARIABLE_SETS[name] for grid in SEARCH for name in grid["variables"]}}
           if "variables" in search_keys() else {})}))
    path = SEARCH_DIR / NAME / "search.json"
    if path.exists():
        existing = json.loads(path.read_text())
        # Searches started before a key existed: its value then (LEGACY_DEFAULTS; the in-sample diagnostic adds
        # columns only, jobs without it keep their results)
        for key in ("model", "training"):
            for name, value in LEGACY_DEFAULTS.items():
                if name in content[key]:
                    existing[key].setdefault(name, value)
        existing.setdefault("insample_start", content["insample_start"])
        existing.setdefault("model_type", "A2E")           # searches before SA2E

        def fixed(settings_file: dict) -> dict:
            """Settings without the values that every variant sets (searched model and training keys)."""
            return {key: ({k: v for k, v in value.items() if k not in searched}
                          if key in ("model", "training", "spatial") else value)
                    for key, value in settings_file.items()}

        existing, compared = fixed(existing), fixed(content)
        changed = sorted(key for key in compared if existing.get(key) != compared[key])
        if changed:
            raise SystemExit(f"{path}: {', '.join(changed)} changed. Start a new search under another name.")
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
    print(f"Search {NAME} ({MODEL_TYPE}): {len(all_variants)} variants x {len(stations)} stations = {len(jobs)} jobs, "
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
        config, training = model_and_training(variant, vdata, station)
        print(f"\n[{n}/{len(mine)}] {name} {station}: {variant}, {vdata.n_variables} variables | {training}"
              + (f" | locations {', '.join(config.location_ids)}" if MODEL_TYPE == "SA2E" else ""))
        paths = job_paths(name, config, station)
        train(vdata, training, config, paths, station)

        api = a2e.io.Api(a2e.io.ModelConfig.load_from_json(paths["config"]))
        api.model = tf.keras.models.load_model(paths["model"], compile=False)
        info = {"variant": name, **variant_columns(variant), "station": station, "n_variables": vdata.n_variables,
                **training_summary(paths), **anen_references(station)}
        rows = [{**info, **scores} for scores in validation_scores(api, vdata, station)]
        if INSAMPLE_START:                                 # same order of k as the validation rows
            insample = period_scores(api, vdata, station, pd.Timestamp(INSAMPLE_START, tz="UTC"),
                                     vdata.validation_start)
            for row, scores in zip(rows, insample):
                row.update({f"{metric}_insample": scores[metric] for metric in ("CRPS", "SCRPS", "Bias")})
        pd.DataFrame(rows).to_csv(result, index=False)
        print(f"[{n}/{len(mine)}] {name} {station}: val CRPS "
              + ", ".join(f"k={r['k']}: {r['CRPS']:.4f}" for r in rows)
              + (f" | in-sample CRPS k={rows[0]['k']}: {rows[0]['CRPS_insample']:.4f}" if INSAMPLE_START else "")
              + f" | AnEn_FS {info['AnEn_FS']:.4f} | {time.perf_counter() - start:.0f} s"
              + f" | all workers: {jobs_done(results_dir, jobs)}/{len(jobs)} jobs done")
        tf.keras.backend.clear_session()


def jobs_done(results_dir, jobs) -> int:
    """Number of jobs with a result file (all workers)."""
    return sum((results_dir / f"{variant_name(variant)}_{station}.csv").exists() for station, variant in jobs)


def insample_gap(per_station: pd.DataFrame, variant: str, stations: list[str]):
    """CRPS / CRPS_insample - 1 per station of a variant, None without in-sample results at all `stations`."""
    if "CRPS_insample" not in per_station.columns:
        return None
    sel = per_station.loc[variant].loc[stations]
    if sel["CRPS_insample"].isna().any():
        return None
    return sel["CRPS"] / sel["CRPS_insample"] - 1


def without_seed(variant: dict) -> dict:
    return {key: value for key, value in variant.items() if key != "seed"}


def seed_table(complete: pd.DataFrame, first: pd.DataFrame, parameters: list[str]):
    """
    Settings (variants without the seed) over their seeds, None unless the reference has several seeds. Per station:
    CRPS averaged over the seeds of the setting, gain over the reference CRPS averaged over its seeds (mean, se over
    the stations), seed_sd = std of the CRPS over the seeds / their mean (mean over the stations).
    `complete`: CRPS per station (rows) and variant (columns) at the stations with a result of every variant;
    `first`: one result row per variant (parameter columns).
    """
    setting_of = {variant_name(v): variant_name(without_seed(v)) for v in variants()}
    groups = {}
    for variant in complete.columns:
        if variant in setting_of:
            groups.setdefault(setting_of[variant], []).append(variant)
    reference = variant_name(without_seed(REFERENCE))
    if len(groups.get(reference, [])) < 2:
        return None
    reference_crps = complete[groups[reference]].mean(axis=1)
    columns = [p for p in parameters if p not in ("seed", "n_variables")]
    rows = []
    for setting, members in groups.items():
        crps = complete[members]
        gain = 1 - crps.mean(axis=1) / reference_crps
        n = len(gain)
        rows.append({"setting": setting, **first.loc[members[0], columns].to_dict(), "n_seeds": len(members),
                     "CRPS": crps.mean(axis=1).mean(), "gain_vs_ref": gain.mean(),
                     "se_vs_ref": gain.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                     "better_than_ref": f"{int((gain > 0).sum())}/{n}",
                     "seed_sd": (crps.std(axis=1, ddof=1) / crps.mean(axis=1)).mean() if len(members) > 1
                     else np.nan})
    return pd.DataFrame(rows).sort_values("CRPS").set_index("setting")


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
            gap = insample_gap(per_station, variant, stations)
            if gap is not None:                            # generalization gap, paired difference to the reference
                row.update({"CRPS_insample": sel["CRPS_insample"].mean(), "gap": gap.mean()})
                gap_ref = insample_gap(per_station, reference, stations) if reference in complete else None
                if gap_ref is not None and len(stations) > 1:
                    difference = gap - gap_ref
                    row.update({"gap_vs_ref": difference.mean(),
                                "se_gap_vs_ref": difference.std(ddof=1) / np.sqrt(len(stations))})
            rows.append(row)
        table = pd.DataFrame(rows).sort_values("CRPS").set_index("variant")
        table.to_csv(directory / f"summary_k{k}.csv")
        missing = sorted(set(results["station"]) - set(stations))
        print(f"\nk = {k}: validation period, mean over {len(stations)} stations with all {complete.shape[1]} variants"
              + (f" (incomplete: {', '.join(missing)})" if missing else "")
              + f"; gain = 1 - CRPS / CRPS_reference, se over stations; ref = {reference}"
              + ("; gap = CRPS / CRPS_insample - 1 (in-sample from " + str(INSAMPLE_START) + ")"
                 if "gap" in table.columns else ""))
        print(f"AnEn: {anen['AnEn'].mean():.4f}, AnEn_FS: {anen['AnEn_FS'].mean():.4f} (fitted on this period)")
        print(table.round(4).to_string())
        seeds = seed_table(complete, first, parameters)
        if seeds is not None:
            seeds.to_csv(directory / f"summary_seeds_k{k}.csv")
            n_reference = int(seeds.loc[variant_name(without_seed(REFERENCE)), "n_seeds"])
            print(f"\nk = {k}, settings over their seeds: CRPS averaged over the seeds per station; gain over the "
                  f"reference averaged over its {n_reference} seeds, se over the {len(stations)} stations; "
                  f"seed_sd = std of the CRPS over the seeds / CRPS")
            print(seeds.round(4).to_string())
    print(f"\nWritten to {directory}")


def main():
    parser = argparse.ArgumentParser(description="Grid search of A2E and SA2E (SEARCHES in hparam_search.py).")
    parser.add_argument("command", choices=["run", "summary"])
    parser.add_argument("--name", default=DEFAULT_SEARCH, choices=sorted(SEARCHES),
                        help=f"search, default {DEFAULT_SEARCH}")
    parser.add_argument("--part", default="1/1", help="i/n: every n-th job starting with the i-th (parallel workers)")
    args = parser.parse_args()
    select_search(args.name)
    if args.command == "summary":
        summary()
        return
    part, n_parts = (int(x) for x in args.part.split("/"))
    if not 1 <= part <= n_parts:
        parser.error("--part must be i/n with 1 <= i <= n")
    run(part, n_parts)


if __name__ == "__main__":
    main()
