"""
Model configuration and training settings of the DWD/IFS experiments, shared by the training scripts and the
throughput test.

Model: configuration of the paper (Table 1) with the IFS HRES forecast variables as inputs and no observation inputs.
Window length, number of blocks and d_model: seq_len 6 with 5 blocks and d_model 64, for A2E and CA2E. In the grid
search on the validation period 2023 (hparam_search.py, search "windows", 8 stations) the three best variants
T16_n5_d32, T6_n5_d32 and T6_n5_d64 do not differ significantly (T6_n5_d64 +0.23 % CRPS against T16_n5_d32, exact
paired sign-flip test, p = 0.20); T6_n5_d64 has the shortest training time of the three. MODEL_TAGS: changes of MODEL
for the models of a tag (T3: the window of AnEn, euclidean: Euclidean distance).
The temperature of the cross-attention is trained as log τ (g_param "log_tau", τ = 1/g), starting at
τ_0 = 1/g_0 = 1/log2(N² − N), without weight decay.
Regularization: dropout 0.3 in the encoder; input_noise, predictor_dropout and key_dropout (A2E.attention_logits)
are off (0) in the final configuration, they are searched in hparam_search.py (search "regularization").
Learning rate 1e-3 and weight decay 0.1 of A2E were kept from that search. It ran on an earlier version of the dataset
(71 stations, validation period 2024, which is the test period now) with seq_len 6, 5 blocks and d_model 64: CRPS
−0.33 % against the Keras default 0.004 (8 stations, 3 seeds); neutral to worse: input noise, predictor and key dropout.
CA2E uses 0.004 (not searched).
SA2E: the configuration of A2E (MODEL, training of A2E) with the forecasts of further locations on a location axis
(SPATIAL): the station itself and its nearest stations of the dataset (distance between their IFS grid points),
convolutions over the location axis with `locations_kernel_size`. The number of neighbours and the kernel are searched
in hparam_search.py (search "sa2e_neighbours"); until then SPATIAL holds the values of the paper (5 neighbours,
kernel 3).
Training: SCRPS loss, AdamW (decoupled weight decay `weight_decay`) with constant learning rate for `decay_start`
epochs, then lr · exp(-decay_rate) per epoch, early stopping on the validation loss, the weights of the best epoch
are saved (Api.train).

The values of TRAINING are the defaults of the training scripts. Each can be overridden on the command line for test
runs, e.g. `--batch-size 256 --learning-rate 2e-4 --tag b256`; runs with a tag are written to
Trained_Models/<model type>/<tag>/ and do not touch the default models.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, fields, replace

import tensorflow as tf
import a2e

SEED = 42

MODEL = dict(
    similarity_metric="cosine_similarity",
    d_model=64,
    n_blocks=5,
    seq_len=6,                 # receptive field 1 + 5·(2^1 − 1) = 6: x_{t-4} ... x_{t+1}
    lookback=8760 * 2,         # 2 years
    foresight=1,               # t+1
    time_to_target=2,
    dropout=0.3,
    g_param="log_tau",         # similarity / τ with τ = exp(w): trained weight w = log τ, starts at −log g_0
    input_noise=0.0,           # training only: std of Gaussian noise on the normalized forecasts
    predictor_dropout=0.0,     # training only: drop rate of whole forecast variables (per series and step)
    key_dropout=0.0,           # training only: mask rate of the archive windows of a query
)

# Changes of MODEL for the models of a tag (--tag of the training scripts); other tags use MODEL
MODEL_TAGS = {
    # window of AnEn, receptive field 1 + 2·(2^1 − 1) = 3: x_{t-1} ... x_{t+1}
    "T3": dict(seq_len=3, n_blocks=2),
    # ablation of the similarity (A2E and CA2E)
    "euclidean": dict(similarity_metric="euclidean_distance"),
}

SPATIAL = dict(
    neighbours=5,              # SA2E: nearest stations of the dataset as further locations (d_loc = neighbours + 1)
    locations_kernel_size=3,   # SA2E: kernel of the convolutions over the location axis
)


@dataclass(frozen=True)
class Training:
    batch_size: int = 256               # queries per training step (CA2E: over all series of the step)
    learning_rate: float = 1e-3
    epochs: int = 100
    patience: int = 15                 # early stopping on val_loss
    min_delta: float = 1e-4
    decay_start: int = 5               # epochs with constant learning rate
    decay_rate: float = 0.01           # then lr · exp(-decay_rate) per epoch
    key_stride: int = 1                # every n-th archive window as key (1: all)
    sites_per_step: int = 1            # CA2E: station series encoded per training step
    jit_compile: str = "auto"          # XLA: "auto" (Keras: on for GPUs), "on", "off"
    steps_per_execution: int = 1       # training steps per call of the compiled train function
    weight_decay: float = 0.004         # AdamW, per step w -= lr · weight_decay · w (0.004: Keras default)


TRAINING = {
    "A2E": Training(weight_decay=0.1),   # weight decay: hparam_search "regularization"
    "CA2E": Training(sites_per_step=4),
    "SA2E": Training(weight_decay=0.1),  # as A2E
}

# Configuration fields of a finished model that must agree with the current settings to keep it (training scripts)
CHECKED = ["similarity_metric", "d_model", "n_blocks", "seq_len", "lookback", "foresight", "time_to_target", "dropout",
           "g_param", "input_noise", "predictor_dropout", "key_dropout", "d_vars", "location_ids", "d_loc",
           "locations_kernel_size"]


def model_config(model_type: str, data, training: Training, stations=None, spatial=None,
                 tag: str | None = None) -> a2e.io.ModelConfig:
    """
    ModelConfig of the paper (MODEL with the changes MODEL_TAGS[tag]) with the forecast variables of `data`; CA2E with
    the stations of the model (`stations`: list of IDs); SA2E with the station `stations` (ID) and its neighbours
    (`spatial`, default SPATIAL).
    """
    config = a2e.io.ModelConfig(model_type=model_type, d_vars=data.n_variables, seed=SEED,
                                key_stride=training.key_stride, **{**MODEL, **MODEL_TAGS.get(tag, {})})
    if model_type == "CA2E":
        config.max_locations = len(stations)
        config.location_ids = list(stations)
        config.sites_per_step = training.sites_per_step
    if model_type == "SA2E":
        set_spatial(config, data, stations, **(spatial or SPATIAL))
    return config


def set_spatial(config: a2e.io.ModelConfig, data, station: str, neighbours: int, locations_kernel_size: int) -> None:
    """
    Location axis of an SA2E model: the station and its `neighbours` nearest stations (StationData.nearest_stations),
    in config.location_ids, d_loc and locations_kernel_size.
    """
    if not isinstance(station, str):
        raise TypeError(f"SA2E is trained per station: pass one station ID, not {station!r}.")
    config.location_ids = [station] + data.nearest_stations(station, neighbours)
    config.d_loc = len(config.location_ids)
    config.locations_kernel_size = locations_kernel_size


def check_trained(paths, config: a2e.io.ModelConfig, name: str) -> None:
    """
    For a finished model (history JSON exists): stops if its configuration differs from `config` in a field of
    CHECKED, so that one folder holds models of one configuration only.
    """
    saved = a2e.io.ModelConfig.load_from_json(paths["config"])
    differs = [f"{k}: {getattr(saved, k)} (model) vs {getattr(config, k)} (settings)" for k in CHECKED
               if getattr(saved, k) != getattr(config, k)]
    if differs:
        raise SystemExit(f"{name}: the trained model in {paths['directory']} has another configuration "
                         f"({'; '.join(differs)}). Train the new configuration with --tag <name>.")


def compile_options(training: Training) -> dict:
    jit = {"auto": "auto", "on": True, "off": False}[training.jit_compile]
    return {"jit_compile": jit, "steps_per_execution": training.steps_per_execution}


def optimizer(training: Training):
    return tf.keras.optimizers.AdamW(learning_rate=training.learning_rate, weight_decay=training.weight_decay)


def loss():
    return a2e.loss.SCRPS()


def metrics():
    return [a2e.metrics.keras.CRPSMetric(), a2e.metrics.keras.EntropyMetric(), a2e.metrics.keras.ESSMetric()]


def callbacks(training: Training):
    start, rate = training.decay_start, training.decay_rate
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=training.patience, min_delta=training.min_delta,
                                         mode="min", restore_best_weights=True),
        tf.keras.callbacks.LearningRateScheduler(
            lambda epoch, lr: lr if epoch < start else float(lr * tf.math.exp(-rate).numpy())),
    ]


def train_kwargs(training: Training) -> dict:
    """Arguments of Api.train except data, save path and test_size."""
    return dict(epochs=training.epochs, batch_size=training.batch_size, optimizer=optimizer(training), loss=loss(),
                metrics=metrics(), callbacks=callbacks(training), compile_options=compile_options(training))


def add_training_arguments(parser: argparse.ArgumentParser, defaults: Training) -> None:
    """Command line options for every field of Training, default: `defaults`."""
    for field in fields(Training):
        option = "--" + field.name.replace("_", "-")
        if field.name == "jit_compile":
            parser.add_argument(option, choices=["auto", "on", "off"], default=None,
                                help=f"default {getattr(defaults, field.name)}")
        else:
            parser.add_argument(option, type=type(getattr(defaults, field.name)), default=None,
                                help=f"default {getattr(defaults, field.name)}")


def training_from_args(args: argparse.Namespace, defaults: Training) -> Training:
    """Training with the values given on the command line."""
    changes = {f.name: getattr(args, f.name) for f in fields(Training) if getattr(args, f.name, None) is not None}
    return replace(defaults, **changes)


def training_parser(model_type: str, description: str) -> argparse.ArgumentParser:
    """Command line of the training scripts: station IDs (default all), the fields of Training and --tag."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("stations", nargs="*", help="station IDs, default all stations of the dataset")
    parser.add_argument("--tag", default=None, help="name of a test run: Trained_Models/<model type>/<tag>/")
    add_training_arguments(parser, TRAINING[model_type])
    return parser


def parse_training_args(model_type: str, description: str):
    """
    Command line of the training scripts (training_parser).

    Returns:
        stations (list, empty for all), Training, tag (None for the default models)
    """
    args = training_parser(model_type, description).parse_args()
    return args.stations, training_from_args(args, TRAINING[model_type]), args.tag
