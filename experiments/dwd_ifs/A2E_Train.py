"""
A2E with cosine similarity on the DWD/IFS dataset, one model per station; inputs: the IFS HRES forecast variables,
no observations.

Configuration and training settings: experiments/dwd_ifs/settings.py (MODEL, TRAINING["A2E"]). Periods: archive
2017-2018, training targets up to 2022, early stopping and checkpoint on 2023 (experiments/dwd_ifs/data.py).
Api.train saves the weights of the best epoch and writes the history JSON.

Run from the repository root:
    .venv/bin/python -m experiments.dwd_ifs.A2E_Train                       # all stations of the dataset
    .venv/bin/python -m experiments.dwd_ifs.A2E_Train 00298 00342           # these stations
    .venv/bin/python -m experiments.dwd_ifs.A2E_Train 00298 --batch-size 256 --learning-rate 2e-4 --tag b256
    uv run -m experiments.dwd_ifs.A2E_Train --tag T3                        # window of AnEn (settings.MODEL_TAGS)
    .venv/bin/python -m experiments.dwd_ifs.A2E_Train --help                # all training options

Output: dwd_ifs/Trained_Models/A2E/[<tag>/]<station>/A2E_cosine_similarity_<station>.keras
        with _config.json, _history.json and the training plot.
A station is skipped if its history JSON exists (finished run); if that model has another configuration than
settings.MODEL (window, blocks, d_model, ...), the script stops: train the new configuration with a --tag. If only the
model file exists (interrupted run), Api.train asks whether to resume or to start over.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
import a2e
from .data import StationData, model_paths
from . import settings

MODEL_TYPE = "A2E"
argv_stations, training, tag = settings.parse_training_args(MODEL_TYPE, "Training of A2E, one model per station.")
tf.keras.utils.set_random_seed(settings.SEED)
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)   # GPU memory as needed (other runs on the GPU)

data = StationData()
stations = data.stations_from_argv(argv_stations)
print(f"{len(stations)} stations, variables: {', '.join(data.variables)}")
print(f"Training settings{f' ({tag})' if tag else ''}: {training}")

for n, station in enumerate(stations, 1):
    config = settings.model_config(MODEL_TYPE, data, training, tag=tag)
    model_name = f"{config.model_type}_{config.similarity_metric}_{station}"
    paths = model_paths(config.model_type, model_name, station, tag)
    if paths["history"].exists():
        settings.check_trained(paths, config, f"Station {station}")
        print(f"Station {station}: already trained, skipped ({paths['history']})")
        continue
    print(f"\n Training station {station} {data.stations.loc[station, 'name']} ({n}/{len(stations)}): {model_name}")
    paths["directory"].mkdir(parents=True, exist_ok=True)

    features, targets, validation_fraction = data.training_inputs(config, station)

    api = a2e.io.Api(config=config)
    api.train(
        forecasts=features,
        observations=targets,
        save_path=str(paths["model"]),
        test_size=validation_fraction,
        **settings.train_kwargs(training),
    )
