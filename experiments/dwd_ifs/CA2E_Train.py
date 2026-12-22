"""
CA2E with cosine similarity on the DWD/IFS dataset: one model for all stations, conditioned on a location embedding
per station; inputs: the IFS HRES forecast variables, no observations.

Configuration and training settings: experiments/dwd_ifs/settings.py (MODEL, TRAINING["CA2E"]). Periods as in A2E
(experiments/dwd_ifs/data.py), per station. The location index of a station is its position in
config.location_ids (the stations of the training run), so the model stays valid when the dataset file changes.

Run from the repository root:
    uv run -m experiments.dwd_ifs.CA2E_Train                       # all stations of the dataset
    uv run -m experiments.dwd_ifs.CA2E_Train --tag test            # into Trained_Models/CA2E/test/
    uv run -m experiments.dwd_ifs.CA2E_Train 00298 00342 03987 --tag smoke --epochs 2
    uv run -m experiments.dwd_ifs.CA2E_Train --help                # all training options

Output: dwd_ifs/Trained_Models/CA2E/[<tag>/]CA2E_cosine_similarity.keras with _config.json, _history.json and the
training plot. Skipped if the history JSON exists (finished run); if that model has another configuration than
settings.MODEL or other stations, the script stops: train the new configuration with a --tag. If only the model file
exists (interrupted run), Api.train asks whether to resume or to start over.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
import a2e
from .data import StationData, model_paths
from . import settings

MODEL_TYPE = "CA2E"
argv_stations, training, tag = settings.parse_training_args(MODEL_TYPE, "Training of CA2E, one model for all stations.")
tf.keras.utils.set_random_seed(settings.SEED)
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)   # GPU memory as needed (other runs on the GPU)

data = StationData()
stations = data.stations_from_argv(argv_stations)
config = settings.model_config(MODEL_TYPE, data, training, stations, tag=tag)
model_name = f"{config.model_type}_{config.similarity_metric}"
paths = model_paths(config.model_type, model_name, tag=tag)
if paths["history"].exists():
    settings.check_trained(paths, config, model_name)
    print(f"{model_name}: already trained, skipped ({paths['history']})")
    raise SystemExit(0)

print(f"\n Training {model_name}: {len(stations)} stations, variables: {', '.join(data.variables)}")
print(f"Training settings{f' ({tag})' if tag else ''}: {training}")
paths["directory"].mkdir(parents=True, exist_ok=True)

features, targets, validation_fraction = data.training_inputs(config, stations)

api = a2e.io.Api(config=config)
api.train(
    forecasts=features,
    observations=targets,
    save_path=str(paths["model"]),
    test_size=validation_fraction,
    **settings.train_kwargs(training),
)
