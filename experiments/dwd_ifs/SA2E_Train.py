"""
SA2E with cosine similarity on the DWD/IFS dataset, one model per station; inputs: the IFS HRES forecast variables at
the station and at its nearest stations of the dataset (location axis, the station first), no observations; targets:
the observations of the station.

Configuration and training settings: experiments/dwd_ifs/settings.py (MODEL and SPATIAL, TRAINING["SA2E"]). Periods as
in A2E: archive 2017-2018, training targets up to 2022, early stopping and checkpoint on 2023
(experiments/dwd_ifs/data.py). The neighbours are the `neighbours` stations with the nearest IFS grid points
(StationData.nearest_stations); their IDs are stored in config.location_ids. Api.train saves the weights of the best
epoch and writes the history JSON.

Run from the repository root:
    uv run -m experiments.dwd_ifs.SA2E_Train                                     # all stations of the dataset
    uv run -m experiments.dwd_ifs.SA2E_Train 00298 00342                         # these stations
    uv run -m experiments.dwd_ifs.SA2E_Train 00298 --neighbours 2 --tag nb2      # other number of neighbours
    uv run -m experiments.dwd_ifs.SA2E_Train --help                              # all training options

Output: dwd_ifs/Trained_Models/SA2E/[<tag>/]<station>/SA2E_cosine_similarity_<station>.keras
        with _config.json, _history.json and the training plot.
A station is skipped if its history JSON exists (finished run); if that model has another configuration than the
settings (window, blocks, d_model, neighbours, kernel, ...), the script stops: train the new configuration with a
--tag. If only the model file exists (interrupted run), Api.train asks whether to resume or to start over.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
import a2e
from .data import StationData, model_paths
from . import settings

MODEL_TYPE = "SA2E"
parser = settings.training_parser(MODEL_TYPE, "Training of SA2E, one model per station.")
parser.add_argument("--neighbours", type=int, default=None,
                    help=f"nearest stations as further locations, default {settings.SPATIAL['neighbours']}")
parser.add_argument("--locations-kernel-size", type=int, default=None,
                    help=f"kernel over the location axis, default {settings.SPATIAL['locations_kernel_size']}")
args = parser.parse_args()
training = settings.training_from_args(args, settings.TRAINING[MODEL_TYPE])
spatial = {**settings.SPATIAL, **{key: getattr(args, key) for key in settings.SPATIAL
                                  if getattr(args, key) is not None}}
tag = args.tag
tf.keras.utils.set_random_seed(settings.SEED)
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)   # GPU memory as needed (other runs on the GPU)

data = StationData()
stations = data.stations_from_argv(args.stations)
print(f"{len(stations)} stations, variables: {', '.join(data.variables)}")
print(f"Training settings{f' ({tag})' if tag else ''}: {training}, {spatial}")

for n, station in enumerate(stations, 1):
    config = settings.model_config(MODEL_TYPE, data, training, station, spatial)
    model_name = f"{config.model_type}_{config.similarity_metric}_{station}"
    paths = model_paths(config.model_type, model_name, station, tag)
    if paths["history"].exists():
        settings.check_trained(paths, config, f"Station {station}")
        print(f"Station {station}: already trained, skipped ({paths['history']})")
        continue
    distances = data.grid_distances_km(station)
    print(f"\n Training station {station} {data.stations.loc[station, 'name']} ({n}/{len(stations)}): {model_name}, "
          f"neighbours " + ", ".join(f"{s} ({distances[s]:.0f} km)" for s in config.location_ids[1:]))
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
