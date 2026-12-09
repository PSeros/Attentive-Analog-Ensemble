"""
Embeddings of all hourly windows with trained Deep Analog models, input of the evaluation
(experiments/dwd_ifs/deepanalog_metrics.py) and of the hyperparameter selection (tuning.py).

For each target time t = 2r + 2 ... T - 2 the window x_{t-2r+1} ... x_{t+1} (prepare_data.windows, radius r of the
context) is passed to the model as DeepAnalogs passes its training windows: shape [windows, variables, 1 station,
lead times], raw values, scaled inside the model with the scaler fitted in training (forward with
add_cpp_routines = True). Windows with a missing forecast get NaN embeddings. Model: the epoch with the lowest
validation loss (losses.pkl), or --epoch. Runs: the configuration selected by tuning.py (hyperparameters.json).

Output: dwd_ifs/Trained_Models/DeepAnalog/<context>/<configuration>/<station>/embeddings.npz with
    target_index   raw time index t of each window (ascending, consecutive)
    embeddings     (windows, embedding size), float32
    epoch, validation_loss

Run from the repository root in the DeepAnalogs environment:
    .venv-deepanalog/bin/python -m experiments.dwd_ifs.deepanalog.embed T3                 # all stations
    .venv-deepanalog/bin/python -m experiments.dwd_ifs.deepanalog.embed T3 00282 00298     # these stations
    .venv-deepanalog/bin/python -m experiments.dwd_ifs.deepanalog.embed T3 00282 --epoch 9
"""
import argparse
import pickle
import numpy as np
import torch
from .prepare_data import CONTEXTS, final_runs, load_dataset, relative, station_positions, windows

BATCH_SIZE = 4096


def validation_losses(run_dir) -> np.ndarray:
    """Mean validation loss per epoch (losses.pkl of DeepAnalogs); epoch i + 1 is the model file of entry i."""
    with open(run_dir / "losses.pkl", "rb") as f:
        _, validation = pickle.load(f)
    return np.asarray(validation["mean"])


def best_epoch(run_dir) -> tuple:
    """(epoch, validation loss) with the lowest mean validation loss; epochs count from 1 as the model files."""
    losses = validation_losses(run_dir)
    i = int(np.argmin(losses))
    return i + 1, float(losses[i])


def epochs_trained(run_dir) -> int:
    return len(validation_losses(run_dir))


def embed(model, data: np.ndarray) -> np.ndarray:
    scale = torch.tensor([True])
    out = []
    with torch.no_grad():
        for start in range(0, len(data), BATCH_SIZE):
            out.append(model(torch.from_numpy(data[start:start + BATCH_SIZE].copy()), scale).numpy())
    return np.concatenate(out).astype(np.float32)


def embed_run(run_dir, forecasts: np.ndarray, radius: int, epoch=None) -> dict:
    """
    Embeddings of all windows of one station with the model of a finished run (default: best epoch).

    Args:
        forecasts: hourly forecasts of the station, shape (time, variables).
    """
    if epoch is None:
        epoch, validation_loss = best_epoch(run_dir)
    else:
        validation_loss = float(validation_losses(run_dir)[epoch - 1])
    model = torch.jit.load(str(run_dir / f"embedding_epoch-{epoch:05d}.pt"), map_location="cpu")
    model.eval()
    target_index, data = windows(forecasts, radius)
    complete = np.isfinite(data).all(axis=(1, 2, 3))
    out = embed(model, data[complete])
    embeddings = np.full((len(data), out.shape[1]), np.nan, dtype=np.float32)
    embeddings[complete] = out
    return {"target_index": target_index, "embeddings": embeddings, "epoch": epoch,
            "validation_loss": validation_loss}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("context", choices=list(CONTEXTS))
    parser.add_argument("stations", nargs="*", help="station IDs, default all stations of the dataset")
    parser.add_argument("--epoch", type=int, help="model epoch (default: lowest validation loss)")
    args = parser.parse_args()
    radius = CONTEXTS[args.context]

    data = load_dataset()
    stations = args.stations or data.station_ids
    positions = station_positions(data.station_ids, stations)
    for station, position, run_dir in zip(stations, positions, final_runs(args.context, stations)):
        if not (run_dir / "complete").exists():
            print(f"{args.context} station {station}: no finished training run in {relative(run_dir)}, skipped")
            continue
        result = embed_run(run_dir, data.forecasts[:, position], radius, args.epoch)
        np.savez(run_dir / "embeddings.npz", **result)
        print(f"{args.context} station {station}: epoch {result['epoch']} (validation loss "
              f"{result['validation_loss']:.5f}), embeddings {result['embeddings'].shape} -> "
              f"{relative(run_dir / 'embeddings.npz')}")


if __name__ == "__main__":
    main()
