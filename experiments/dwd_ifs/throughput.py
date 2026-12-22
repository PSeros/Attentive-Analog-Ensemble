"""
Training throughput of A2E, CA2E or SA2E on the DWD/IFS dataset for several training settings (smoke test on the
server).

For every combination of the given settings, the model and the data pipeline are built as in the training scripts
(settings.py, StationData.training_inputs); then
- `warmup` training steps (tracing, XLA compilation) and `steps` timed training steps,
- one validation step for warmup and up to `steps` timed validation steps of full size,
- the estimated epoch time: training steps per epoch · time per training step + validation steps per epoch · time per
  validation step,
- the peak GPU memory (TensorFlow allocator) of the timed steps.
Settings that run out of memory are reported as OOM. The weights are not saved.

Run from the repository root:
    .venv/bin/python -m experiments.dwd_ifs.throughput A2E --batch-size 64 128 256 512 1024
    .venv/bin/python -m experiments.dwd_ifs.throughput A2E --jit-compile auto off --steps-per-execution 1 8
    .venv/bin/python -m experiments.dwd_ifs.throughput CA2E --batch-size 256 1024 --sites-per-step 1 4
    .venv/bin/python -m experiments.dwd_ifs.throughput CA2E --stations 00298 00342 03987 --batch-size 256
    uv run -m experiments.dwd_ifs.throughput SA2E --stations 04036 --neighbours 0 2 5 8 --batch-size 256

A2E and SA2E use the first station of --stations (default: the first station of the dataset); CA2E all stations of
--stations (default: all stations of the dataset). SA2E: --neighbours and --locations-kernel-size (default
settings.SPATIAL) are further settings of the grid.
Output: the table in the terminal and dwd_ifs/speed/throughput_<model type>.csv (rows are appended).
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import argparse
import itertools
import time
from dataclasses import replace
import pandas as pd
import tensorflow as tf
import a2e
from .data import StationData, DWD_IFS_DIR
from . import settings

SPEED_DIR = DWD_IFS_DIR / "speed"
GRID = ("batch_size", "sites_per_step", "key_stride", "jit_compile", "steps_per_execution")


def parse_args():
    parser = argparse.ArgumentParser(description="Training throughput for several training settings.")
    parser.add_argument("model_type", choices=["A2E", "CA2E", "SA2E"])
    parser.add_argument("--stations", nargs="*", default=None, help="station IDs (A2E, SA2E: the first one)")
    parser.add_argument("--steps", type=int, default=30, help="timed training and validation steps")
    parser.add_argument("--warmup", type=int, default=3, help="training steps before the timing")
    parser.add_argument("--batch-size", type=int, nargs="+", default=None)
    parser.add_argument("--sites-per-step", type=int, nargs="+", default=None)
    parser.add_argument("--key-stride", type=int, nargs="+", default=None)
    parser.add_argument("--jit-compile", choices=["auto", "on", "off"], nargs="+", default=None)
    parser.add_argument("--steps-per-execution", type=int, nargs="+", default=None)
    parser.add_argument("--neighbours", type=int, nargs="+", default=None, help="SA2E")
    parser.add_argument("--locations-kernel-size", type=int, nargs="+", default=None, help="SA2E")
    return parser.parse_args()


def gpu_memory_reset():
    if tf.config.list_physical_devices("GPU"):
        tf.config.experimental.reset_memory_stats("GPU:0")


def gpu_memory_peak_gb():
    if not tf.config.list_physical_devices("GPU"):
        return float("nan")
    return tf.config.experimental.get_memory_info("GPU:0")["peak"] / 1e9


def measure(model_type, data, stations, training, steps, warmup, spatial=None):
    tf.keras.utils.set_random_seed(settings.SEED)
    station = stations if model_type == "CA2E" else stations[0]
    config = settings.model_config(model_type, data, training, station, spatial)
    features, targets, validation_fraction = data.training_inputs(config, station)
    factory = a2e.factory.factory.Factory(config)
    pipeline = factory.build_pipeline(features, targets, validation_fraction, training.batch_size)
    model = factory.build_model(settings.optimizer(training), settings.loss(), settings.metrics(),
                                compile_options=settings.compile_options(training))
    spe = training.steps_per_execution
    warmup, steps = max(warmup, 1) * spe, max(steps // spe, 1) * spe  # whole executions

    train = pipeline.get_train_data()
    model.fit(train, steps_per_epoch=warmup, epochs=1, verbose=0)
    gpu_memory_reset()
    start = time.perf_counter()
    model.fit(train, steps_per_epoch=steps, epochs=1, verbose=0)
    train_step = (time.perf_counter() - start) / steps

    # Validation steps of full size (the last step of each series is smaller)
    validation_steps = min(steps, max(pipeline.get_test_steps() - 1, 1))
    test = pipeline.get_test_data()
    model.evaluate(test, steps=1, verbose=0)
    start = time.perf_counter()
    model.evaluate(test, steps=validation_steps, verbose=0)
    validation_step = (time.perf_counter() - start) / validation_steps

    epoch = pipeline.get_train_steps() * train_step + pipeline.get_test_steps() * validation_step
    return {
        "train_s_per_step": train_step,
        "train_queries_per_s": pipeline.sites_per_step * pipeline.queries_per_site / train_step,
        "validation_s_per_step": validation_step,
        "train_steps_per_epoch": pipeline.get_train_steps(),
        "validation_steps_per_epoch": pipeline.get_test_steps(),
        "epoch_s_estimated": epoch,
        "peak_gpu_memory_gb": gpu_memory_peak_gb(),
    }


def main():
    args = parse_args()
    data = StationData()
    stations = data.stations_from_argv(args.stations or [])
    defaults = settings.TRAINING[args.model_type]
    grid = GRID + (tuple(settings.SPATIAL) if args.model_type == "SA2E" else ())
    values = {name: getattr(args, name) or [getattr(defaults, name) if name in GRID else settings.SPATIAL[name]]
              for name in grid}
    device = a2e.io.Api._device_name()
    single = args.model_type != "CA2E"
    print(f"{args.model_type} on {device}, stations: {stations[0] if single else len(stations)}")

    rows = []
    for combination in itertools.product(*(values[name] for name in grid)):
        chosen = dict(zip(grid, combination))
        training = replace(defaults, **{name: chosen[name] for name in GRID})
        spatial = {name: chosen[name] for name in settings.SPATIAL if name in chosen} or None
        row = {"model_type": args.model_type, "device": device,
               "stations": stations[0] if single else len(stations), **chosen}
        if args.model_type == "CA2E" and training.batch_size % training.sites_per_step:
            continue
        try:
            row.update(measure(args.model_type, data, stations, training, args.steps, args.warmup, spatial))
            row["status"] = "ok"
        except tf.errors.ResourceExhaustedError:
            row["status"] = "OOM"
        rows.append(row)
        tf.keras.backend.clear_session()
        shown = {k: row.get(k) for k in grid + ("train_s_per_step", "epoch_s_estimated", "peak_gpu_memory_gb",
                                                "status")}
        print(", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in shown.items()))

    table = pd.DataFrame(rows)
    SPEED_DIR.mkdir(parents=True, exist_ok=True)
    path = SPEED_DIR / f"throughput_{args.model_type}.csv"
    table.to_csv(path, mode="a", header=not path.exists(), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.drop(columns=["model_type", "device"]).to_string(index=False, float_format="%.4g"))
    print(f"Appended to {path}")


if __name__ == "__main__":
    main()
