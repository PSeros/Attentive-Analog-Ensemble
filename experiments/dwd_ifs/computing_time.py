"""
Computing time of all methods on the server: short measurements, extrapolated to the 69 stations.

The methods run one after the other, each in its own process. Measured with the functions of the training scripts:
    A2E, A2E_T3, CA2E   training with Api.train for a few epochs (A2E: A2E_STATIONS stations in one process, as
                        A2E_Train). The first epoch contains the compilation of the model and takes several times as
                        long as the others, so it is measured separately:
                        time = setup + first epoch + (epochs - 1) x normal epoch + epochs x callbacks,
                        normal epoch = median of the epochs from the second on, epochs = those of the finished training
                        (history JSON) of the same station. The first station of a process is kept separate as well.
    AnEn                selection of one k for all stations (anen_metrics --select-k): validation CRPS of a station
    AnEn_FS             complete forward selection of one station; other stations in proportion to the number of their
                        weight combinations (AnEn_FS_<station>_candidates.csv)
    brute_force         AnEn with all predictor weights on a grid with steps of 0.1 and of 0.2: time of a few random
                        weight combinations x number of combinations; the distances per predictor are computed once
    DeepAnalog          training of one station with the selected configuration for DEEPANALOG_EPOCHS epochs, alone on
                        the GPU (Deep Analog environment); epochs = those of the finished training of each station.
                        Setup (sorting of the reverse analogs) and first epoch are measured together.
Not included: the hyperparameter searches of A2E and Deep Analog and the evaluation of the test period.

Run from the repository root, with no other program on the GPU (about 40 min, half of it for CA2E):
    uv run -m experiments.dwd_ifs.computing_time                       # all methods
    uv run -m experiments.dwd_ifs.computing_time A2E AnEn_FS           # these methods
    uv run -m experiments.dwd_ifs.computing_time --force               # also with other programs on the GPU

Output: table in the terminal and dwd_ifs/speed/computing_time.csv (rows of the measured methods are replaced). The
column hours_recorded holds the sum of the recorded times of the finished runs, as a check of the extrapolation (not
for Deep Analog, whose runs shared the GPU).
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import argparse
import glob
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROJECT_ROOT

REPO_ROOT = PROJECT_ROOT.parent
MODELS_DIR = PROJECT_ROOT / "dwd_ifs" / "Trained_Models"
OUTPUT = PROJECT_ROOT / "dwd_ifs" / "speed" / "computing_time.csv"
METHODS = ["A2E", "A2E_T3", "AnEn", "AnEn_FS", "brute_force", "DeepAnalog", "CA2E"]
A2E_STATIONS, A2E_EPOCHS = 4, 6
CA2E_EPOCHS = 2
ANEN_STATIONS = 3
BRUTE_FORCE_WEIGHTS = 40                 # random weight combinations
BRUTE_FORCE_STEPS = [10, 5]              # grid steps 1/10 and 1/5
DEEPANALOG_EPOCHS = 4
DEEPANALOG_PYTHON = REPO_ROOT / ".venv-deepanalog" / "bin" / "python"


def histories(pattern: str) -> list[dict]:
    files = sorted(glob.glob(str(MODELS_DIR / pattern)))
    if not files:
        raise SystemExit(f"No finished trainings {MODELS_DIR / pattern}")
    return [json.loads(Path(f).read_text()) for f in files]


def row(method, seconds, recorded=None, **columns) -> dict:
    """seconds: estimate for every station (or the one model of CA2E)."""
    return {"method": method, **columns, "runs": len(seconds), "min_per_run": float(np.median(seconds)) / 60,
            "hours_total": float(np.sum(seconds)) / 3600,
            "hours_recorded": None if recorded is None else float(np.sum(recorded)) / 3600}


# --------------------------------------------------------------------------------------------------------------------
# Measurements, each in its own process
# --------------------------------------------------------------------------------------------------------------------
def train(model_type: str, data, stations, tag, epochs: int) -> dict:
    """Times of a training with `epochs` epochs in a temporary folder."""
    import a2e
    from . import settings
    start = time.perf_counter()
    training = replace(settings.TRAINING[model_type], epochs=epochs)
    config = settings.model_config(model_type, data, training, stations if model_type == "CA2E" else None, tag=tag)
    features, targets, validation_fraction = data.training_inputs(config, stations)
    api = a2e.io.Api(config=config)
    with tempfile.TemporaryDirectory() as folder:
        api.train(forecasts=features, observations=targets, save_path=str(Path(folder) / "model.keras"),
                  test_size=validation_fraction, **settings.train_kwargs(training))
    wall = time.perf_counter() - start
    epoch = api.training_history.history["epoch_time"]
    return {"setup": wall - api.timer.total, "first": epoch[0], "normal": float(np.median(epoch[1:])),
            "callbacks": (api.timer.total - sum(epoch)) / len(epoch)}


def training_seconds(t: dict, epochs: int) -> float:
    return t["setup"] + t["first"] + (epochs - 1) * t["normal"] + epochs * t["callbacks"]


def measure_a2e(data, method: str) -> list[dict]:
    tag = "T3" if method == "A2E_T3" else None
    finished = histories("A2E/T3/*/A2E_*_history.json" if tag else "A2E/[0-9]*/A2E_*_history.json")
    times = [train("A2E", data, station, tag, A2E_EPOCHS) for station in data.station_ids[:A2E_STATIONS]]
    later = {key: float(np.median([t[key] for t in times[1:]])) for key in times[0]}
    epochs = [h["epochs_trained"] for h in finished]
    seconds = [training_seconds(times[0] if i == 0 else later, e) for i, e in enumerate(epochs)]
    return [row(method, seconds, [h["training_time_s"] for h in finished], setup_s=later["setup"],
                first_epoch_s=later["first"], normal_epoch_s=later["normal"], epochs=float(np.median(epochs)))]


def measure_ca2e(data) -> list[dict]:
    finished = histories("CA2E/CA2E_*_history.json")
    t = train("CA2E", data, list(data.station_ids), None, CA2E_EPOCHS)
    epochs = finished[0]["epochs_trained"]
    return [row("CA2E", [training_seconds(t, epochs)], [finished[0]["training_time_s"]], setup_s=t["setup"],
                first_epoch_s=t["first"], normal_epoch_s=t["normal"], epochs=epochs)]


def measure_anen(data) -> list[dict]:
    from .anen_metrics import validation_crps
    times = []
    for station in data.station_ids[:ANEN_STATIONS]:
        start = time.perf_counter()
        validation_crps(data, station)
        times.append(time.perf_counter() - start)
    n = len(data.station_ids)
    return [row("AnEn (selection of k)", [times[0]] + [float(np.median(times[1:]))] * (n - 1))]


def combinations_of_finished_selections(n_k: int) -> tuple[list, list]:
    """Number of weight combinations and recorded seconds of every finished forward selection."""
    combinations, seconds = [], []
    for f in sorted(glob.glob(str(MODELS_DIR / "AnEn" / "*" / "AnEn_FS_*.json"))):
        combinations.append(len(pd.read_csv(f.replace(".json", "_candidates.csv"))) // n_k)   # one row per k
        seconds.append(json.loads(Path(f).read_text())["seconds"])
    if not combinations:
        raise SystemExit("No finished forward selections in Trained_Models/AnEn")
    return combinations, seconds


def measure_anen_fs(data) -> list[dict]:
    from . import AnEn_Train as fs
    start = time.perf_counter()
    inputs, split = fs.validation_split(data, data.station_ids[0])
    windows = fs.selection_inputs(inputs, split)
    setup = time.perf_counter() - start
    result = fs.forward_selection(windows, data.variables)
    selection = time.perf_counter() - start - setup
    per_combination = selection / (len(result["candidates"]) // len(fs.KS))
    combinations, recorded = combinations_of_finished_selections(len(fs.KS))
    return [row("AnEn_FS (forward selection)", [setup + n * per_combination for n in combinations], recorded,
                setup_s=setup, combinations=float(np.median(combinations)), ms_per_combination=1000 * per_combination)]


def weights_seconds(windows: dict, weights: np.ndarray, chunk_size: int) -> float:
    """Time for the validation CRPS of AnEn for every row of `weights` and each k, all queries of a station."""
    import tensorflow as tf
    from . import AnEn_Train as fs
    query, archive, values = (tf.constant(windows[key]) for key in ("query", "archive", "values"))
    targets = windows["targets"]
    rows = [tf.constant(w, tf.float32) for w in weights]
    start = time.perf_counter()
    for i in range(0, len(targets), chunk_size):
        d = fs.distances(query[i:i + chunk_size], archive)
        y = tf.constant(targets[i:i + chunk_size])
        sums = []
        for w in rows:
            dissimilarity = tf.tensordot(d, w, axes=1)
            sums.append(fs.candidate_crps(dissimilarity, dissimilarity, tf.constant(0.0), values, y))
        tf.stack(sums).numpy()
    return time.perf_counter() - start


def measure_brute_force(data) -> list[dict]:
    from . import AnEn_Train as fs
    start = time.perf_counter()
    inputs, split = fs.validation_split(data, data.station_ids[0])
    windows = fs.selection_inputs(inputs, split)
    setup = time.perf_counter() - start
    n_variables = data.n_variables
    weights = np.random.default_rng(0).multinomial(10, np.full(n_variables, 1 / n_variables),
                                                   size=BRUTE_FORCE_WEIGHTS + 1) / 10
    weights_seconds(windows, weights[:1], fs.CHUNK_SIZE)                       # compilation
    one = weights_seconds(windows, weights[:1], fs.CHUNK_SIZE)
    many = weights_seconds(windows, weights, fs.CHUNK_SIZE)
    per_combination = (many - one) / BRUTE_FORCE_WEIGHTS
    rows = []
    for steps in BRUTE_FORCE_STEPS:
        n = math.comb(steps + n_variables - 1, n_variables - 1)                # weights i / steps with sum 1
        seconds = setup + (one - per_combination) + n * per_combination
        rows.append(row(f"AnEn (brute force, steps of {1 / steps:g})", [seconds] * len(data.station_ids),
                        setup_s=setup, combinations=n, ms_per_combination=1000 * per_combination))
    return rows


def measure_deepanalog(data) -> list[dict]:
    from .deepanalog.prepare_data import final_runs
    runs = final_runs(data.station_ids)
    epochs = [len(list(run.glob("embedding_epoch-*.pt"))) for run in runs]
    if not DEEPANALOG_PYTHON.exists() or not min(epochs):
        raise SystemExit(f"Deep Analog: needs {DEEPANALOG_PYTHON} and the finished runs of all stations")
    with tempfile.TemporaryDirectory() as folder:
        config = (runs[0] / "config.yaml").read_text()
        for key, value in (("out", f"'{folder}'"), ("epochs", str(DEEPANALOG_EPOCHS))):
            config, n = re.subn(rf"(?m)^(    {key}: ).*$", lambda m: m.group(1) + value, config)
            if n != 1:
                raise SystemExit(f"Deep Analog: {n} entries '{key}' in {runs[0] / 'config.yaml'}")
        path = Path(folder) / "config.yaml"
        path.write_text(config)
        start = time.time()
        subprocess.run([str(DEEPANALOG_PYTHON), "-m", "experiments.dwd_ifs.deepanalog.train", str(path)], check=True,
                       cwd=REPO_ROOT)
        end = time.time()
        saved = [f.stat().st_mtime for f in sorted(Path(folder).glob("embedding_epoch-*.pt"))]
    if len(saved) != DEEPANALOG_EPOCHS:
        raise SystemExit(f"Deep Analog: {len(saved)} epochs instead of {DEEPANALOG_EPOCHS}")
    first, normal, finish = saved[0] - start, float(np.median(np.diff(saved))), end - saved[-1]
    return [row("DeepAnalog", [first + (e - 1) * normal + finish for e in epochs], first_epoch_s=first,
                normal_epoch_s=normal, epochs=float(np.median(epochs)))]


def worker(method: str) -> list[dict]:
    import tensorflow as tf
    from .data import StationData
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise SystemExit("TensorFlow finds no GPU.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    data = StationData()
    measure = {"CA2E": measure_ca2e, "AnEn": measure_anen, "AnEn_FS": measure_anen_fs,
               "brute_force": measure_brute_force, "DeepAnalog": measure_deepanalog}
    return measure[method](data) if method in measure else measure_a2e(data, method)


# --------------------------------------------------------------------------------------------------------------------
def gpu_programs() -> list[str]:
    try:
        return [line for line in subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True,
            text=True, check=True).stdout.splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        return []


def save(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    if OUTPUT.exists():
        old = pd.read_csv(OUTPUT)
        table = pd.concat([old[~old["method"].isin(table["method"])], table], ignore_index=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT, index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description="Computing time of all methods, extrapolated to all stations.")
    parser.add_argument("methods", nargs="*", help=f"default: {' '.join(METHODS)}")
    parser.add_argument("--force", action="store_true", help="also with other programs on the GPU")
    parser.add_argument("--worker", help=argparse.SUPPRESS)          # result file of a measurement process
    args = parser.parse_args()
    methods = args.methods or METHODS
    if set(methods) - set(METHODS):
        parser.error(f"unknown methods {sorted(set(methods) - set(METHODS))}, choose from {METHODS}")
    if args.worker:
        Path(args.worker).write_text(json.dumps(worker(methods[0])))
        return
    programs = gpu_programs()
    if programs and not args.force:
        raise SystemExit("Other programs use the GPU, the times would be wrong:\n  " + "\n  ".join(programs)
                         + "\nStop them or use --force.")
    failed, table = [], None
    for method in methods:
        print(f"\n===== {method}", flush=True)
        start = time.perf_counter()
        with tempfile.TemporaryDirectory() as folder:
            result = Path(folder) / "result.json"
            code = subprocess.run([sys.executable, "-m", "experiments.dwd_ifs.computing_time", method, "--worker",
                                   str(result)], cwd=REPO_ROOT).returncode
            if code or not result.exists():
                failed.append(method)
                continue
            table = save(json.loads(result.read_text()))
        print(f"===== {method} measured in {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    if table is not None:
        print("\n" + table.to_string(index=False, float_format="%.4g", na_rep="-"))
        print(f"\nWritten to {OUTPUT}")
    if failed:
        raise SystemExit(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
