"""
Summary of the training runs of a model type on the DWD/IFS dataset from their history JSONs, to compare training
settings (e.g. test runs with --tag) by validation loss and training time.

Per run: tag, station, batch size, sites per step, initial learning rate, epochs trained, best epoch, best val_loss,
mean seconds per epoch, minutes until the best epoch and in total (TrainingTimer, wall clock).

Run from the repository root:
    .venv/bin/python -m experiments.dwd_ifs.training_report A2E
    .venv/bin/python -m experiments.dwd_ifs.training_report CA2E
    uv run -m experiments.dwd_ifs.training_report SA2E

Output: the table in the terminal and dwd_ifs/speed/training_report_<model type>.csv.
"""
import argparse
import json
import numpy as np
import pandas as pd
from .data import TRAINED_MODELS_DIR, DWD_IFS_DIR

SPEED_DIR = DWD_IFS_DIR / "speed"


def run_row(path, model_dir):
    record = json.loads(path.read_text())
    config, training, history = record["config"], record.get("training", {}), record["history"]
    parts = path.parent.relative_to(model_dir).parts
    station = parts[-1] if config["model_type"] in ("A2E", "SA2E") and parts else None
    tag = parts[0] if len(parts) > (1 if station else 0) else None
    epoch_time = np.array([t for t in history.get("epoch_time", []) if t is not None], dtype=float)
    best = record.get("best_epoch")
    first = record.get("initial_epoch", 0)
    until_best = epoch_time[:best - first].sum() if best and len(epoch_time) else np.nan
    return {
        "tag": tag or "",
        "station": station or "",
        "batch_size": training.get("batch_size"),
        "sites_per_step": config.get("sites_per_step"),
        "learning_rate": training.get("initial_learning_rate"),
        "epochs": record.get("epochs_trained"),
        "best_epoch": best,
        "best_val_loss": record.get("best_val_loss"),
        "s_per_epoch": epoch_time.mean() if len(epoch_time) else np.nan,
        "min_to_best": until_best / 60,
        "min_total": (record.get("training_time_s") or np.nan) / 60,
        "device": record.get("device"),
    }


def main():
    parser = argparse.ArgumentParser(description="Summary of the training runs from their history JSONs.")
    parser.add_argument("model_type", choices=["A2E", "CA2E", "SA2E"])
    args = parser.parse_args()
    model_dir = TRAINED_MODELS_DIR / args.model_type
    rows = [run_row(path, model_dir) for path in sorted(model_dir.rglob("*_history.json"))]
    if not rows:
        raise SystemExit(f"No history JSON below {model_dir}")
    table = pd.DataFrame(rows)
    SPEED_DIR.mkdir(parents=True, exist_ok=True)
    path = SPEED_DIR / f"training_report_{args.model_type}.csv"
    table.to_csv(path, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.max_rows", None):
        print(table.drop(columns=["device"]).to_string(index=False, float_format="%.4g"))
        if args.model_type in ("A2E", "SA2E"):
            summary = table.groupby("tag").agg(stations=("station", "count"), best_val_loss=("best_val_loss", "mean"),
                                               s_per_epoch=("s_per_epoch", "mean"), min_total=("min_total", "sum"))
            print("\nPer tag (mean val_loss and s/epoch, summed minutes):")
            print(summary.to_string(float_format="%.4g"))
    print(f"Written to {path}")


if __name__ == "__main__":
    main()
