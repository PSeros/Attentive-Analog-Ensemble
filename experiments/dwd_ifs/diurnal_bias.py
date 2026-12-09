"""
Mean bias of all methods by hour of the day in the test period 2025 of the DWD/IFS dataset.

Bias = ensemble mean − observation (one-member forecasts: forecast − observation), read from the per-sample results of
the evaluation (evaluation.py): the common test queries of all stations, pooled over stations and days. Hour of the
target time t in UTC (CET = UTC + 1, CEST = UTC + 2).

One plot with all methods: persistence and PeEn dotted with low opacity, AnEn and AnEn_FS dashed with medium
opacity, IFS solid with reduced opacity, A2E and CA2E solid and opaque.

Run from the repository root:
    uv run -m experiments.dwd_ifs.diurnal_bias

Results in dwd_ifs/evaluation/Figures/:
    diurnal_bias.pdf, diurnal_bias.png    figure
    diurnal_bias.csv                      mean bias and number of samples per hour and method (table of the figure)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ..project_paths import PROJECT_ROOT

EVALUATION_DIR = PROJECT_ROOT / "dwd_ifs" / "evaluation"
OUTPUT_DIR = EVALUATION_DIR / "Figures"

# Method: folder of the per-sample results, label, colour, opacity, line style; drawn in this order (last on top)
METHODS = {
    "Persistence": dict(folder="Persistence", label="Persistence", color="#ee7fac", alpha=0.45, linestyle=":"),
    "PeEn": dict(folder="PeEn", label="PeEn", color="#008a17", alpha=0.45, linestyle=":"),
    "IFS": dict(folder="IFS", label="IFS", color="#666666", alpha=0.7, linestyle="-"),
    "AnEn": dict(folder="AnEn", label="AnEn", color="#f2a600", alpha=0.6, linestyle="--"),
    "AnEn_FS": dict(folder="AnEn_FS", label=r"AnEn$_\mathrm{FS}$", color="#00b894", alpha=0.6, linestyle="--"),
    "A2E": dict(folder="A2E_T6_n5_d64_k500", label="A2E", color="#f47230", alpha=1.0, linestyle="-"),
    "CA2E": dict(folder="CA2E_T6_n5_d64_k500", label="CA2E", color="#257de0", alpha=1.0, linestyle="-"),
}
LEGEND_ORDER = ["IFS", "Persistence", "PeEn", "AnEn", "AnEn_FS", "A2E", "CA2E"]


def load(method: str) -> pd.DataFrame:
    """Target time and bias of all per-sample files of a method."""
    folder = EVALUATION_DIR / METHODS[method]["folder"] / "per_sample"
    files = sorted(folder.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No per-sample results in {folder}: run the evaluation of {method} first.")
    frames = []
    for path in files:
        with np.load(path) as f:
            frames.append(pd.DataFrame({"station": path.stem.rsplit("_", 1)[-1],
                                        "time": pd.to_datetime(f["time"]), "bias": f["bias"].astype(np.float64)}))
    return pd.concat(frames, ignore_index=True)


def hourly_bias() -> pd.DataFrame:
    """Mean bias and number of samples per hour (UTC) and method."""
    rows = []
    n_stations = {}
    for method in METHODS:
        df = load(method)
        n_stations[method] = df.station.nunique()
        g = df.groupby(df.time.dt.hour).bias
        rows.append(pd.DataFrame({"hour": g.mean().index, "method": method, "bias": g.mean().values,
                                  "n": g.count().values}))
    if len(set(n_stations.values())) != 1:
        raise ValueError(f"The methods have results of different numbers of stations: {n_stations}")
    return pd.concat(rows, ignore_index=True)


def plot(table: pd.DataFrame, path_stem, methods: dict = METHODS) -> None:
    """Figure of the hourly mean bias; `methods` gives style and drawing order (default METHODS)."""
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.0, 3.0), layout="constrained")
    ax.axhline(0, color="#999999", linewidth=0.8, zorder=1)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    lines = {}
    for z, (method, spec) in enumerate(methods.items()):
        rows = table[table.method == method].sort_values("hour")
        lines[method], = ax.plot(rows.hour, rows.bias, color=spec["color"], alpha=spec["alpha"],
                                 linestyle=spec["linestyle"], linewidth=1.6, solid_joinstyle="round",
                                 solid_capstyle="round", dash_capstyle="round", label=spec["label"],
                                 zorder=2 + z)
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Hour of day (UTC)")
    ax.set_ylabel("Mean bias (m/s)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend([lines[m] for m in LEGEND_ORDER], [methods[m]["label"] for m in LEGEND_ORDER], loc="upper left",
              ncols=2, frameon=False, handlelength=2.6, columnspacing=1.2)
    for suffix in (".pdf", ".png"):
        fig.savefig(path_stem.with_suffix(suffix), dpi=300)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table = hourly_bias()
    table.to_csv(OUTPUT_DIR / "diurnal_bias.csv", index=False, float_format="%.4f")
    plot(table, OUTPUT_DIR / "diurnal_bias")
    wide = table.pivot(index="hour", columns="method", values="bias")[LEGEND_ORDER]
    print("Mean bias (m/s) by hour (UTC), test 2025:")
    print(wide.round(3).to_string())
    print("\nRange of the hourly mean bias (max − min):")
    print((wide.max() - wide.min()).round(3).to_string())
    print(f"\nWritten to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
