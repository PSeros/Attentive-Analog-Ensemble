"""
Material of the appendix on the reference methods and the computing time, DWD/IFS dataset.

Figure forward_selection.pdf: forward selection of AnEn-FS on the validation period 2023 (AnEn_FS_<station>.json):
    (a) number of stations at which a predictor gets a weight > 0, (b) number of stations per selected k.
Table deepanalog_tuning.tex: mean validation scores of the Deep Analog configurations on the tuning stations
    (Trained_Models/DeepAnalog/hyperparameters.json, k per station from the k grid of the tuning).
Table runtimes.tex: training or selection time per station (median) and in total:
    A2E, A2E (T = 3)   training_time_s of the history JSONs, one run at a time
    CA2E               training_time_s, one model for all stations
    AnEn-FS            seconds of AnEn_FS_<station>.json (forward selection of weights and k)
    Deep Analog        "Model training complete in" of logs/dwd_ifs_deepanalog/<configuration>_<station>.log of the
                       selected configuration (8 runs in parallel on the GPU, run_deepanalog.sh)
Figure similarity_comparison_boxplot.png: Bias, RMSE, CRPS and SCRPS per station in the test period of A2E and CA2E
    with the cosine similarity (A2E_kall, CA2E_kall) and the Euclidean distance (tag euclidean: A2E_euclidean_kall,
    CA2E_euclidean_kall), metrics_evaluation.csv. Same layout as the figure of the submitted manuscript.
Figure best_model_per_location.png: map of the stations, coloured by the analog method or A2E variant with the lowest
    CRPS in the test period (metrics_evaluation.csv), station coordinates from the dataset file, state boundaries
    from data/germany.geojson (simplemaps.com). Same layout as the figure of the submitted manuscript.
Printed: validation CRPS of PeEn per k (peen_k_selection.csv).

Run from the repository root:
    uv run -m experiments.dwd_ifs.appendix_report

Results in dwd_ifs/evaluation/: Figures/forward_selection.pdf, Figures/similarity_comparison_boxplot.png,
Figures/best_model_per_location.png,
tables/deepanalog_tuning.tex,
tables/runtimes.tex
"""
import collections
import glob
import json
import re

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.patches
import matplotlib.transforms
import matplotlib.pyplot as plt

from .paths import DATA_DIR, PROJECT_ROOT
from .results_report import GROUPS, TEXT_WIDTH_IN, metrics

EVALUATION_DIR = PROJECT_ROOT / "dwd_ifs" / "evaluation"
TRAINED_MODELS_DIR = PROJECT_ROOT / "dwd_ifs" / "Trained_Models"
LOG_DIR = PROJECT_ROOT.parent / "logs" / "dwd_ifs_deepanalog"
FIGURES_DIR = EVALUATION_DIR / "Figures"
TABLES_DIR = EVALUATION_DIR / "tables"

PREDICTORS = {
    "wind_speed_10m": "Wind speed 10 m", "u_10m": "$u$ 10 m", "v_10m": "$v$ 10 m",
    "wind_speed_100m": "Wind speed 100 m", "u_100m": "$u$ 100 m", "v_100m": "$v$ 100 m",
    "wind_gusts_10m": "Wind gusts 10 m", "temperature_2m": "Temperature 2 m", "dew_point_2m": "Dew point 2 m",
    "pressure_msl": "Mean sea level pressure", "cloud_cover": "Cloud cover", "cloud_cover_low": "Low cloud cover",
    "cloud_cover_mid": "Mid cloud cover", "cloud_cover_high": "High cloud cover", "precipitation": "Precipitation",
    "shortwave_radiation": "Shortwave radiation",
}


def forward_selections() -> list[dict]:
    files = sorted(glob.glob(str(TRAINED_MODELS_DIR / "AnEn" / "*" / "AnEn_FS_*.json")))
    if not files:
        raise SystemExit("No AnEn_FS_<station>.json in Trained_Models/AnEn")
    return [json.load(open(f)) for f in files]


def forward_selection_figure(selections: list[dict]):
    counts = collections.Counter({name: 0 for name in PREDICTORS})
    counts.update(v for s in selections for v, w in s["weights"].items() if w > 0)
    order = sorted(PREDICTORS, key=lambda v: counts[v])
    ks = collections.Counter(int(s["k"]) for s in selections)
    color = GROUPS["analog"][1]

    matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                                "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8,
                                "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.8), gridspec_kw={"width_ratios": [2.2, 1]})
    ax_a.barh(range(len(order)), [counts[v] for v in order], color=color, height=0.7)
    ax_a.set_yticks(range(len(order)), [PREDICTORS[v] for v in order])
    ax_a.set_xlim(0, len(selections))
    ax_a.set_xlabel("Stations with weight $> 0$")
    ax_a.set_title(r"$\mathbf{(a)}$ Selected predictors", loc="left", fontsize=8)
    values = sorted(ks)
    ax_b.bar(range(len(values)), [ks[k] for k in values], color=color, width=0.7)
    ax_b.set_xticks(range(len(values)), [str(k) for k in values])
    ax_b.set_xlabel("$k$")
    ax_b.set_ylabel("Stations")
    ax_b.set_title(r"$\mathbf{(b)}$ Selected $k$", loc="left", fontsize=8)
    for ax, axis in ((ax_a, "x"), (ax_b, "y")):
        ax.grid(axis=axis, color="#E0E0E0", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax_a.tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=1.5)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"forward_selection.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    n_selected = [sum(w > 0 for w in s["weights"].values()) for s in selections]
    print(f"Forward selection ({len(selections)} stations): predictors per station {min(n_selected)}-"
          f"{max(n_selected)} (median {np.median(n_selected):.0f}), k {dict(sorted(ks.items()))}")
    print("  stations with weight > 0: " + ", ".join(f"{v} {counts[v]}" for v in reversed(order)))
    print(f"Written: {FIGURES_DIR / 'forward_selection.pdf'}")


def deepanalog_tuning_table() -> str:
    tuning = json.load(open(TRAINED_MODELS_DIR / "DeepAnalog" / "hyperparameters.json"))
    scores = tuning["mean_tuning_scores"]
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Window & Hidden units & CRPS & SCRPS & Bias & RMSE \\", r"\midrule"]
    for name in sorted(scores, key=lambda c: (int(c.split("_")[0][1:]), int(c.split("hidden")[1]))):
        window, hidden = name.split("_hidden")
        cells = [f"{scores[name][m]:.4f}".replace("-", "$-$") for m in ("CRPS", "SCRPS", "Bias", "RMSE")]
        if name == tuning["configuration"]:
            cells[0] = rf"\textbf{{{cells[0]}}}"
        lines.append(f"${window[0]} = {window[1:]}$ & {hidden} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    print(f"Deep Analog: selected {tuning['configuration']} on {len(tuning['tuning_stations'])} stations, "
          f"k grid {tuning['k_grid'][0]}-{tuning['k_grid'][-1]}")
    return "\n".join(lines) + "\n"


def deepanalog_times(configuration: str) -> list[float]:
    seconds = []
    for f in sorted(LOG_DIR.glob(f"{configuration}_*.log")):
        match = re.search(r"Model training complete in (\d+):(\d+):([\d.]+)", f.read_text(errors="ignore"))
        if match:
            h, m, s = match.groups()
            seconds.append(3600 * int(h) + 60 * int(m) + float(s))
    return seconds


def runtime_table(selections: list[dict]) -> str:
    def history_times(pattern):
        return [json.load(open(f))["training_time_s"] for f in sorted(glob.glob(str(TRAINED_MODELS_DIR / pattern)))]

    configuration = json.load(open(TRAINED_MODELS_DIR / "DeepAnalog" / "hyperparameters.json"))["configuration"]
    rows = [
        ("A2E", "training, one model per station", history_times("A2E/[0-9]*/A2E_*_history.json")),
        ("A2E ($T = 3$)", "training, one model per station", history_times("A2E/T3/*/A2E_*_history.json")),
        ("CA2E", "training, one model for all stations", history_times("CA2E/CA2E_*_history.json")),
        ("AnEn-FS", "forward selection per station", [s["seconds"] for s in selections]),
        ("Deep Analog", "training, one model per station", deepanalog_times(configuration)),
    ]
    lines = [r"\begin{tabular}{llrr}", r"\toprule",
             r"Method & Step & Per station (min) & Total (h) \\", r"\midrule"]
    for name, step, seconds in rows:
        if not seconds:
            lines.append(f"{name} & {step} & -- & -- \\\\")
            continue
        per_station = "--" if len(seconds) == 1 else f"{np.median(seconds) / 60:.1f}"
        lines.append(f"{name} & {step} & {per_station} & {sum(seconds) / 3600:.1f} \\\\")
        print(f"{name}: {len(seconds)} runs, median {np.median(seconds) / 60:.1f} min, "
              f"total {sum(seconds) / 3600:.1f} h")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def peen_summary():
    peen = pd.read_csv(EVALUATION_DIR / "peen_k_selection.csv")
    best = peen.loc[peen["CRPS_validation"].idxmin()]
    print(f"PeEn: k = {int(best['k'])} (validation CRPS {best['CRPS_validation']:.4f}); "
          + ", ".join(f"k {int(r.k)}: {r.CRPS_validation:.4f}" for r in peen.itertuples()))


SIMILARITY_MODELS = [("A2E", "A2E_kall", "A2E_euclidean_kall"), ("CA2E", "CA2E_kall", "CA2E_euclidean_kall")]
SIMILARITY_TYPES = [("cosine_similarity", "#3274A1"), ("euclidean_distance", "#E1812C")]   # seaborn tab10, saturation 0.75
LINE_COLOR = "#3F3F3F"
WHITEGRID = {"axes.facecolor": "white", "axes.edgecolor": ".8", "axes.grid": True, "axes.axisbelow": True,
             "axes.labelcolor": ".15", "grid.color": ".8", "grid.linestyle": "-", "text.color": ".15",
             "xtick.color": ".15", "ytick.color": ".15", "xtick.bottom": False, "ytick.left": False,
             "legend.edgecolor": ".8", "font.family": "sans-serif"}                     # seaborn style "whitegrid"


def similarity_figure():
    """Boxplots of the scores per station of A2E and CA2E with the cosine similarity and the Euclidean distance."""
    table = metrics()
    with plt.style.context("default"), matplotlib.rc_context(WHITEGRID):
        fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(10, 6))
        for ax, metric in zip(axes.flatten(), ["Bias", "RMSE", "CRPS", "SCRPS"]):
            for i, (name, *labels) in enumerate(SIMILARITY_MODELS):
                for j, (label, (_, color)) in enumerate(zip(labels, SIMILARITY_TYPES)):
                    line = dict(color=LINE_COLOR, linewidth=1.25)
                    ax.boxplot(table[(metric, label)].dropna(), positions=[i + (j - 0.5) * 0.4], widths=0.4,
                               patch_artist=True, boxprops=dict(facecolor=color, edgecolor=LINE_COLOR, linewidth=1.25),
                               medianprops=line, whiskerprops=line, capprops=line,
                               flierprops=dict(marker="o", markersize=6, markerfacecolor="none",
                                               markeredgecolor=LINE_COLOR, markeredgewidth=1.0))
            ax.set_xticks(range(len(SIMILARITY_MODELS)), [name for name, *_ in SIMILARITY_MODELS])
            ax.set_xlim(-0.5, len(SIMILARITY_MODELS) - 0.5)
            ax.xaxis.grid(False)
            ax.set_title(metric)
            ax.set_xlabel("Model")
            ax.set_ylabel("")
        axes[0, 1].legend(handles=[matplotlib.patches.Patch(facecolor=c, edgecolor=LINE_COLOR, label=l)
                                   for l, c in SIMILARITY_TYPES],
                          title="Similarity Type", bbox_to_anchor=(1.05, 1), loc="upper left")
        fig.tight_layout()
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES_DIR / "similarity_comparison_boxplot.png", dpi=300)
        plt.close(fig)
    print(f"Written: {FIGURES_DIR / 'similarity_comparison_boxplot.png'}")


# (label in metrics_evaluation.csv, name in the paper, colour), analog methods and A2E variants of Table 2
BEST_MODELS = [("AnEn", "AnEn", "red"), ("AnEn_FS", "AnEn-FS", "orange"), ("DeepAnalog_kstation", "Deep Analog", "purple"),
               ("A2E_T3_kall", "A2E (T = 3)", "deepskyblue"), ("A2E_kall", "A2E", "blue"), ("CA2E_kall", "CA2E", "green")]
GERMANY_FILE = DATA_DIR / "germany.geojson"
LABEL_OFFSETS = [(5, 11), (5, -11), (-25, 0), (25, 0)]   # label positions in points


def station_coordinates() -> pd.DataFrame:
    """Latitude and longitude of the stations, read from the dataset file without the forecasts and observations."""
    with np.load(DATA_DIR / "dwd_ifs" / "dwd_ifs_hres.npz") as f:
        return pd.DataFrame({"lat": f["lat"], "lon": f["lon"]},
                            index=pd.Index([str(s) for s in f["station_id"]], name="station_id"))


def best_model_figure(metric: str = "CRPS"):
    """Map of the stations, coloured by the method with the lowest score in the test period."""
    scores = metrics()[metric][[label for label, *_ in BEST_MODELS]]
    scores.index = scores.index.astype(str).str.zfill(5)
    best = scores.idxmin(axis=1)
    coordinates = station_coordinates().loc[scores.index]
    states = json.load(open(GERMANY_FILE))["features"]
    with plt.style.context("default"):
        fig, ax = plt.subplots(figsize=(8, 8))
        for state in states:
            geometry = state["geometry"]
            polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
            for polygon in polygons:
                for ring in polygon:
                    x, y = np.asarray(ring).T
                    ax.fill(x, y, facecolor="lightgray", edgecolor="black", linewidth=1.0, zorder=1)
        for label, name, color in BEST_MODELS:
            stations = best.index[best == label]
            ax.scatter(coordinates.loc[stations, "lon"], coordinates.loc[stations, "lat"], color=color, label=name,
                       s=100, zorder=3)
        ax.set_aspect(1 / np.cos(np.radians(coordinates["lat"].mean())))
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title("Best Model per Location")
        legend = ax.legend(loc="upper right", fontsize=8)
        bbox = dict(boxstyle="round4", facecolor="white", alpha=0.9, edgecolor="none")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        radius = 5 * fig.dpi / 72                       # marker of size s = 100 (diameter 10 points)
        points = {station: matplotlib.transforms.Bbox.from_bounds(x - radius, y - radius, 2 * radius, 2 * radius)
                  for station, (x, y) in zip(coordinates.index,
                                             ax.transData.transform(coordinates[["lon", "lat"]].to_numpy()))}
        labels = [legend.get_window_extent(renderer)]
        for station, (lat, lon) in coordinates[["lat", "lon"]].sort_values("lat", ascending=False).iterrows():
            obstacles = labels + [box for other, box in points.items() if other != station]
            candidates = []                           # above the point, otherwise the position with the least overlap
            for offset in LABEL_OFFSETS:
                label = ax.annotate(station, (lon, lat), textcoords="offset points", xytext=offset, ha="center",
                                    va="center", fontsize=7, bbox=bbox, zorder=3)
                extent = label.get_window_extent(renderer).expanded(1.05, 1.1)
                overlap = sum(max(0, min(extent.x1, o.x1) - max(extent.x0, o.x0)) *
                              max(0, min(extent.y1, o.y1) - max(extent.y0, o.y0)) for o in obstacles)
                label.remove()
                candidates.append((overlap, offset))
                if overlap == 0:
                    break
            _, offset = min(candidates, key=lambda c: c[0])
            label = ax.annotate(station, (lon, lat), textcoords="offset points", xytext=offset, ha="center",
                                va="center", fontsize=7, bbox=bbox, zorder=3)
            labels.append(label.get_window_extent(renderer).expanded(1.05, 1.1))
        fig.tight_layout()
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES_DIR / "best_model_per_location.png", dpi=300)
        plt.close(fig)
    print(f"Written: {FIGURES_DIR / 'best_model_per_location.png'}")
    print(f"Best model per station ({metric}):", best.map({l: n for l, n, _ in BEST_MODELS}).value_counts().to_dict())


def main():
    selections = forward_selections()
    forward_selection_figure(selections)
    similarity_figure()
    best_model_figure()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for name, tex in (("deepanalog_tuning", deepanalog_tuning_table()), ("runtimes", runtime_table(selections))):
        (TABLES_DIR / f"{name}.tex").write_text(tex)
        print(tex)
    peen_summary()


if __name__ == "__main__":
    main()
