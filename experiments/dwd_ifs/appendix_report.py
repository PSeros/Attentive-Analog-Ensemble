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
Figure similarity_comparison.pdf: Bias, RMSE, CRPS and SCRPS per station in the test period of A2E and CA2E with the
    cosine similarity (A2E_kall, CA2E_kall) and the Euclidean distance (tag euclidean: A2E_euclidean_kall,
    CA2E_euclidean_kall), metrics_evaluation.csv.
Printed: validation CRPS of PeEn per k (peen_k_selection.csv).

Run from the repository root:
    uv run -m experiments.dwd_ifs.appendix_report

Results in dwd_ifs/evaluation/: Figures/forward_selection.pdf and Figures/similarity_comparison.pdf (and .png),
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
import matplotlib.pyplot as plt

from .paths import PROJECT_ROOT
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
SIMILARITY_COLORS = [("Cosine similarity", "#0072B2"), ("Euclidean distance", "#E69F00")]   # Okabe-Ito blue, orange


def similarity_figure():
    """Boxplots of the scores per station of A2E and CA2E with the cosine similarity and the Euclidean distance."""
    table = metrics()
    matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                                "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8,
                                "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH_IN, 2.3))
    for ax, (letter, metric) in zip(axes, zip("abcd", ["Bias", "RMSE", "CRPS", "SCRPS"])):
        for i, (name, *labels) in enumerate(SIMILARITY_MODELS):
            for j, (label, (_, color)) in enumerate(zip(labels, SIMILARITY_COLORS)):
                ax.boxplot(table[(metric, label)].dropna(), positions=[i + (j - 0.5) * 0.36], widths=0.3,
                           patch_artist=True,
                           boxprops=dict(facecolor=matplotlib.colors.to_rgba(color, 0.25), edgecolor=color,
                                         linewidth=0.8),
                           medianprops=dict(color=color, linewidth=1.5),
                           whiskerprops=dict(color=color, linewidth=0.8), capprops=dict(color=color, linewidth=0.8),
                           flierprops=dict(marker="o", markersize=2.5, markerfacecolor=color, markeredgewidth=0,
                                           alpha=0.8))
        ax.set_xticks(range(len(SIMILARITY_MODELS)), [name for name, *_ in SIMILARITY_MODELS])
        ax.set_xlim(-0.6, len(SIMILARITY_MODELS) - 0.4)
        ax.set_title(rf"$\mathbf{{({letter})}}$ {metric}" + ("" if metric == "SCRPS" else " (m/s)"), loc="left",
                     fontsize=8)
        ax.grid(axis="y", color="#E0E0E0", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", length=0)
    fig.legend(handles=[matplotlib.patches.Patch(facecolor=matplotlib.colors.to_rgba(c, 0.25), edgecolor=c,
                                                 linewidth=0.8, label=l) for l, c in SIMILARITY_COLORS],
               loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.0)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"similarity_comparison.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Written: {FIGURES_DIR / 'similarity_comparison.pdf'}")


def main():
    selections = forward_selections()
    forward_selection_figure(selections)
    similarity_figure()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for name, tex in (("deepanalog_tuning", deepanalog_tuning_table()), ("runtimes", runtime_table(selections))):
        (TABLES_DIR / f"{name}.tex").write_text(tex)
        print(tex)
    peen_summary()


if __name__ == "__main__":
    main()
