"""
Main results of the DWD/IFS evaluation on the test period 2024: table of the mean scores over the stations and boxplot
of the CRPS per station.

Models: the reference forecasts (IFS, persistence, PeEn), AnEn, AnEn with forward selection (AnEn-FS), Deep Analog
with k per station, A2E with T = 3, A2E and CA2E with the softmax over the whole usable archive (k = all).

Table: Bias, RMSE, CRPS and SCRPS as means over the station means (metrics_evaluation.csv) and the median of the
effective ensemble size ESS = (sum w)^2 / sum w^2 over all test queries. The ESS is read from the per-sample files
where they hold it; for ensembles with equal weights it equals the number of members: 1 for IFS and persistence, k of
PeEn (peen_k_selection.csv), of AnEn (k_selection/AnEn.csv) and of AnEn-FS (AnEn_FS_<station>.json) per station. The
SCRPS is not given for one-member forecasts and for PeEn, whose SCRPS is infinite for members without spread.

Boxplot of the analog methods and the A2E variants (the reference forecasts only in the table): (a) CRPS per station,
(b) CRPS skill per station relative to AnEn-FS, 1 - CRPS / CRPS_AnEn-FS in percent, with the number of stations where
the model is better than AnEn-FS.

Run from the repository root:
    uv run -m experiments.dwd_ifs.results_report

Results in dwd_ifs/evaluation/:
    Figures/crps_boxplot.pdf, Figures/crps_boxplot.png   boxplot
    tables/main_table.tex                                 table (booktabs)
"""
import glob
import json

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from .paths import PROJECT_ROOT

EVALUATION_DIR = PROJECT_ROOT / "dwd_ifs" / "evaluation"
TRAINED_MODELS_DIR = PROJECT_ROOT / "dwd_ifs" / "Trained_Models"
FIGURES_DIR = EVALUATION_DIR / "Figures"
TABLES_DIR = EVALUATION_DIR / "tables"

# (label in metrics_evaluation.csv, name in the paper, group)
MODELS = [
    ("IFS", "IFS", "reference"),
    ("Persistence", "Persistence", "reference"),
    ("PeEn", "PeEn", "reference"),
    ("AnEn", "AnEn", "analog"),
    ("AnEn_FS", "AnEn-FS", "analog"),
    ("DeepAnalog_kstation", "Deep Analog", "analog"),
    ("A2E_T3_kall", "A2E ($T = 3$)", "a2e"),
    ("A2E_kall", "A2E", "a2e"),
    ("CA2E_kall", "CA2E", "a2e"),
]
REFERENCE = "AnEn_FS"
NO_SCRPS = {"IFS", "Persistence", "PeEn"}
GROUPS = {"reference": ("Reference forecasts", "#8C8C8C"),
          "analog": ("Analog methods", "#0072B2"),     # Okabe-Ito blue
          "a2e": ("A2E variants", "#D55E00")}         # Okabe-Ito vermillion
METRICS = ["Bias", "RMSE", "CRPS", "SCRPS"]
BOLD = {"RMSE", "CRPS", "SCRPS"}                     # lowest value in bold
TEXT_WIDTH_IN = 372 / 72.27                          # \textwidth of sn-jnl


def metrics() -> pd.DataFrame:
    table = pd.read_csv(EVALUATION_DIR / "metrics_evaluation.csv", index_col=0, header=[0, 1])
    table.index = table.index.astype(str).str.zfill(5)
    missing = [m for m, _, _ in MODELS if ("CRPS", m) not in table.columns]
    if missing:
        raise SystemExit(f"No results of {missing} in metrics_evaluation.csv")
    return table


def constant_k(model: str) -> dict:
    """Members per station of the equal-weight ensembles without ESS in their per-sample files."""
    if model in ("IFS", "Persistence"):
        return {}
    if model == "PeEn":
        peen = pd.read_csv(EVALUATION_DIR / "peen_k_selection.csv")
        return {"all": int(peen.loc[peen["CRPS_validation"].idxmin(), "k"])}
    if model == "AnEn":
        k = pd.read_csv(EVALUATION_DIR / "k_selection" / "AnEn.csv", index_col=0)["k"]
        return {f"{s:05d}" if isinstance(s, (int, np.integer)) else str(s).zfill(5): int(v) for s, v in k.items()}
    if model == "AnEn_FS":
        return {json.load(open(f))["station"]: int(json.load(open(f))["k"])
                for f in glob.glob(str(TRAINED_MODELS_DIR / "AnEn" / "*" / "AnEn_FS_*.json"))}
    raise ValueError(f"No ensemble size for {model}")


def ess_median(model: str) -> float:
    """Median of the ESS over all test queries of all stations."""
    files = sorted(glob.glob(str(EVALUATION_DIR / model / "per_sample" / f"{model}_*.npz")))
    values, ks = [], None
    for f in files:
        data = np.load(f)
        if "ess" in data:
            values.append(data["ess"])
            continue
        station = f.rsplit("_", 1)[1][:-4]
        ks = constant_k(model) if ks is None else ks
        k = 1 if model in ("IFS", "Persistence") else ks.get(station, ks.get("all"))
        values.append(np.full(len(data["time"]), float(k)))
    return float(np.median(np.concatenate(values)))


def latex_table(table: pd.DataFrame) -> str:
    means = {m: {metric: table[(metric, m)].mean() for metric in METRICS} for m, _, _ in MODELS}
    for m in NO_SCRPS:
        means[m]["SCRPS"] = np.nan
    best = {metric: min(v[metric] for v in means.values() if np.isfinite(v[metric])) for metric in BOLD}
    lines = [r"\begin{tabular}{llccccr}", r"\toprule",
             r" & Model & Bias & RMSE & CRPS & SCRPS & ESS \\", r"\midrule"]
    group_names = {"reference": "Reference", "analog": "Analog", "a2e": "A2E"}
    previous = None
    for m, name, group in MODELS:
        if previous is not None and group != previous:
            lines.append(r"\midrule")
        cells = []
        for metric in METRICS:
            value = means[m][metric]
            if not np.isfinite(value):
                cells.append("--")
                continue
            text = f"{value:.4f}".replace("-", "$-$")
            cells.append(rf"\textbf{{{text}}}" if metric in BOLD and np.isclose(value, best[metric]) else text)
        ess = ess_median(m)
        first = group_names[group] if group != previous else ""
        lines.append(f"{first} & {name} & " + " & ".join(cells) + f" & {ess:.0f} \\\\")
        previous = group
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def boxplot(table: pd.DataFrame):
    crps = pd.DataFrame({m: table[("CRPS", m)] for m, _, _ in MODELS})
    methods = [(m, name, group) for m, name, group in MODELS if group != "reference"]
    analog = [(m, name, group) for m, name, group in methods if m != REFERENCE]
    skill = 100 * (1 - crps[[m for m, _, _ in analog]].div(crps[REFERENCE], axis=0))

    matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                                "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8,
                                "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(TEXT_WIDTH_IN, 3.6),
                                     gridspec_kw={"height_ratios": [len(methods), len(analog)]})

    def draw(ax, data, models):
        positions = np.arange(len(models))[::-1]
        for pos, (m, _, group) in zip(positions, models):
            color = GROUPS[group][1]
            ax.boxplot(data[m].dropna(), positions=[pos], vert=False, widths=0.6, patch_artist=True,
                       boxprops=dict(facecolor=matplotlib.colors.to_rgba(color, 0.25), edgecolor=color, linewidth=0.8),
                       medianprops=dict(color=color, linewidth=1.5),
                       whiskerprops=dict(color=color, linewidth=0.8), capprops=dict(color=color, linewidth=0.8),
                       flierprops=dict(marker="o", markersize=2.5, markerfacecolor=color, markeredgewidth=0,
                                       alpha=0.8))
        ax.set_yticks(positions, [name for _, name, _ in models])
        ax.grid(axis="x", color="#E0E0E0", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        return positions

    draw(ax_a, crps, methods)
    ax_a.set_xlabel("CRPS per station (m/s)")
    ax_a.set_title(r"$\mathbf{(a)}$ CRPS", loc="left", fontsize=8)
    ax_a.legend(handles=[Patch(facecolor=matplotlib.colors.to_rgba(c, 0.25), edgecolor=c, linewidth=0.8, label=l)
                         for key, (l, c) in GROUPS.items() if key != "reference"],
                loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False, fontsize=7, borderaxespad=0.2)

    positions = draw(ax_b, skill, analog)
    ax_b.axvline(0, color="#606060", linewidth=0.6)
    ax_b.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax_b.set_xlabel("CRPS skill relative to AnEn-FS per station (%)")
    ax_b.set_title(r"$\mathbf{(b)}$ CRPS skill relative to AnEn-FS", loc="left", fontsize=8)
    right = ax_b.get_xlim()[1]
    for pos, (m, _, _) in zip(positions, analog):
        better = int((skill[m] > 0).sum())
        ax_b.text(right, pos, f"{better}/{skill[m].notna().sum()}", va="center", ha="left", fontsize=7,
                  color="#404040")
    ax_b.text(right, positions[0] + 0.9, "better", va="center", ha="left", fontsize=7, color="#404040")

    fig.tight_layout(h_pad=1.2)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"crps_boxplot.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    table = metrics()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tex = latex_table(table)
    (TABLES_DIR / "main_table.tex").write_text(tex)
    print(tex)
    boxplot(table)
    print(f"Written: {TABLES_DIR / 'main_table.tex'}, {FIGURES_DIR / 'crps_boxplot.pdf'}")


if __name__ == "__main__":
    main()
