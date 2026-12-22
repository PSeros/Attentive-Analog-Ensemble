"""
Effective ensemble size (ESS), temperature and inference modes of A2E (T = 3), A2E and CA2E on the DWD/IFS dataset.

ESS = (sum w)^2 / sum w^2 of the attention weights of a query.

Figure ess.pdf:
    (a) ESS in training: per epoch the mean ESS of the training queries (history key "ess", archive of lookback
        windows), median over the 69 A2E models (band: 25-75 %, epochs reached by at least half of the models) and CA2E
    (b) scale g of the cross-attention per epoch (history key "g"), as in (a)
    (c) distribution of the ESS per test query (share of the queries per logarithmic class) with the softmax over the whole usable archive (k = all, per-sample
        files), with the ensemble sizes of AnEn (k = 50), AnEn-FS and Deep Analog (median of k over the test queries)
    (d) median ESS per test query (k = all) by decile of the IFS wind speed forecast at 10 m (IFS per-sample files, the
        same queries and classes for all models), plotted at the median forecast of each decile
Figure k_sensitivity.pdf: mean CRPS over the stations on the validation period 2023 for each k, softmax top-k and
    uniform top-k, from k_selection/<model>_kcurve.csv (k up to the whole usable archive, "all") or, if missing, from
    k_selection/<model>_kstation.csv (k up to 2000); the lowest value of each curve is marked by a ring
    (softmax: solid, uniform: dashed), its k is given in the legend.
Table inference_modes.tex: test CRPS, k and median ESS of the inference modes softmax over the whole archive, softmax
    top-k with k = 500 and k per station, uniform top-k with k = 500 and k per station. Missing evaluations: "--".

Training values at the end of the training (best epoch) are printed: ESS, g and the shares of weights and gradients
outside the 100 largest weights (history keys weight_share_outside_top100, grad_share_outside_top100).

Run from the repository root:
    uv run -m experiments.dwd_ifs.ess_report

Results in dwd_ifs/evaluation/: Figures/ess.pdf, Figures/k_sensitivity.pdf (and .png), tables/inference_modes.tex
"""
import glob
import json

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt

from .paths import PROJECT_ROOT
from .results_report import TEXT_WIDTH_IN, constant_k

EVALUATION_DIR = PROJECT_ROOT / "dwd_ifs" / "evaluation"
TRAINED_MODELS_DIR = PROJECT_ROOT / "dwd_ifs" / "Trained_Models"
FIGURES_DIR = EVALUATION_DIR / "Figures"
TABLES_DIR = EVALUATION_DIR / "tables"

# (label prefix of the evaluation, name, color, history files)
VARIANTS = [
    ("A2E_T3", "A2E ($T = 3$)", "#E69F00", "A2E/T3/*/A2E_*_history.json"),
    ("A2E", "A2E", "#D55E00", "A2E/[0-9]*/A2E_*_history.json"),
    ("CA2E", "CA2E", "#CC79A7", "CA2E/CA2E_*_history.json"),
]
# (suffix of the evaluation label, description in the table)
MODES = [
    ("_kall", "softmax, all windows"),
    ("_k500", "softmax, top-$k$, $k = 500$"),
    ("_kstation", "softmax, top-$k$, $k$ per station"),
    ("_uniform_k500", "uniform, top-$k$, $k = 500$"),
    ("_uniform_kstation", "uniform, top-$k$, $k$ per station"),
]
REFERENCE_K = [("AnEn", "AnEn"), ("AnEn_FS", "AnEn-FS"), ("DeepAnalog_kstation", "Deep Analog")]
K_FIXED = 500
K_CRPS_MAX = 0.6           # upper end of the y-axis of k_sensitivity: the uniform top-k exceeds it for large k, up to the
                           # CRPS of the unconditional distribution of the archive (about 1.2)
ESS_RANGE = (30, 15000)    # x-axis of (c); below 30 lie less than 0.01 % of the test queries
ESS_TICKS = [50, 100, 300, 1000, 3000, 10000]


def style():
    matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                                "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8,
                                "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})


def clean(ax):
    ax.grid(color="#E0E0E0", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def histories(pattern: str) -> list[dict]:
    return [json.load(open(f)) for f in sorted(glob.glob(str(TRAINED_MODELS_DIR / pattern)))]


def per_epoch(runs: list[dict], key: str) -> pd.DataFrame:
    """Median and quartiles over the runs per epoch, epochs reached by at least half of the runs."""
    table = pd.DataFrame({i: pd.Series(r["history"][key]) for i, r in enumerate(runs)})
    table = table[table.notna().sum(axis=1) >= max(1, len(runs) / 2)]
    return pd.DataFrame({"median": table.median(axis=1), "q25": table.quantile(0.25, axis=1),
                         "q75": table.quantile(0.75, axis=1)})


def per_sample(model: str) -> pd.DataFrame | None:
    files = sorted(glob.glob(str(EVALUATION_DIR / model / "per_sample" / f"{model}_*.npz")))
    if not files:
        return None
    frames = []
    for f in files:
        data = np.load(f)
        frame = pd.DataFrame({"time": data["time"], "crps": data["crps"], "ens_mean": data["ens_mean"]})
        frame["ess"] = data["ess"] if "ess" in data else np.nan
        frame["station"] = f.rsplit("_", 1)[1][:-4]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def training_summary():
    for prefix, name, _, pattern in VARIANTS:
        runs = histories(pattern)
        if not runs:
            print(f"{prefix}: no histories ({pattern})")
            continue
        best = {key: [r["history"][key][r["best_epoch"] - 1] for r in runs if key in r["history"]]
                for key in ("ess", "val_ess", "g", "weight_share_outside_top100", "grad_share_outside_top100")}
        first = {key: [r["history"][key][0] for r in runs if key in r["history"]] for key in ("ess", "g")}
        print(f"{prefix} ({len(runs)} runs), median at the best epoch: "
              + ", ".join(f"{k} {np.median(v):.3g}" for k, v in best.items() if v)
              + "; first epoch: " + ", ".join(f"{k} {np.median(v):.3g}" for k, v in first.items() if v))


def ess_figure():
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_IN, 4.2))
    (ax_a, ax_b), (ax_c, ax_d) = axes
    for prefix, name, color, pattern in VARIANTS:
        runs = histories(pattern)
        if not runs:
            continue
        for ax, key in ((ax_a, "ess"), (ax_b, "g")):
            curve = per_epoch(runs, key)
            epochs = curve.index + 1
            ax.plot(epochs, curve["median"], color=color, linewidth=1.2, label=name)
            if len(runs) > 1:
                ax.fill_between(epochs, curve["q25"], curve["q75"], color=color, alpha=0.2, linewidth=0)
    ax_a.set_title(r"$\mathbf{(a)}$ ESS in training", loc="left", fontsize=8)
    ax_a.set_xlabel("Epoch")
    ax_a.set_ylabel("ESS")
    ax_b.set_title(r"$\mathbf{(b)}$ Scale $g$ in training", loc="left", fontsize=8)
    ax_b.set_xlabel("Epoch")
    ax_b.set_ylabel("$g$")
    ax_a.legend(frameon=False, fontsize=7)

    bins = np.logspace(np.log10(ESS_RANGE[0]), np.log10(ESS_RANGE[1]), 50)
    ifs = per_sample("IFS")[["station", "time", "ens_mean"]].rename(columns={"ens_mean": "ifs"})
    ifs["decile"] = pd.qcut(ifs["ifs"], 10, labels=False)
    centers = ifs.groupby("decile")["ifs"].median()
    deciles = {}
    for prefix, name, color, _ in VARIANTS:
        data = per_sample(f"{prefix}_kall")
        if data is None or data["ess"].isna().all():
            continue
        ax_c.hist(data["ess"], bins=bins, histtype="step", color=color, linewidth=1.2,
                  weights=np.full(len(data), 100 / len(data)), label=name)
        joined = data.merge(ifs, on=["station", "time"], how="inner", validate="one_to_one")
        if len(joined) != len(data):
            raise SystemExit(f"{prefix}_kall: {len(data) - len(joined)} queries without IFS forecast")
        deciles[name] = (color, joined.groupby("decile")["ess"].median())
    top = ax_c.get_ylim()[1]
    for model, name in REFERENCE_K:
        data = per_sample(model)
        if data is None:
            continue
        if data["ess"].isna().any():
            ks = constant_k(model)
            data["ess"] = data["station"].map(lambda s: ks.get(s, ks.get("all")))
        k = float(data["ess"].median())
        ax_c.axvline(k, color="#606060", linewidth=0.6)
        ax_c.text(k * 1.08, top * 0.95, name, rotation=90, va="top", ha="left", fontsize=7, color="#404040")
    ax_c.set_xscale("log")
    ax_c.set_xlim(*ESS_RANGE)
    ax_c.set_xticks(ESS_TICKS, [str(t) for t in ESS_TICKS])
    ax_c.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_c.set_title(r"$\mathbf{(c)}$ ESS per test query", loc="left", fontsize=8)
    ax_c.set_xlabel("ESS")
    ax_c.set_ylabel("Share of test queries (%)")
    for name, (color, medians) in deciles.items():
        ax_d.plot(centers.loc[medians.index], medians.values, color=color, linewidth=1.2, marker="o", markersize=3,
                  label=name)
    ax_d.set_title(r"$\mathbf{(d)}$ ESS by forecast wind speed", loc="left", fontsize=8)
    ax_d.set_xlabel("IFS wind speed forecast at 10 m (m/s)")
    ax_d.set_ylabel("Median ESS")
    for ax in axes.ravel():
        clean(ax)
    fig.tight_layout(h_pad=1.0, w_pad=1.2)
    save(fig, "ess")


def curve_table(prefix: str, uniform: bool) -> pd.DataFrame | None:
    """Validation CRPS per station and k: k_selection/<model>_kcurve.csv (k up to all windows), else _kstation.csv."""
    mode = "_uniform" if uniform else ""
    for suffix in ("_kcurve", "_kstation"):
        path = EVALUATION_DIR / "k_selection" / f"{prefix}{mode}{suffix}.csv"
        if path.exists():
            return pd.read_csv(path, index_col=0)
    return None


def k_sensitivity_figure():
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.6))
    largest = 0
    curves = []
    for prefix, name, color, _ in VARIANTS:
        for uniform, linestyle, mode in ((False, "-", "softmax"), (True, "--", "uniform")):
            table = curve_table(prefix, uniform)
            if table is None:
                continue
            ks = sorted(int(c[6:]) for c in table.columns if c.startswith("CRPS_k") and c[6:].isdigit())
            means = table[[f"CRPS_k{k}" for k in ks]].mean()
            all_mean = table["CRPS_kall"].mean() if "CRPS_kall" in table.columns else None
            curves.append((name, color, linestyle, mode, ks, means.values, all_mean))
            largest = max(largest, ks[-1])
    x_all = largest * 2.5
    for name, color, linestyle, mode, ks, means, all_mean in curves:
        values, positions = list(means), list(ks)
        if all_mean is not None:
            values.append(all_mean)
            positions.append(x_all)
        best = int(np.argmin(values))
        best_k = "all" if positions[best] == x_all else str(positions[best])
        ax.plot(ks, means, color=color, linestyle=linestyle, linewidth=1.2, marker="o", markersize=2.5,
                label=f"{name}, {mode} (lowest at $k$ = {best_k})")
        if all_mean is not None:
            ax.plot([ks[-1], x_all], [means[-1], all_mean], color=color, linestyle=":", linewidth=1.0)
            ax.plot([x_all], [all_mean], color=color, marker="o", markersize=2.5)
        ax.scatter([positions[best]], [values[best]], s=45, facecolor="white", edgecolor=color, linewidth=1.3,
                   linestyle="-" if mode == "softmax" else (0, (1.6, 1.1)), zorder=5)
    ticks = [t for t in (10, 30, 100, 300, 1000, 3000, 10000, 30000) if t <= largest]
    if largest not in ticks and largest / ticks[-1] >= 2:
        ticks.append(largest)
    labels = [str(t) for t in ticks]
    if any(c[6] is not None for c in curves):
        ticks.append(x_all)
        labels.append("all")
    ax.set_xscale("log")
    ax.set_xticks(ticks, labels)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(0.495, K_CRPS_MAX)
    ax.set_xlabel("$k$")
    ax.set_ylabel("Mean CRPS, validation 2023")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.375, 1.0))
    clean(ax)
    fig.tight_layout()
    save(fig, "k_sensitivity")


def save(fig, name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Written: {FIGURES_DIR / name}.pdf")


def inference_table() -> str:
    metrics = pd.read_csv(EVALUATION_DIR / "metrics_evaluation.csv", index_col=0, header=[0, 1])
    lines = [r"\begin{tabular}{llrrc}", r"\toprule", r"Model & Inference mode & $k$ & ESS & CRPS \\", r"\midrule"]
    for i, (prefix, name, _, _) in enumerate(VARIANTS):
        if i:
            lines.append(r"\midrule")
        for j, (suffix, mode) in enumerate(MODES):
            label = prefix + suffix
            crps = metrics[("CRPS", label)].mean() if ("CRPS", label) in metrics.columns else np.nan
            data = per_sample(label)
            ess = data["ess"].median() if data is not None and data["ess"].notna().all() else np.nan
            if suffix.endswith("_kstation"):
                path = EVALUATION_DIR / "k_selection" / f"{label}.csv"
                k = f"{pd.read_csv(path)['k'].median():.0f}" if path.exists() else "--"
            else:
                k = "all" if suffix == "_kall" else str(K_FIXED)
            cells = [name if j == 0 else "", mode, k, "--" if np.isnan(ess) else f"{ess:.0f}",
                     "--" if np.isnan(crps) else f"{crps:.4f}"]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    style()
    training_summary()
    ess_figure()
    k_sensitivity_figure()
    tex = inference_table()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "inference_modes.tex").write_text(tex)
    print(tex)


if __name__ == "__main__":
    main()
