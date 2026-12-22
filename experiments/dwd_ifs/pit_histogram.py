"""
PIT histograms of the analog methods and the A2E variants on the test period 2024 of the DWD/IFS dataset.

Values of the per-sample files (experiments/dwd_ifs/scores.py), pooled over all test queries of all stations, N_BINS
classes, relative frequency (1: uniform distribution):
    A2E variants                      pit, the randomized PIT of the weighted ensemble (attention weights)
    AnEn, AnEn-FS, Deep Analog        pit_rank, the randomized rank of the observation among the k equally weighted
                                      members; their PIT takes only the k + 1 values 0, 1/k, ..., 1, which cannot be
                                      distributed evenly over the classes

Models and colors as in results_report.py: AnEn, AnEn-FS, Deep Analog (top row), A2E (T = 3), A2E, CA2E (bottom row).

Run from the repository root:
    uv run -m experiments.dwd_ifs.pit_histogram

Results in dwd_ifs/evaluation/Figures/: pit_histograms.pdf, pit_histograms.png
"""
import glob

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from .paths import PROJECT_ROOT
from .results_report import GROUPS, MODELS, TEXT_WIDTH_IN

EVALUATION_DIR = PROJECT_ROOT / "dwd_ifs" / "evaluation"
FIGURES_DIR = EVALUATION_DIR / "Figures"
N_BINS = 10


EQUAL_WEIGHTS = {"AnEn", "AnEn_FS", "DeepAnalog_kstation"}   # ensembles with equal weights: pit_rank


def pit_values(model: str) -> np.ndarray:
    files = sorted(glob.glob(str(EVALUATION_DIR / model / "per_sample" / f"{model}_*.npz")))
    if not files:
        raise SystemExit(f"No per-sample files of {model}")
    key = "pit_rank" if model in EQUAL_WEIGHTS else "pit"
    if key not in np.load(files[0]):
        raise SystemExit(f"{model}: no {key} in the per-sample files, evaluate the model again")
    return np.concatenate([np.load(f)[key] for f in files])


def main():
    models = [(m, name, group) for m, name, group in MODELS if group != "reference"]
    matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                                "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8,
                                "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 3.4), sharex=True, sharey=True)
    edges = np.arange(N_BINS + 1) / N_BINS
    frequencies = {}
    for m, _, _ in models:
        counts, _ = np.histogram(pit_values(m), bins=edges)
        frequencies[m] = counts / counts.mean()
    top = max(f.max() for f in frequencies.values())
    for ax, (m, name, group) in zip(axes.ravel(), models):
        color = GROUPS[group][1]
        ax.bar(edges[:-1], frequencies[m], width=np.diff(edges) * 0.9, align="edge", color=color, alpha=0.85,
               linewidth=0)
        ax.axhline(1, color="#606060", linewidth=0.6)
        ax.set_title(name, fontsize=8)
        ax.set_ylim(0, 1.05 * top)
        ax.set_xlim(0, 1)
        ax.grid(axis="y", color="#E0E0E0", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        print(f"{m:16} " + " ".join(f"{v:.3f}" for v in frequencies[m]))
    for ax in axes[1]:
        ax.set_xlabel("PIT")
    for ax in axes[:, 0]:
        ax.set_ylabel("Relative frequency")
    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"pit_histograms.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Written: {FIGURES_DIR / 'pit_histograms.pdf'}")


if __name__ == "__main__":
    main()
