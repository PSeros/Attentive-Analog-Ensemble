"""
Significance of the score differences between A2E, A2E (T = 3), CA2E and AnEn-FS on the test period 2024 of the
DWD/IFS dataset.

Input: the per-sample files of the evaluation (evaluation/<model>/per_sample/<model>_<station>.npz). All models of a
pair are scored on the same queries of each station.

Statistic: the mean over the stations of the station means, as in the table of results_report.py. For a pair
(model, reference) the paired differences D = S_model - S_reference per station and target time give the mean
difference D (D < 0: the model is better) and the relative difference 100 (mean_model / mean_reference - 1) in percent.

Moving block bootstrap over the calendar days of the test period: blocks of BLOCK_DAYS consecutive days drawn with
replacement until the number of test days is reached, the same days for all stations, all pairs and all models
(keeps the correlation between the stations and the autocorrelation within a block); N_BOOTSTRAP draws with the fixed
seed SEED. The station means of a draw are computed from the sums and numbers of the scores per day, so stations with
missing hours enter with their own number of queries. Results per pair, score and block length:
    - 95 % percentile interval of the mean difference and of the relative difference,
    - two-sided bootstrap p-value min(1, 2 (min(#{D* <= 0}, #{D* >= 0}) + 1) / (N_BOOTSTRAP + 1)),
    - number of stations at which the model is better (station mean of D < 0).
Per model also the 95 % interval of its mean score with the same draws (not paired).

Run from the repository root:
    uv run -m experiments.dwd_ifs.significance

Results in dwd_ifs/evaluation/:
    significance/significance_pairs.csv    pairs (model, reference, score, block_days, means, intervals, p, stations)
    significance/significance_models.csv   models (score, block_days, mean, interval)
    tables/significance_table.tex          CRPS of the pairs, blocks of TABLE_BLOCK_DAYS days (booktabs)
"""
import glob

import numpy as np
import pandas as pd

from .paths import PROJECT_ROOT
from .results_report import MODELS

EVALUATION_DIR = PROJECT_ROOT / "dwd_ifs" / "evaluation"
OUTPUT_DIR = EVALUATION_DIR / "significance"
TABLES_DIR = EVALUATION_DIR / "tables"

SCORES = ["CRPS", "SCRPS"]
BLOCK_DAYS = [1, 5]       # block lengths of the bootstrap in days
N_BOOTSTRAP = 10000
SEED = 42
# (model, reference): D = score_model - score_reference
PAIRS = [
    ("A2E_kall", "AnEn_FS"), ("A2E_T3_kall", "AnEn_FS"), ("CA2E_kall", "AnEn_FS"),
    ("A2E_kall", "A2E_T3_kall"), ("CA2E_kall", "A2E_kall"),
]
NAMES = {m: name for m, name, _ in MODELS}
TABLE_BLOCK_DAYS = 5      # block length of the LaTeX table


def load(model: str) -> dict:
    """Per-sample time and scores of each station ({station: {"time", "crps", "scrps"}})."""
    files = sorted(glob.glob(str(EVALUATION_DIR / model / "per_sample" / f"{model}_*.npz")))
    if not files:
        raise SystemExit(f"No per-sample files of {model}")
    out = {}
    for f in files:
        data = np.load(f)
        out[f.rsplit("_", 1)[1][:-4]] = {key: data[key] for key in ("time", "crps", "scrps")}
    return out


def block_draws(n_days: int, block_days: int, rng) -> np.ndarray:
    """N_BOOTSTRAP x n_days resampled day numbers: moving blocks of block_days consecutive days."""
    n_blocks = int(np.ceil(n_days / block_days))
    starts = rng.integers(0, n_days - block_days + 1, size=(N_BOOTSTRAP, n_blocks))
    days = (starts[:, :, None] + np.arange(block_days)[None, None, :]).reshape(N_BOOTSTRAP, -1)
    return days[:, :n_days]


def day_weights(draws: np.ndarray, n_days: int) -> np.ndarray:
    """N_BOOTSTRAP x n_days: how often each day is drawn."""
    weights = np.zeros((draws.shape[0], n_days))
    np.add.at(weights, (np.arange(draws.shape[0])[:, None], draws), 1.0)
    return weights


class DaySums:
    """Sums and numbers of the scores per station and day (stations x days)."""

    def __init__(self, data: dict, stations: list, key: str, first_day, n_days: int):
        self.sums = np.zeros((len(stations), n_days))
        self.counts = np.zeros((len(stations), n_days))
        for i, station in enumerate(stations):
            day = (data[station]["time"].astype("datetime64[D]") - first_day).astype(int)
            self.sums[i] = np.bincount(day, weights=data[station][key], minlength=n_days)
            self.counts[i] = np.bincount(day, minlength=n_days)

    def mean(self) -> float:
        """Mean over the stations of the station means."""
        return float(np.mean(self.sums.sum(axis=1) / self.counts.sum(axis=1)))

    def station_means(self) -> np.ndarray:
        return self.sums.sum(axis=1) / self.counts.sum(axis=1)

    def bootstrap(self, weights: np.ndarray) -> np.ndarray:
        """Mean over the stations of the station means for every draw (N_BOOTSTRAP)."""
        return np.mean((weights @ self.sums.T) / (weights @ self.counts.T), axis=1)


def p_value(boot: np.ndarray) -> float:
    return min(1.0, 2 * (min(np.sum(boot <= 0), np.sum(boot >= 0)) + 1) / (len(boot) + 1))


def main():
    models = sorted({m for pair in PAIRS for m in pair})
    data = {m: load(m) for m in models}
    stations = sorted(set.intersection(*(set(d) for d in data.values())))
    for m in models:
        for s in stations:
            if not np.array_equal(data[m][s]["time"], data[models[0]][s]["time"]):
                raise SystemExit(f"{m}, station {s}: other queries than {models[0]}")
    times = np.concatenate([data[models[0]][s]["time"] for s in stations]).astype("datetime64[D]")
    first_day, n_days = times.min(), int((times.max() - times.min()).astype(int)) + 1
    print(f"{len(stations)} stations, {n_days} days from {first_day}, {N_BOOTSTRAP} draws, blocks {BLOCK_DAYS} days")

    sums = {(m, score): DaySums(data[m], stations, score.lower(), first_day, n_days)
            for m in models for score in SCORES}
    weights = {b: day_weights(block_draws(n_days, b, np.random.default_rng(SEED)), n_days) for b in BLOCK_DAYS}

    pair_rows, model_rows = [], []
    for score in SCORES:
        for block_days, w in weights.items():
            boot = {m: sums[(m, score)].bootstrap(w) for m in models}
            for m in models:
                model_rows.append({"Model": m, "Score": score, "block_days": block_days,
                                   "n_stations": len(stations), "mean": sums[(m, score)].mean(),
                                   "ci_low": np.percentile(boot[m], 2.5), "ci_high": np.percentile(boot[m], 97.5)})
            for m, ref in PAIRS:
                a, b = sums[(m, score)], sums[(ref, score)]
                diff, rel = boot[m] - boot[ref], 100 * (boot[m] / boot[ref] - 1)
                pair_rows.append({
                    "Model": m, "Reference": ref, "Score": score, "block_days": block_days,
                    "n_stations": len(stations), "mean_model": a.mean(), "mean_reference": b.mean(),
                    "mean_D": a.mean() - b.mean(), "ci_low": np.percentile(diff, 2.5),
                    "ci_high": np.percentile(diff, 97.5), "rel_D": 100 * (a.mean() / b.mean() - 1),
                    "rel_ci_low": np.percentile(rel, 2.5), "rel_ci_high": np.percentile(rel, 97.5),
                    "p_bootstrap": p_value(diff), "n_model_better": int(np.sum(a.station_means() < b.station_means())),
                })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs, model_table = pd.DataFrame(pair_rows), pd.DataFrame(model_rows)
    pairs.to_csv(OUTPUT_DIR / "significance_pairs.csv", index=False)
    model_table.to_csv(OUTPUT_DIR / "significance_models.csv", index=False)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tex = latex_table(pairs, len(stations))
    (TABLES_DIR / "significance_table.tex").write_text(tex)

    pd.set_option("display.width", 220)
    print("\n" + pairs.round(4).to_string(index=False, formatters={"p_bootstrap": "{:.1e}".format}))
    print("\n" + model_table.round(4).to_string(index=False))
    print("\n" + tex)
    print(f"Results in {OUTPUT_DIR}, {TABLES_DIR / 'significance_table.tex'}")


def latex_table(pairs: pd.DataFrame, n_stations: int) -> str:
    """CRPS differences of the pairs (blocks of TABLE_BLOCK_DAYS days): relative difference, interval, p, stations."""
    crps = pairs[pairs["Score"] == "CRPS"]
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Model & Reference & $\Delta$CRPS (\%) & 95\,\% interval & $p$ & Stations \\",
             r"\midrule"]

    def number(x):
        return f"{x:.2f}".replace("-", "$-$")

    for m, ref in PAIRS:
        row = crps[(crps["Model"] == m) & (crps["Reference"] == ref)].set_index("block_days").loc[TABLE_BLOCK_DAYS]
        interval = f"[{number(row['rel_ci_low'])}, {number(row['rel_ci_high'])}]"
        p = row["p_bootstrap"]
        p_text = r"$<0.001$" if p < 0.001 else f"{p:.3f}"
        lines.append(f"{NAMES[m]} & {NAMES[ref]} & {number(row['rel_D'])} & {interval} & {p_text} & "
                     f"{int(row['n_model_better'])}/{n_stations} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
