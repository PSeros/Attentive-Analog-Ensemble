"""
PCA of the analog search spaces of AnEn_FS and CA2E on the DWD/IFS dataset.

Search spaces, one vector per window:
    AnEn_FS: the window t ± 1 of the forecast variables, each variable f scaled by w_f / sigma_f (predictor weights of
             the forward selection, AnEn_Train.py; standard deviations of the archive as in a2e.model.AnEn), 3 times the
             number of selected predictors as dimensions. The AnEn dissimilarity is the sum over the predictors of the
             Euclidean distances of these scaled windows; the PCA uses the Euclidean distance over all dimensions.
    CA2E:    the embedding of the window (d_model dimensions, location index of the station), L2-normalized as in the
             cosine similarity of the cross-attention.
Both methods use the same windows: the archive windows of the test evaluation (target times 2017 to 2024) that are
usable for CA2E (receptive field 6, value observed) and the common test queries of 2025 (StationData.test_queries).

Per station and method:
    PCA fitted on the archive windows: explained variance, participation ratio (sum λ)² / sum λ² as effective
    dimension, number of components for 90 % of the variance.
    R² of the observed wind speed at the target time from a linear regression on the first n components, fitted on the
    archive, scored on the test queries.
    Pearson correlation of the first N_CORRELATION components with the forecast variables at the target time, the
    observed wind speed, hour of day and day of year (cos, sin), on the archive windows.
CA2E over all stations of the run: PCA of the normalized embeddings of N_JOINT random archive windows per station in
one space, share of the variance between the station means (total and per component).

Run from the repository root:
    uv run -m experiments.dwd_ifs.embedding_pca --tag T6_n5_d64                          # all stations, figures 00282
    uv run -m experiments.dwd_ifs.embedding_pca --tag T6_n5_d64 --plot 00282 00704       # figures for these stations
    uv run -m experiments.dwd_ifs.embedding_pca --tag T6_n5_d64 00282 00298 00342        # these stations only

Results in dwd_ifs/evaluation/Embeddings/:
    embedding_pca_summary.csv                    per station and method (rows of other stations are kept)
    embedding_pca_<station>.png                  PC1/PC2 of both methods: observed wind speed, hour of day, day of year
    embedding_pca_<station>_components.png       explained variance, R² of the wind speed, correlations
    embedding_pca_<station>_predictors_<method>.png   PC1/PC2 of one method, coloured by each forecast variable
    embedding_pca_<station>_correlations.csv     correlations of the components (table of the figure)
    embedding_pca_CA2E_stations.png              joint PCA of CA2E over the stations of the run
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import argparse
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
import tensorflow as tf
from .AnEn_Train import paths as anen_paths
from .data import StationData, model_paths, EVALUATION_DIR
from .evaluation import ANEN_WINDOW, SIMILARITY, load_api

OUTPUT_DIR = EVALUATION_DIR / "Embeddings"
SUMMARY = OUTPUT_DIR / "embedding_pca_summary.csv"
METHODS = ["AnEn_FS", "CA2E"]
COLORS = {"AnEn_FS": "#f47230", "CA2E": "#257de0"}
N_R2 = 20              # components of the R² curve
N_CORRELATION = 5      # components in the correlation table
N_JOINT = 2000         # archive windows per station in the joint CA2E PCA
SEED = 42

CMAP = "viridis"         # all colourings


def anen_fs_weights(data, station) -> np.ndarray:
    """Predictor weights of the forward selection in the order of data.variables."""
    path = anen_paths(station)["json"]
    if not path.exists():
        raise SystemExit(f"Station {station}: no forward selection at {path} (AnEn_Train.py)")
    selection = json.loads(path.read_text())
    return np.array([selection["weights"][v] for v in data.variables], dtype=np.float64)


def station_windows(data, api, station) -> dict:
    """
    Archive windows and common test queries of one station with the vectors of both methods.

    Returns:
        rows (features rows in which the windows end), test (True for the test queries), y (observed wind speed at the
        target time), target_index (raw rows of the target times), AnEn_FS (n, 3 · selected predictors),
        CA2E (n, d_model, L2-normalized), selected (names of the AnEn_FS predictors), weights (AnEn_FS weights,
        {variable: w})
    """
    config = api.config
    features, targets, split = data.test_split(config, station)
    offset = config.seq_len - 1                                     # embedding j <-> window ending in row j + offset
    queries = data.test_queries(split, station)
    archive_rows = np.arange(split.archive.start, split.archive.stop)[split.archive_valid] + offset
    rows = np.concatenate([archive_rows, split.first_query_row + queries])
    test = np.concatenate([np.zeros(len(archive_rows), bool), np.ones(len(queries), bool)])
    y = np.concatenate([split.y_h.numpy()[split.archive_valid], split.y_t.numpy()[queries]])

    location = data.location_index(config, station)
    embeddings = api.embed(features, verbose=False, location=location).numpy()[rows - offset]
    embeddings /= np.linalg.norm(embeddings, axis=-1, keepdims=True)

    # AnEn_FS: standard deviations of the archive rows (a2e.model.AnEn.compute_feature_statistics), window t ± 1
    x = features.numpy()
    sigma = np.maximum(np.nanstd(x[:split.last_archive_row + 1], axis=0), 1e-8)
    weights = anen_fs_weights(data, station)
    selected = np.flatnonzero(weights > 0)
    window = np.arange(-2 * ANEN_WINDOW["foresight"], 1)
    scaled = x[rows[:, None] + window[None, :]] * (weights / sigma)          # (n, 3, variables)
    anen = scaled[:, :, selected].reshape(len(rows), -1)

    return {"rows": rows, "test": test, "y": y, "target_index": rows + config.time_to_target,
            "AnEn_FS": anen, "CA2E": embeddings, "selected": [data.variables[f] for f in selected],
            "weights": dict(zip(data.variables, weights))}


def r2_test(scores, y, test, n: int) -> float:
    """R² on the test queries of a linear regression of y on the first n components, fitted on the archive."""
    regression = LinearRegression().fit(scores[~test, :n], y[~test])
    residual = y[test] - regression.predict(scores[test, :n])
    return float(1.0 - np.sum(residual ** 2) / np.sum((y[test] - y[test].mean()) ** 2))


def correlations(a, b) -> np.ndarray:
    """Pearson correlation of the columns of a (n, p) with the columns of b (n, q), shape (p, q)."""
    a = (a - a.mean(axis=0)) / a.std(axis=0)
    b = (b - b.mean(axis=0)) / b.std(axis=0)
    return a.T @ b / len(a)


def reference_variables(data, station, windows) -> pd.DataFrame:
    """Forecast variables at the target time, observed wind speed, hour of day and day of year (cos, sin)."""
    t = windows["target_index"]
    time_index = data.time_index[t]
    hour = 2 * np.pi * time_index.hour.to_numpy() / 24
    day = 2 * np.pi * (time_index.dayofyear.to_numpy() - 1) / 365.25
    table = pd.DataFrame(data.forecasts[t, data.position(station)], columns=data.variables)
    table["observed wind speed"] = windows["y"]
    table["hour cos"], table["hour sin"] = np.cos(hour), np.sin(hour)
    table["day of year cos"], table["day of year sin"] = np.cos(day), np.sin(day)
    return table


def analyse(vectors, windows, reference) -> dict:
    """PCA on the archive windows, R² curve on the test queries, correlations of the first components."""
    test, y = windows["test"], windows["y"]
    pca = PCA(svd_solver="full", random_state=SEED).fit(vectors[~test])
    scores = pca.transform(vectors)
    variance = pca.explained_variance_
    ratio = pca.explained_variance_ratio_
    n_components = len(ratio)
    r2 = [r2_test(scores, y, test, n) for n in range(1, min(N_R2, n_components) + 1)]
    n_correlation = min(N_CORRELATION, n_components)
    correlation = pd.DataFrame(correlations(scores[~test, :n_correlation], reference[~test].to_numpy()),
                               index=[f"PC{i + 1}" for i in range(n_correlation)], columns=reference.columns)
    return {
        "scores": scores, "ratio": ratio, "r2": r2, "correlation": correlation,
        "summary": {
            "dimensions": vectors.shape[1],
            "participation_ratio": float(variance.sum() ** 2 / np.sum(variance ** 2)),
            "components_90": int(np.searchsorted(np.cumsum(ratio), 0.9) + 1),
            "variance_PC1": float(ratio[0]),
            "variance_PC2": float(ratio[1]) if n_components > 1 else np.nan,
            "R2_PC1": r2[0],
            "R2_PC2": r2[1] if n_components > 1 else np.nan,
            "R2_PC5": r2[4] if n_components > 4 else np.nan,
            "R2_all": r2_test(scores, y, test, n_components),
            "abs_corr_PC1_y": float(abs(correlation.loc["PC1", "observed wind speed"])),
            "abs_corr_PC2_y": float(abs(correlation.loc["PC2", "observed wind speed"])) if n_components > 1 else np.nan,
        },
    }


def plot_projection(station, name, windows, results, data):
    """PC1/PC2 of the archive windows of both methods: observed wind speed, hour of day, day of year."""
    archive = ~windows["test"]
    time_index = data.time_index[windows["target_index"][archive]]
    y = windows["y"][archive]
    colourings = [("Observed wind speed (m/s)", y, CMAP, (0.0, float(np.quantile(y, 0.99)))),
                  ("Hour of day (UTC)", time_index.hour.to_numpy(), CMAP, (0, 24)),
                  ("Day of year", time_index.dayofyear.to_numpy(), CMAP, (1, 366))]
    order = np.random.default_rng(SEED).permutation(int(archive.sum()))   # no drawing order by time
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    for row, method in enumerate(METHODS):
        xy = results[method]["scores"][archive][order, :2]
        ratio = results[method]["ratio"]
        for col, (label, values, cmap, limits) in enumerate(colourings):
            ax = axes[row, col]
            mappable = ax.scatter(xy[:, 0], xy[:, 1], c=values[order], cmap=cmap, vmin=limits[0], vmax=limits[1],
                                  s=1, alpha=0.4, linewidths=0, rasterized=True)
            ax.set_xlabel(f"PC1 ({100 * ratio[0]:.0f} %)")
            ax.set_ylabel(f"PC2 ({100 * ratio[1]:.0f} %)")
            ax.set_title(f"{method}: {label.split(' (')[0].lower()}", fontsize=10)
            ax.grid(alpha=0.2, linewidth=0.5)
            if row == 1:
                fig.colorbar(mappable, ax=axes[:, col], label=label, shrink=0.6).solids.set_alpha(1)
    fig.suptitle(f"Station {station} {name}: PCA of the search spaces, {int(archive.sum())} archive windows "
                 f"(2017-2024)")
    path = OUTPUT_DIR / f"embedding_pca_{station}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_predictors(station, name, windows, results, reference, data):
    """
    PC1/PC2 of the archive windows, one figure per method, one panel per forecast variable at the target time
    (colour limits: 1st and 99th percentile).
    """
    archive = ~windows["test"]
    order = np.random.default_rng(SEED).permutation(int(archive.sum()))
    n_columns = 4
    n_rows = -(-data.n_variables // n_columns)
    paths = []
    for method in METHODS:
        xy = results[method]["scores"][archive][order, :2]
        ratio = results[method]["ratio"]
        fig, axes = plt.subplots(n_rows, n_columns, figsize=(4.2 * n_columns, 3.6 * n_rows), layout="constrained",
                                 squeeze=False)
        for ax, variable in zip(axes.flat, data.variables):
            values = reference[variable].to_numpy()[archive][order]
            low, high = np.quantile(values, [0.01, 0.99])
            mappable = ax.scatter(xy[:, 0], xy[:, 1], c=values, cmap=CMAP, vmin=low, vmax=high, s=1, alpha=0.4,
                                  linewidths=0, rasterized=True)
            colorbar = fig.colorbar(mappable, ax=ax, shrink=0.9)
            colorbar.solids.set_alpha(1)
            colorbar.set_label(data.units.get(variable, ""), fontsize=8)
            colorbar.ax.tick_params(labelsize=7)
            weight = windows["weights"][variable]
            ax.set_title(variable + (f" (AnEn_FS weight {weight:.2f})" if method == "AnEn_FS" and weight > 0 else ""),
                         fontsize=9)
            ax.set_xlabel(f"PC1 ({100 * ratio[0]:.0f} %)", fontsize=8)
            ax.set_ylabel(f"PC2 ({100 * ratio[1]:.0f} %)", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.2, linewidth=0.5)
        for ax in axes.flat[data.n_variables:]:
            ax.set_visible(False)
        fig.suptitle(f"Station {station} {name}, {method}: PC1/PC2 of {int(archive.sum())} archive windows, "
                     f"forecast variables at the target time")
        path = OUTPUT_DIR / f"embedding_pca_{station}_predictors_{method}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_components(station, name, windows, results):
    """Explained variance, R² of the observed wind speed on the test queries, correlations of the components."""
    fig = plt.figure(figsize=(15, 10), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
    ax_variance, ax_r2 = top.subplots(1, 2)
    for method in METHODS:
        ratio, r2 = results[method]["ratio"], results[method]["r2"]
        summary = results[method]["summary"]
        n = np.arange(1, len(ratio) + 1)
        ax_variance.plot(n, np.cumsum(ratio), color=COLORS[method], linewidth=2, marker="o", markersize=3,
                         label=f"{method} ({summary['dimensions']} dimensions, participation ratio "
                               f"{summary['participation_ratio']:.1f})")
        ax_r2.plot(np.arange(1, len(r2) + 1), r2, color=COLORS[method], linewidth=2, marker="o", markersize=3,
                   label=f"{method} (all components: {summary['R2_all']:.3f})")
    ax_variance.axhline(0.9, color="grey", linewidth=0.8, linestyle="--")
    ax_variance.set(xlabel="Number of components", ylabel="Cumulative explained variance", ylim=(0, 1.02),
                    title="Explained variance (archive windows)")
    ax_r2.set(xlabel="Number of components", ylabel="R²",
              title="Linear regression of the observed wind speed on the first components (test 2025)")
    for ax in (ax_variance, ax_r2):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)

    axes = bottom.subplots(1, 2, sharey=False)
    for ax, method in zip(axes, METHODS):
        correlation = results[method]["correlation"]
        mappable = ax.imshow(correlation.to_numpy(), cmap=CMAP, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(correlation.shape[1]), correlation.columns, rotation=90, fontsize=8)
        ax.set_yticks(range(correlation.shape[0]), correlation.index)
        ax.set_title(f"{method}: correlation of the components (archive windows)", fontsize=10)
    bottom.colorbar(mappable, ax=axes, label="Pearson correlation", shrink=0.8)
    fig.suptitle(f"Station {station} {name}: AnEn_FS predictors {', '.join(windows['selected'])}", fontsize=10)
    path = OUTPUT_DIR / f"embedding_pca_{station}_components.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    pd.concat({m: results[m]["correlation"] for m in METHODS}, names=["Method", "Component"]).to_csv(
        OUTPUT_DIR / f"embedding_pca_{station}_correlations.csv", float_format="%.4f")
    return path


def joint_ca2e(samples: dict):
    """
    PCA of the CA2E embeddings of all stations in one space and share of the variance between the station means.

    Args:
        samples: {station: (normalized embeddings, observed wind speed)} of random archive windows
    """
    z = np.concatenate([s[0] for s in samples.values()])
    y = np.concatenate([s[1] for s in samples.values()])
    station = np.concatenate([np.full(len(s[0]), i) for i, s in enumerate(samples.values())])
    station_wind = np.array([s[1].mean() for s in samples.values()])[station]

    def between_share(v):
        """Variance of the station means / total variance (sum over the columns of v)."""
        v = v - v.mean(axis=0)
        means = np.stack([v[station == i].mean(axis=0) for i in range(len(samples))])
        return float(np.sum(np.bincount(station)[:, None] * means ** 2) / np.sum(v ** 2))

    pca = PCA(n_components=2, random_state=SEED).fit(z)
    xy = pca.transform(z)
    shares = {"all": between_share(z), "PC1": between_share(xy[:, :1]), "PC2": between_share(xy[:, 1:2])}
    order = np.random.default_rng(SEED).permutation(len(z))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    for ax, (label, values) in zip(axes, [("Mean observed wind speed of the station (m/s)", station_wind),
                                          ("Observed wind speed (m/s)", y)]):
        mappable = ax.scatter(xy[order, 0], xy[order, 1], c=values[order], cmap=CMAP, s=1, alpha=0.4,
                              linewidths=0, vmin=float(values.min()), vmax=float(np.quantile(values, 0.99)),
                              rasterized=True)
        ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.0f} %)")
        ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.0f} %)")
        ax.grid(alpha=0.2, linewidth=0.5)
        fig.colorbar(mappable, ax=ax, label=label).solids.set_alpha(1)
    fig.suptitle(f"CA2E, {len(samples)} stations, {N_JOINT} archive windows each: variance between the station means "
                 f"{100 * shares['all']:.1f} % (PC1 {100 * shares['PC1']:.1f} %, PC2 {100 * shares['PC2']:.1f} %)")
    path = OUTPUT_DIR / "embedding_pca_CA2E_stations.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path, shares


def write_summary(rows):
    """Summary per station and method; the rows of other stations in the CSV are kept."""
    table = pd.DataFrame(rows).set_index(["station_id", "method"])
    if SUMMARY.exists():
        old = pd.read_csv(SUMMARY, dtype={"station_id": str}).set_index(["station_id", "method"])
        old = old[~old.index.get_level_values("station_id").isin(table.index.get_level_values("station_id"))]
        table = pd.concat([old, table])
    table = table.sort_index()
    table.to_csv(SUMMARY, float_format="%.5f")
    return table


def main():
    parser = argparse.ArgumentParser(description="PCA of the search spaces of AnEn_FS and CA2E.")
    parser.add_argument("stations", nargs="*", help="station IDs, default all stations of the dataset")
    parser.add_argument("--tag", default=None, help="CA2E model trained with this tag (Trained_Models/CA2E/<tag>/)")
    parser.add_argument("--plot", nargs="*", default=None, help="stations with figures, default the first station")
    args = parser.parse_args()
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    data = StationData()
    stations = data.stations_from_argv(args.stations)
    plot = stations[:1] if args.plot is None else data.stations_from_argv(args.plot)
    paths = model_paths("CA2E", f"CA2E_{SIMILARITY}", tag=args.tag)
    if not (paths["model"].exists() and paths["config"].exists()):
        raise SystemExit(f"No trained model at {paths['model']}")
    api = load_api(paths)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows, samples = [], {}
    for station in dict.fromkeys(stations + [s for s in plot if s not in stations]):
        start = time.perf_counter()
        windows = station_windows(data, api, station)
        reference = reference_variables(data, station, windows)
        results = {method: analyse(windows[method], windows, reference) for method in METHODS}
        name = data.stations.loc[station, "name"]
        if station in plot:
            plot_projection(station, name, windows, results, data)
            plot_components(station, name, windows, results)
            plot_predictors(station, name, windows, results, reference, data)
        if station in stations:
            rows += [{"station_id": station, "method": m, **results[m]["summary"]} for m in METHODS]
            archive = np.flatnonzero(~windows["test"])
            pick = np.random.default_rng(SEED + data.position(station)).choice(
                archive, size=min(N_JOINT, len(archive)), replace=False)
            samples[station] = (windows["CA2E"][pick], windows["y"][pick])
        print(f"Station {station} ({int((~windows['test']).sum())} archive windows, {int(windows['test'].sum())} "
              f"queries, {time.perf_counter() - start:.0f} s) - " + " | ".join(
                  f"{m}: PR {results[m]['summary']['participation_ratio']:.1f}, "
                  f"90 % at {results[m]['summary']['components_90']}, "
                  f"R² PC1 {results[m]['summary']['R2_PC1']:.3f}, all {results[m]['summary']['R2_all']:.3f}"
                  for m in METHODS))

    table = write_summary(rows)
    current = table.loc[table.index.get_level_values("station_id").isin(stations)]
    print(f"\nMean over {len(stations)} stations:")
    print(current.groupby(level="method").mean().T.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"Written to {SUMMARY}")
    if len(samples) > 1:
        path, shares = joint_ca2e(samples)
        print(f"CA2E over {len(samples)} stations: variance between the station means {100 * shares['all']:.1f} % "
              f"(PC1 {100 * shares['PC1']:.1f} %, PC2 {100 * shares['PC2']:.1f} %) -> {path}")


if __name__ == "__main__":
    main()
