"""
Location embedding of CA2E in the embedding space (DWD/IFS dataset).

CA2E conditions every gated convolution of the encoder on a learned location vector (Encoder.loc_embedding,
max_locations x d_model). Its effect on the embeddings is measured with the same input windows for every location:
N_WINDOWS random archive windows (target times 2017 to 2024) per station, pooled over all stations, each encoded with
every location index of the model and L2-normalized as in the cosine similarity.

    location share:   share of the variance of these embeddings that comes from the location index at a fixed input
                      window, sum_{s,i} |z_s(x_i) - mean_s z_s(x_i)|² / sum_{s,i} |z_s(x_i) - mean z|²
    location offset:  mean over the windows of z_s(x_i) - mean_s z_s(x_i) per location s, PCA over the stations
    offset size:      mean over the windows of |z_s(x_i) - mean_s z_s(x_i)| per location s
    learned vectors:  PCA of the rows of the location embedding table

Station attributes for the colouring: latitude, height, mean observed wind speed and the ratio of the mean observed to
the mean IFS wind speed (wind_speed_10m), both over the hours 2017 to 2024 with both values.

Run from the repository root:
    uv run -m experiments.dwd_ifs.ca2e_locations --tag T6_n5_d64
    uv run -m experiments.dwd_ifs.ca2e_locations --tag T6_n5_d64 --windows 500

Results in dwd_ifs/evaluation/Embeddings/:
    embedding_pca_CA2E_locations.png          PCA of the location offsets and of the learned vectors
    embedding_pca_CA2E_locations_space.png    location variants of example windows in the PCA of the embeddings, map
                                              of the first two components of the location offsets
    embedding_pca_CA2E_locations.csv          station attributes, components, offset size
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import tensorflow as tf
import a2e
from .data import StationData, model_paths
from .evaluation import SIMILARITY, load_api
from .embedding_pca import CMAP, OUTPUT_DIR, SEED

N_WINDOWS = 200        # archive windows per station
N_EXAMPLES = 10        # windows whose location variants are shown in the PCA of the embeddings
BATCH = 4096           # windows per encoder call
ATTRIBUTES = {"lat": "Latitude (°N)", "height": "Station height (m)",
              "mean_observed": "Mean observed wind speed (m/s)", "ratio_observed_ifs": "Observed / IFS wind speed"}


def normalize(z):
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def station_attributes(data, stations) -> pd.DataFrame:
    """Latitude, longitude, height, mean observed wind speed and observed / IFS ratio before the test period."""
    end = data.time_index.get_loc(data.test_start)
    positions = [data.position(s) for s in stations]
    observed = data.observations[:end, positions, 0]
    ifs = data.forecasts[:end, positions, data.variables.index("wind_speed_10m")]
    both = np.isfinite(observed) & np.isfinite(ifs)
    table = data.stations.loc[stations, ["name", "lat", "lon", "height"]].copy()
    table["mean_observed"] = np.nanmean(np.where(both, observed, np.nan), axis=0)
    table["ratio_observed_ifs"] = table["mean_observed"] / np.nanmean(np.where(both, ifs, np.nan), axis=0)
    return table


def sample_windows(data, config, n_windows: int):
    """
    Input windows (window_length rows up to the last row of the window) of n_windows random usable archive windows per
    station of the model, the station (location index) of each window, and the windows of the first station with their
    rows for the check against Api.embed.
    """
    length = a2e.io.window_length(config)
    offset = config.seq_len - 1                                 # embedding j <-> window ending in row j + offset
    windows, station_index, check = [], [], None
    for i, station in enumerate(config.location_ids):
        features, _, split = data.test_split(config, station)
        rows = np.arange(split.archive.start, split.archive.stop)[split.archive_valid] + offset
        rows = np.sort(np.random.default_rng(SEED + i).choice(rows, size=n_windows, replace=False))
        x = features.numpy()
        windows.append(x[rows[:, None] + np.arange(-length + 1, 1)[None, :]])
        station_index.append(np.full(n_windows, i))
        if i == 0:
            check = (features, rows - offset)
    return np.concatenate(windows), np.concatenate(station_index), check


def encode(api, windows, location: int) -> np.ndarray:
    """
    L2-normalized embeddings (n, d_model) of input windows (n, window_length, d_vars) with one location index:
    normalization of Api.embed, encoder output at the last time step.
    """
    mean = np.asarray(api.config.forecast_normalizer_mean, np.float32).reshape(-1)
    std = np.maximum(np.sqrt(np.asarray(api.config.forecast_normalizer_variance, np.float32).reshape(-1)), 1e-7)
    x = ((windows - mean) / std).astype(np.float32)
    z = []
    for start in range(0, len(x), BATCH):
        chunk = tf.constant(x[start:start + BATCH])
        loc = tf.fill([chunk.shape[0]], tf.constant(location, tf.int32))
        z.append(api.model.encoder(chunk, loc=loc)[:, -1].numpy())
    return normalize(np.concatenate(z))


def check_encoding(api, windows, check):
    """The window encoding agrees with Api.embed of the whole series (first station, location index 0)."""
    features, index = check
    expected = normalize(api.embed(features, verbose=False, location=0).numpy()[index])
    difference = np.max(np.abs(encode(api, windows, 0) - expected))
    if difference > 1e-4:
        raise SystemExit(f"Window encoding differs from Api.embed by {difference:.2e}")
    return difference


def scatter_panel(fig, ax, xy, values, label, ratio=None, size=40):
    mappable = ax.scatter(xy[:, 0], xy[:, 1], c=values, cmap=CMAP, s=size, edgecolors="white", linewidths=0.5)
    fig.colorbar(mappable, ax=ax, label=label, shrink=0.9)
    if ratio is not None:
        ax.set_xlabel(f"PC1 ({100 * ratio[0]:.0f} %)")
        ax.set_ylabel(f"PC2 ({100 * ratio[1]:.0f} %)")
    ax.grid(alpha=0.2, linewidth=0.5)


def main():
    parser = argparse.ArgumentParser(description="Location embedding of CA2E in the embedding space.")
    parser.add_argument("--tag", default=None, help="CA2E model trained with this tag (Trained_Models/CA2E/<tag>/)")
    parser.add_argument("--windows", type=int, default=N_WINDOWS, help=f"windows per station, default {N_WINDOWS}")
    args = parser.parse_args()

    data = StationData()
    paths = model_paths("CA2E", f"CA2E_{SIMILARITY}", tag=args.tag)
    if not (paths["model"].exists() and paths["config"].exists()):
        raise SystemExit(f"No trained model at {paths['model']}")
    api = load_api(paths)
    stations = list(api.config.location_ids)
    attributes = station_attributes(data, stations)

    windows, station_index, check = sample_windows(data, api.config, args.windows)
    difference = check_encoding(api, windows[station_index == 0], check)
    print(f"{len(stations)} locations, {len(windows)} windows; window encoding vs Api.embed: max |Δ| {difference:.1e}")

    z = np.stack([encode(api, windows, s) for s in range(len(stations))])      # (locations, windows, d_model)
    per_window = z.mean(axis=0)
    deviation = z - per_window
    share = float(np.sum(deviation ** 2) / np.sum((z - z.mean(axis=(0, 1))) ** 2))
    offsets = deviation.mean(axis=1)
    offset_pca = PCA(n_components=2, random_state=SEED).fit(offsets)
    learned = api.model.encoder.embedding.embeddings.numpy()
    learned_pca = PCA(n_components=2, random_state=SEED).fit(learned)

    table = attributes.copy()
    table[["offset_PC1", "offset_PC2"]] = offset_pca.transform(offsets)
    table[["learned_PC1", "learned_PC2"]] = learned_pca.transform(learned)
    table["offset_size"] = np.linalg.norm(deviation, axis=-1).mean(axis=1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "embedding_pca_CA2E_locations.csv", float_format="%.5f")

    print(f"Location share of the embedding variance at fixed input windows: {100 * share:.2f} %")
    print(f"Mean size of the location deviation |z_s(x) - mean_s z_s(x)|: {table['offset_size'].mean():.4f} "
          f"(unit vectors)")
    components = ["offset_PC1", "offset_PC2", "learned_PC1", "learned_PC2", "offset_size"]
    print("Pearson correlation with the station attributes:")
    print(table[components + list(ATTRIBUTES)].corr().loc[components, list(ATTRIBUTES)]
          .to_string(float_format=lambda v: f"{v:.2f}"))

    # Figure 1: PCA of the location offsets and of the learned vectors, coloured by the station attributes
    fig, axes = plt.subplots(2, len(ATTRIBUTES), figsize=(4.3 * len(ATTRIBUTES), 8), layout="constrained")
    rows = [("Location offsets (same input windows)", table[["offset_PC1", "offset_PC2"]].to_numpy(),
             offset_pca.explained_variance_ratio_),
            ("Learned location vectors", table[["learned_PC1", "learned_PC2"]].to_numpy(),
             learned_pca.explained_variance_ratio_)]
    for row, (title, xy, ratio) in enumerate(rows):
        for col, (column, label) in enumerate(ATTRIBUTES.items()):
            ax = axes[row, col]
            scatter_panel(fig, ax, xy, table[column].to_numpy(), label, ratio)
            ax.set_title(title, fontsize=10)
    fig.suptitle(f"CA2E, {len(stations)} stations: PCA of the location embedding "
                 f"(location share of the embedding variance at fixed input {100 * share:.1f} %)")
    path = OUTPUT_DIR / "embedding_pca_CA2E_locations.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")

    # Figure 2: location variants of example windows in the PCA of the embeddings, map of the offset components
    own = z[station_index, np.arange(len(windows))]
    space = PCA(n_components=2, random_state=SEED).fit(own)
    background = space.transform(own)
    examples = np.random.default_rng(SEED).choice(len(windows), size=N_EXAMPLES, replace=False)
    ratio = table["ratio_observed_ifs"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), layout="constrained")
    ax = axes[0]
    ax.scatter(background[:, 0], background[:, 1], color="0.75", s=1, alpha=0.3, linewidths=0, rasterized=True)
    for i in examples:
        xy = space.transform(z[:, i])
        mappable = ax.scatter(xy[:, 0], xy[:, 1], c=ratio, cmap=CMAP, vmin=ratio.min(), vmax=ratio.max(), s=10,
                              linewidths=0)
        own_xy = background[i]
        ax.scatter(own_xy[0], own_xy[1], marker="x", color="black", s=40, linewidths=1.2)
    fig.colorbar(mappable, ax=ax, label=ATTRIBUTES["ratio_observed_ifs"] + " of the location index", shrink=0.9)
    ax.set_xlabel(f"PC1 ({100 * space.explained_variance_ratio_[0]:.0f} %)")
    ax.set_ylabel(f"PC2 ({100 * space.explained_variance_ratio_[1]:.0f} %)")
    ax.set_title(f"{N_EXAMPLES} windows, each encoded with all {len(stations)} location indices\n"
                 f"(grey: all windows with their own location, x: own location)", fontsize=10)
    ax.grid(alpha=0.2, linewidth=0.5)
    for ax, component in zip(axes[1:], ["offset_PC1", "offset_PC2"]):
        mappable = ax.scatter(table["lon"], table["lat"], c=table[component], cmap=CMAP, s=60, edgecolors="black",
                              linewidths=0.4)
        fig.colorbar(mappable, ax=ax, label=f"Location offset {component.split('_')[1]}", shrink=0.9)
        ax.set_aspect(1 / np.cos(np.deg2rad(table["lat"].mean())))
        ax.set(xlabel="Longitude (°E)", ylabel="Latitude (°N)",
               title=f"Location offset {component.split('_')[1]} at the station positions")
        ax.grid(alpha=0.2, linewidth=0.5)
    path = OUTPUT_DIR / "embedding_pca_CA2E_locations_space.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
