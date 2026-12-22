"""
Embedding space of AnEn-FS, A2E and CA2E on the DWD/IFS dataset (inference only).

Search spaces, one vector per window:
    AnEn-FS:   the window t ± 1 of the selected predictors, each scaled by w_f / sigma_f (predictor weights of the
               forward selection, AnEn_Train.py; sigma_f: standard deviation of the time steps of the archive).
    A2E, CA2E: the L2-normalized embedding of the window, as in the cosine similarity of the cross-attention.
Archive: the rolling archive of the test period. Queries: the common test queries of 2024 (StationData.test_queries).

Results:
    PCA at PLOT_STATION (median CRPS gain of A2E over AnEn-FS): fitted on the archive windows before the test period,
        the test queries projected on PC1 and PC2, coloured by the observed wind speed at the target time.
    Analogs at all stations, N_QUERIES random test queries per station: the K most similar usable windows of each
        method (AnEn-FS: lowest dissimilarity, A2E and CA2E: highest cosine similarity), share of the analogs of A2E
        and CA2E among those of AnEn-FS, mean absolute difference between the forecast wind speed at 10 m of the
        analogs and of the query and between the observation of the analogs and the target.
    CA2E: PCA of the latent representations h of the stations, coloured by the mean observed wind speed of the station,
        and the share of the variance of the normalized embeddings between the stations (N_JOINT random archive windows
        per station before the test period).

Run from the repository root:
    uv run -m experiments.dwd_ifs.embedding_report

Results in dwd_ifs/evaluation/: Figures/embedding.pdf (and .png), embedding/analogs.csv (per station and method)
"""
import json
import types

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf

import a2e
from a2e.model.anen import _dissimilarity

from .AnEn_Train import paths as anen_paths
from .data import EVALUATION_DIR, StationData
from .evaluation import anen_split, load_api, trained_paths
from .results_report import TEXT_WIDTH_IN

FIGURES_DIR = EVALUATION_DIR / "Figures"
OUTPUT_DIR = EVALUATION_DIR / "embedding"
METHODS = ["AnEn_FS", "A2E", "CA2E"]
PLOT_STATION = "15207"     # median CRPS gain of A2E over AnEn-FS in the test period
K = 100                    # analogs per query
N_QUERIES = 2000           # random test queries per station for the analogs
N_JOINT = 600              # random archive windows per station for the variance between the stations
VMAX = 7.5                 # upper end of the colour scale in m/s


class Spaces:
    """Query and archive vectors of AnEn-FS, A2E and CA2E at one station."""

    def __init__(self):
        self.data = StationData()
        self.ca2e = load_api(trained_paths("CA2E"))

    def station(self, station: str, n_queries=None, seed=0):
        """Vectors of the test queries (all common queries or a random sample) and of the rolling archive."""
        d = self.data
        out = {}
        for m in ("A2E", "CA2E"):
            api = self.ca2e if m == "CA2E" else load_api(trained_paths("A2E", station=station))
            c = api.config
            features, targets, split = d.test_split(c, station)
            q = d.test_queries(split, station)
            location = d.location_index(c, station) if m == "CA2E" else None
            emb = api.embed(features, verbose=False, location=location).numpy()
            emb /= np.linalg.norm(emb, axis=-1, keepdims=True)
            r = a2e.io.rolling_archive(features, targets, c, split)
            valid = r.archive_valid
            rows = np.arange(r.first_archive_row, r.first_archive_row + len(valid))[valid]
            out[m] = dict(query=emb[split.query][q], archive=emb[r.archive][valid], n=r.usable_counts()[q],
                          t_archive=rows + c.time_to_target, t_query=split.target_index[q],
                          static=int(split.archive_valid.sum()))
        features, targets, split, q = anen_split(d, station)
        selection = json.loads(anen_paths(station)["json"].read_text())
        w = np.array([selection["weights"][v] for v in d.variables])
        use = np.flatnonzero(w > 0)
        x = features.numpy()
        sigma = np.maximum(np.nanstd(x[:split.last_archive_row + 1], axis=0), 1e-8)
        z = (x[:, use] * (w / sigma)[use]).astype(np.float32)
        window_config = types.SimpleNamespace(seq_len=3, foresight=1, time_to_target=2, d_vars=d.n_variables)
        r = a2e.io.rolling_archive(features, targets, window_config, split)
        valid = r.archive_valid
        rows = np.arange(r.first_archive_row, r.first_archive_row + len(valid))[valid]
        window = np.arange(-2, 1)
        query_rows = split.first_query_row + q
        out["AnEn_FS"] = dict(query=z[query_rows[:, None] + window], archive=z[rows[:, None] + window],
                              n=r.usable_counts()[q], t_archive=rows + 2, t_query=split.target_index[q],
                              static=int(split.archive_valid.sum()))
        assert all(np.array_equal(out[m]["t_query"], out["A2E"]["t_query"]) for m in METHODS)
        pick = np.arange(len(q))
        if n_queries:
            pick = np.sort(np.random.default_rng(seed).choice(len(q), min(n_queries, len(q)), replace=False))
        for m in METHODS:
            for key in ("query", "n", "t_query"):
                out[m][key] = out[m][key][pick]
        return out


def nearest(v: dict, method: str, k: int, chunk: int = 128) -> np.ndarray:
    """Positions of the k most similar usable archive windows of every query, most similar first."""
    index = []
    pos = np.arange(len(v["archive"]))
    one = tf.ones(v["archive"].shape[-1], tf.float32)
    archive = tf.constant(v["archive"]) if method == "AnEn_FS" else v["archive"].T
    for i in range(0, len(v["query"]), chunk):
        if method == "AnEn_FS":
            s = -_dissimilarity(tf.constant(v["query"][i:i + chunk]), archive, one).numpy()
        else:
            s = v["query"][i:i + chunk] @ archive
        s[pos[None] >= v["n"][i:i + chunk, None]] = -np.inf
        top = np.argpartition(-s, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(s, top, 1), axis=1, kind="stable")
        index.append(np.take_along_axis(top, order, 1))
    return np.concatenate(index)


def pca(v: dict):
    """Mean, components and explained variance ratio of the archive windows before the test period."""
    a = v["archive"][:v["static"]].reshape(v["static"], -1).astype(np.float64)
    mu = a.mean(0)
    lam, u = np.linalg.eigh(np.cov(a - mu, rowvar=False))
    lam, u = lam[::-1], u[:, ::-1]
    u = u * np.sign(u[np.abs(u).argmax(0), np.arange(u.shape[1])])
    return mu, u, lam / lam.sum()


def analogs(spaces: Spaces) -> pd.DataFrame:
    """Overlap with the analogs of AnEn-FS and differences of forecast and observation, per station and method."""
    d = spaces.data
    iw = list(d.variables).index("wind_speed_10m")
    rows = []
    for j, station in enumerate(d.station_ids):
        v = spaces.station(station, N_QUERIES, seed=j)
        forecast = d.forecasts[:, d.position(station), iw].astype(np.float64)
        observation = d.observations[:, d.position(station), 0].astype(np.float64)
        tq = v["A2E"]["t_query"]
        idx = {m: v[m]["t_archive"][nearest(v[m], m, K)] for m in METHODS}
        for m in METHODS:
            overlap = np.mean([len(np.intersect1d(a, b, assume_unique=True)) for a, b in zip(idx[m], idx["AnEn_FS"])]) / K
            rows.append(dict(station=station, method=m, overlap_AnEn_FS=overlap,
                             forecast_difference=np.abs(forecast[idx[m]] - forecast[tq][:, None]).mean(),
                             observation_difference=np.abs(observation[idx[m]] - observation[tq][:, None]).mean()))
        if j % 10 == 0:
            print(f"{j + 1}/{len(d.station_ids)} stations", flush=True)
    return pd.DataFrame(rows)


def station_vectors(spaces: Spaces):
    """PCA of the latent representations h of CA2E and the share of the embedding variance between the stations."""
    d, api = spaces.data, spaces.ca2e
    c = api.config
    ids = list(d.station_ids)
    rng = np.random.default_rng(7)
    windows, labels = [], []
    for j, station in enumerate(ids):
        features, _, split = d.test_split(c, station)
        q = d.test_queries(split, station)
        e = api.embed(features, verbose=False, location=d.location_index(c, station)).numpy()
        e /= np.linalg.norm(e, axis=-1, keepdims=True)
        a = rng.choice(np.flatnonzero(split.archive_valid), N_JOINT, replace=False)
        rng.choice(q, 150, replace=False)  # keeps the random sequence of the analysis in the paper
        windows.append(e[split.archive][a])
        labels += [j] * N_JOINT
    windows, labels = np.concatenate(windows), np.array(labels)
    centered = windows - windows.mean(0)
    between = sum((labels == k).sum() * (centered[labels == k].mean(0) ** 2).sum()
                  for k in range(len(ids))) / (centered ** 2).sum()
    h = np.asarray(api.model.encoder.embedding.get_weights()[0])[[d.location_index(c, s) for s in ids]]
    u, sv, _ = np.linalg.svd(h - h.mean(0), full_matrices=False)
    mean_wind = np.array([np.nanmean(d.observations[:, d.position(s), 0]) for s in ids])
    return dict(xy=u * sv, ratio=sv ** 2 / (sv ** 2).sum(), mean_wind=mean_wind, between=between, ids=ids)


def figure(plot: dict, h: dict):
    matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                                "axes.formatter.use_mathtext": True, "font.size": 8, "axes.unicode_minus": False,
                                "axes.linewidth": 0.5, "ytick.major.width": 0.5})
    y = plot["observation"]
    order = np.random.default_rng(0).permutation(len(y))
    panels = [("a", "AnEn-FS", plot["AnEn_FS"][0][order], plot["AnEn_FS"][1], y[order], 0.7),
              ("b", "A2E", plot["A2E"][0][order], plot["A2E"][1], y[order], 0.7),
              ("c", "CA2E", plot["CA2E"][0][order], plot["CA2E"][1], y[order], 0.7),
              ("d", r"$\mathbf{h}$ of CA2E", h["xy"], h["ratio"], h["mean_wind"], 11)]
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH_IN, 2.05))
    fig.subplots_adjust(left=0.04, right=0.995, top=0.95, bottom=0.27, wspace=0.17)
    for ax, (letter, title, xy, share, color, size) in zip(axes.flat, panels):
        points = ax.scatter(xy[:, 0], xy[:, 1], c=color, s=size, linewidths=0.3 if size > 5 else 0,
                            edgecolors="white" if size > 5 else "none", cmap="viridis", vmin=0, vmax=VMAX,
                            rasterized=size < 5)
        center, half = (xy.max(0) + xy.min(0)) / 2, 0.55 * (xy.max(0) - xy.min(0)).max()
        ax.set(xlim=(center[0] - half, center[0] + half), ylim=(center[1] - half, center[1] + half), box_aspect=1,
               xticks=[], yticks=[])
        ax.set_title(rf"$\mathbf{{({letter})}}$ {title}", loc="left", fontsize=8)
        ax.set_xlabel(f"PC1 ({100 * share[0]:.0f} %)", fontsize=7, labelpad=2)
        ax.set_ylabel(f"PC2 ({100 * share[1]:.0f} %)", fontsize=7, labelpad=2)
        ax.spines[["top", "right"]].set_visible(False)
    bar = fig.colorbar(points, cax=fig.add_axes([0.27, 0.165, 0.5, 0.035]), extend="max", orientation="horizontal")
    bar.set_label("Observed wind speed in m/s, in (d) mean of the station", fontsize=7, labelpad=1)
    bar.ax.tick_params(labelsize=7, length=2, pad=2)
    bar.outline.set_linewidth(0.5)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"embedding.{suffix}", dpi=400)
    print(f"Written: {FIGURES_DIR / 'embedding'}.pdf")


def main():
    spaces = Spaces()
    d = spaces.data

    v = spaces.station(PLOT_STATION)
    plot = {"observation": d.observations[v["A2E"]["t_query"], d.position(PLOT_STATION), 0]}
    for m in METHODS:
        mu, u, ratio = pca(v[m])
        plot[m] = ((v[m]["query"].reshape(len(v[m]["query"]), -1) - mu) @ u[:, :2], ratio[:2])
        print(f"{m} at {PLOT_STATION}: PC1 + PC2 explain {100 * ratio[:2].sum():.0f} % of the variance")

    h = station_vectors(spaces)
    print(f"CA2E: {100 * h['between']:.1f} % of the variance of the embeddings between the stations")
    far = np.argsort(-np.abs(h["xy"][:, 0] - np.median(h["xy"][:, 0])))[:5]
    print("h farthest from the median on PC1 (station, name, mean observed wind speed):",
          [(h["ids"][i], d.stations.loc[h["ids"][i], "name"], round(float(h["mean_wind"][i]), 2)) for i in far])
    figure(plot, h)

    table = analogs(spaces)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "analogs.csv", index=False)
    print(table.groupby("method")[["overlap_AnEn_FS", "forecast_difference", "observation_difference"]].mean()
          .round(3).loc[METHODS].to_string())
    wide = table.pivot(index="station", columns="method")
    for m in ("A2E", "CA2E"):
        both = ((wide["forecast_difference"][m] > wide["forecast_difference"]["AnEn_FS"])
                & (wide["observation_difference"][m] < wide["observation_difference"]["AnEn_FS"])).sum()
        print(f"{m}: larger forecast difference and smaller observation difference than AnEn-FS at {both} of "
              f"{len(wide)} stations")
    print(f"Results in {OUTPUT_DIR / 'analogs.csv'}")


if __name__ == "__main__":
    main()
