"""
CA2E with a pooled archive: the archive windows of all stations of the model, each embedded with its own location
index and carrying its own observed value, serve as keys and values for the queries of one station (test period
2024).

Queries, archive period and scores as in ca2e_metrics.py (experiments/dwd_ifs/evaluation.py): rolling archive, each
query uses the windows of every station whose value is known at its issue time. Retrieval as in the cross-attention of
the model: logits = cosine similarity / τ, softmax over the k largest logits. The own archive alone is scored with the
same code for comparison.

Diagnostics of each ensemble: effective sample size 1 / sum w², weight of the own station, number of stations among
the k members, and the stations with the largest mean weight.

Run from the repository root:
    uv run -m experiments.dwd_ifs.ca2e_pooled_archive --tag T6_n5_d64 00298
    uv run -m experiments.dwd_ifs.ca2e_pooled_archive --tag T6_n5_d64 00298 00704 --ks 100 500 1000

Results: printed, and dwd_ifs/evaluation/CA2E_pooled_archive.csv (rows: station, archive, k; the rows of other
stations are kept)
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import argparse
import time
import numpy as np
import pandas as pd
import tensorflow as tf
import a2e
from .scores import Ensemble, METRICS, scores, summary
from .data import StationData, model_paths, EVALUATION_DIR
from .evaluation import CSV, SIMILARITY, load_api, model_label

KS = [100, 500, 1000]
QUERY_CHUNK = 256          # queries per similarity computation (memory ~ chunk * archive windows of one station)
RESULTS = EVALUATION_DIR / "CA2E_pooled_archive.csv"


def normalize(z):
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def station_archive(data, api, station):
    """
    Normalized rolling archive keys and values of a station (embedded with its location index), the running count of its
    usable windows, its split and the normalized embeddings of its common test queries.
    """
    config = api.config
    features, targets, split = data.test_split(config, station)
    embeddings = normalize(api.embed(features, verbose=False, location=data.location_index(config, station)).numpy())
    rolling = a2e.io.rolling_archive(features, targets, config, split)
    keys = embeddings[rolling.archive][rolling.archive_valid]
    values = rolling.y_h.numpy()[rolling.archive_valid]
    queries = data.test_queries(split, station)
    return {"keys": tf.constant(keys), "values": tf.constant(values), "counts": np.cumsum(rolling.archive_valid),
            "first_archive_row": rolling.first_archive_row, "last_archive_row": rolling.last_archive_row[queries],
            "split": split, "queries": queries, "query_embeddings": embeddings[split.query][queries]}


def usable(archive, last_archive_row) -> np.ndarray:
    """Number of usable windows of `archive` for queries whose newest archive window ends in `last_archive_row`."""
    return archive["counts"][np.asarray(last_archive_row) - archive["first_archive_row"]]


def retrieve(api, queries, last_archive_row, archives, k: int):
    """
    The k largest logits (cosine similarity / τ) of every query over the usable windows of the archives (rolling
    archive: newest window of each query ends in `last_archive_row`), with their values and the archive (position in
    `archives`) of each member, sorted by the logit, shape (n_queries, k) each.
    """
    attention = api.model.cross_attention
    logits, values, source = [], [], []
    for start in range(0, len(queries), QUERY_CHUNK):
        q = tf.constant(queries[start:start + QUERY_CHUNK])
        rows = last_archive_row[start:start + QUERY_CHUNK]
        parts_logits, parts_values, parts_source = [], [], []
        for i, archive in enumerate(archives):
            scores_ = attention.scale(tf.matmul(q, archive["keys"], transpose_b=True))
            n_usable = tf.constant(usable(archive, rows)[:, None], tf.int32)
            positions = tf.range(tf.shape(scores_)[1])[None, :]
            scores_ = tf.where(positions < n_usable, scores_, tf.constant(-np.inf, scores_.dtype))
            top = tf.math.top_k(scores_, k=min(k, int(archive["keys"].shape[0])))
            parts_logits.append(top.values)
            parts_values.append(tf.gather(archive["values"], top.indices))
            parts_source.append(tf.fill(tf.shape(top.indices), i))
        best = tf.math.top_k(tf.concat(parts_logits, axis=1), k=k)
        logits.append(best.values.numpy())
        values.append(tf.gather(tf.concat(parts_values, axis=1), best.indices, batch_dims=1).numpy())
        source.append(tf.gather(tf.concat(parts_source, axis=1), best.indices, batch_dims=1).numpy())
    return np.concatenate(logits), np.concatenate(values), np.concatenate(source)


def evaluate(station, target, logits, values, source, own: int, ks, archive_name, stations):
    """Scores and diagnostics of the softmax over the first k members for each k in ks."""
    rows = []
    for k in ks:
        weights = tf.nn.softmax(tf.constant(logits[:, :k])).numpy()
        ensemble = Ensemble(tf.constant(values[:, :k]), tf.constant(weights), target["split"], target["queries"])
        means = summary(scores(ensemble, pit_seed=0))
        weight_by_source = np.zeros((len(weights), len(stations)))
        np.add.at(weight_by_source, (np.repeat(np.arange(len(weights)), k), source[:, :k].ravel()), weights.ravel())
        mean_weight = weight_by_source.mean(axis=0)
        top = np.argsort(-mean_weight)[:5]
        rows.append({
            "station_id": station, "archive": archive_name, "k": k, **means,
            "ESS": float(np.mean(1.0 / np.sum(weights ** 2, axis=1))),
            "own_weight": float(np.mean(weight_by_source[:, own])),
            "n_stations": float(np.mean([len(np.unique(s)) for s in source[:, :k]])),
            "top_stations": "; ".join(f"{stations[i]} {mean_weight[i]:.3f}" for i in top),
        })
    return rows


def write_results(rows):
    table = pd.DataFrame(rows)
    if RESULTS.exists():
        old = pd.read_csv(RESULTS, dtype={"station_id": str})
        table = pd.concat([old[~old["station_id"].isin(table["station_id"])], table])
    table = table.sort_values(["station_id", "archive", "k"])
    table.to_csv(RESULTS, index=False, float_format="%.5f")


def main():
    parser = argparse.ArgumentParser(description="CA2E with the pooled archive of all stations.")
    parser.add_argument("stations", nargs="+", help="station IDs of the queries")
    parser.add_argument("--tag", default=None, help="CA2E model trained with this tag (Trained_Models/CA2E/<tag>/)")
    parser.add_argument("--ks", type=int, nargs="+", default=KS, help=f"ensemble members, default {KS}")
    args = parser.parse_args()
    ks = sorted(args.ks)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    data = StationData()
    paths = model_paths("CA2E", f"CA2E_{SIMILARITY}", tag=args.tag)
    if not (paths["model"].exists() and paths["config"].exists()):
        raise SystemExit(f"No trained model at {paths['model']}")
    api = load_api(paths)
    stations = list(api.config.location_ids)
    unknown = [s for s in args.stations if s not in stations]
    if unknown:
        raise SystemExit(f"Not among the stations of the model: {' '.join(unknown)}")

    start = time.perf_counter()
    archives = []
    for station in stations:
        archive = station_archive(data, api, station)
        if station not in args.stations:   # queries only needed for the evaluated stations
            archive = {key: archive[key] for key in ("keys", "values", "counts", "first_archive_row")}
        archives.append(archive)
    n_keys = sum(int(a["keys"].shape[0]) for a in archives)
    print(f"Pooled archive: up to {n_keys} windows of {len(stations)} stations ({time.perf_counter() - start:.0f} s), "
          f"τ = {float(1 / api.model.cross_attention.g):.4f}")

    reference = None
    if CSV.exists():
        reference = pd.read_csv(CSV, index_col=0, header=[0, 1])
        reference.index = reference.index.astype(str).str.zfill(5)

    rows = []
    for station in args.stations:
        own = stations.index(station)
        target = archives[own]
        for archive_name, selection in [("own", [own]), ("pooled", list(range(len(stations))))]:
            start = time.perf_counter()
            logits, values, source = retrieve(api, target["query_embeddings"], target["last_archive_row"],
                                              [archives[i] for i in selection], max(ks))
            source = np.asarray(selection)[source]
            result = evaluate(station, target, logits, values, source, own, ks, archive_name, stations)
            rows += result
            for r in result:
                print(f"Station {station}, {archive_name} archive, k = {r['k']}: "
                      + ", ".join(f"{m} {r[m]:.4f}" for m in METRICS)
                      + f", ESS {r['ESS']:.0f}, own weight {r['own_weight']:.3f}, stations {r['n_stations']:.1f}"
                      + (f", top {r['top_stations']}" if archive_name == "pooled" else ""))
            print(f"  ({len(target['queries'])} queries, {time.perf_counter() - start:.0f} s)")
        if reference is not None:
            for k in ks:
                column = ("CRPS", model_label("CA2E", args.tag, k))
                if column in reference.columns and station in reference.index:
                    print(f"  ca2e_metrics {column[1]}: CRPS {reference.loc[station, column]:.4f}")
    write_results(rows)
    print(f"Written to {RESULTS}")


if __name__ == "__main__":
    main()
