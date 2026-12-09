"""
Evaluation on the test period (2025) of the DWD/IFS dataset, shared by a2e_metrics.py, ca2e_metrics.py,
anen_metrics.py, anen_fs_metrics.py, baselines_metrics.py and deepanalog_metrics.py.

Queries: target times from 2025-01-01 00:00 to 2025-12-31 22:00 with an observed target (StationData.test_queries),
the same for all models. Archive: all earlier windows whose value is known at the issue time of the first query,
without windows with missing observations (a2e.io.evaluation_split).
Rolling archive (option --rolling, models <model>_rolling): each query uses all windows whose value is known at its
own issue time, i.e. the static archive and the windows of 2025 before it (a2e.io.rolling_archive; key mask for A2E
and CA2E, mask of the historical windows for AnEn). The first query has the static archive. AnEn keeps the predictor
standard deviations of the static archive.
A2E, CA2E: softmax-weighted top-k of the attention weights, k = 100 (option --k). The model of a folder is found with
any similarity metric (cosine similarity, scaled dot product). CA2E embeds with the location
index of the station in the model (StationData.location_index). Models trained with a tag (option --tag) are written
as model A2E_<tag> (CA2E_<tag>), with k other than 100 as A2E[_<tag>]_k<k>.
AnEn: dissimilarity of Delle Monache et al. (2013) over the forecast variables of the dataset in the window t ± 1
(x_{t-1}, x_t, x_{t+1}), predictor weights 1, standard deviations of the archive, k = 100 analogs with equal weights.
Same queries and same archive end as A2E; windows with a missing value are not selected as analogs.
AnEn_FS: AnEn with the predictor weights and k of the forward selection on the validation period (AnEn_Train.py).
Reference forecasts (baselines_metrics.py):
    IFS:          the forecast wind_speed_10m at the target time t, one member
    Persistence:  the most recent observation at the issue time t - 2, one member
    PeEn:         the k most recent observations at or before t - 2, equal weights
Persistence and PeEn skip missing hours. The CRPS of a one-member forecast is the absolute error, the SCRPS is not
defined for it (NaN).
Scores: bias, RMSE of the ensemble mean, CRPS, SCRPS (m/s); per sample also the randomized PIT.

Results:
    dwd_ifs/evaluation/metrics_evaluation.csv (rows: stations, columns: Metric, Model)
    dwd_ifs/evaluation/<model>/per_sample/<model>_<station>.npz
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from types import SimpleNamespace
import numpy as np
import pandas as pd
import tensorflow as tf
import a2e
from ..evaluation.common import K, METRICS, Ensemble, scores, summary
from .data import StationData, model_paths, EVALUATION_DIR, EVALUATION_WINDOW

SIMILARITY = "cosine_similarity"
CSV = EVALUATION_DIR / "metrics_evaluation.csv"

# AnEn window t ± 1 with the index convention of a2e.io.build_features (seq_len 3 = 2 * temporal_window + 1)
ANEN_WINDOW = dict(seq_len=3, foresight=1, time_to_target=2)
ANEN_CHUNK_SIZE = 256  # query windows per dissimilarity computation (memory), does not change the result


def load_api(paths) -> a2e.io.Api:
    api = a2e.io.Api(a2e.io.ModelConfig.load_from_json(paths["config"]))
    api.model = tf.keras.models.load_model(paths["model"], compile=False)  # inference only
    return api


def model_ensemble(api, data, station, k: int = K, rolling: bool = False) -> Ensemble:
    """Ensembles of the common test queries; `rolling`: archive up to the issue time of each query."""
    config = api.config
    features, targets, split = data.test_split(config, station)
    queries = data.test_queries(split, station)
    location = data.location_index(config, station) if config.model_type == "CA2E" else None
    embeddings = api.embed(features, verbose=False, location=location)
    query = tf.gather(embeddings[split.query], queries)
    archive_split, n_usable = split, None
    if rolling:
        archive_split = a2e.io.rolling_archive(features, targets, config, split)
        n_usable = archive_split.usable_counts()[queries]
    archive = tf.boolean_mask(embeddings[archive_split.archive], archive_split.archive_valid)
    y_h = tf.boolean_mask(archive_split.y_h, archive_split.archive_valid)
    values, weights = api.retrieve(query, archive, y_h, k=k, n_usable=n_usable)
    return Ensemble(values, weights, split, queries)


def member_ensemble(members, split, queries) -> Ensemble:
    """Ensemble with equally weighted members, shape (n_queries, k), at the queries of `split`."""
    values = tf.constant(np.asarray(members), tf.float32)
    return Ensemble(values, tf.ones_like(values) / values.shape[-1], split, queries)


def anen_test_split(data, station):
    """Features, targets and evaluation split of the AnEn window, and the common test queries in the split."""
    settings = SimpleNamespace(**ANEN_WINDOW, d_vars=data.n_variables)
    features, targets, split = data.test_split(settings, station)
    return features, targets, split, data.test_queries(split, station)


def anen_ensemble(data, station, weights=None, k: int = K, rolling: bool = False) -> Ensemble:
    """
    AnEn ensembles of the common test queries.

    Args:
        weights: Predictor weights in the order of data.variables (AnEn_Train.py), default 1 for every predictor.
        k: Number of analogs.
        rolling: Archive up to the issue time of each query (a2e.io.anen_inputs).
    """
    features, targets, split, queries = anen_test_split(data, station)
    window = ANEN_WINDOW["foresight"]
    inputs = a2e.io.anen_inputs(features, targets, split, temporal_window=window, rolling=rolling)
    model = a2e.model.AnEn(n_analogs=k, temporal_window=window, chunk_size=ANEN_CHUNK_SIZE)
    model.build(tuple(x.shape for x in inputs))
    if weights is not None:
        model.feature_weights.assign(np.asarray(weights, dtype=np.float32))
    return member_ensemble(tf.gather(model(inputs), queries), split, queries)


def ifs_ensemble(data, station, ensemble) -> Ensemble:
    """Raw forecast wind_speed_10m at the target times of `ensemble` as a one-member ensemble."""
    x = data.forecasts[ensemble.target_index, data.position(station), data.variables.index("wind_speed_10m")]
    return member_ensemble(x[:, None], ensemble.split, ensemble.queries)


def recent_observations(data, station, target_index, k: int) -> np.ndarray:
    """
    The k most recent observed values at or before the issue time t - time_to_target of each target time t (raw rows
    `target_index`), newest first, shape (n, k). Missing hours are skipped.
    """
    y = data.observations[:, data.position(station), 0]
    observed = np.flatnonzero(np.isfinite(y))
    issue = np.asarray(target_index) - EVALUATION_WINDOW.time_to_target
    n_before = np.searchsorted(observed, issue, side="right")  # observed hours at or before the issue time
    if np.any(n_before < k):
        raise ValueError(f"Station {station}: fewer than {k} observations before a target time.")
    return y[observed[n_before[:, None] - 1 - np.arange(k)]]


def save_per_sample(model, station, data, ensemble, sample_scores):
    path = EVALUATION_DIR / model / "per_sample" / f"{model}_{station}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    time = data.time_index[ensemble.target_index].tz_localize(None).values.astype("datetime64[s]")
    np.savez(path, time=time, **sample_scores)


def score(model, station, data, ensemble) -> dict:
    """Per-sample scores (saved) and station means of `ensemble`; SCRPS NaN for a one-member ensemble."""
    sample_scores = scores(ensemble, pit_seed=data.position(station))
    if ensemble.values.shape[-1] == 1:
        sample_scores["scrps"] = np.full_like(sample_scores["scrps"], np.nan)
    save_per_sample(model, station, data, ensemble, sample_scores)
    return summary(sample_scores)


def write_metrics(results):
    """Station means into CSV, columns (Metric, Model); the values of other stations and models are kept."""
    table = pd.DataFrame({(metric, model): {s: r[metric] for s, r in by_station.items()}
                          for model, by_station in results.items() for metric in METRICS})
    table.columns = pd.MultiIndex.from_tuples(table.columns, names=["Metric", "Model"])
    if CSV.exists():
        old = pd.read_csv(CSV, index_col=0, header=[0, 1])
        old.index = old.index.astype(str).str.zfill(5)  # station IDs with leading zeros
        old.columns = old.columns.set_names(["Metric", "Model"])
        table = table.combine_first(old)
    table = table[sorted(table.columns, key=lambda c: (METRICS.index(c[0]), c[1]))].sort_index()
    table.index.name = "station_id"
    CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(CSV)
    return table


def report(results):
    """Writes the station means of `results` ({model: {station: means}}) and prints the mean over the stations."""
    results = {model: r for model, r in results.items() if r}
    if not results:
        return
    table = write_metrics(results)
    print()
    for model, by_station in results.items():
        means = table.loc[sorted(by_station)].mean()
        print(f"{model}, mean over {len(by_station)} stations: "
              + ", ".join(f"{m}: {means[(m, model)]:.4f}" for m in METRICS))
    print(f"Written to {CSV}")


def trained_paths(model_type: str, tag=None, station=None):
    """
    Paths of the trained model in Trained_Models/<model type>[/<tag>][/<station>]: the file
    <model type>_<similarity metric>[_<station>].keras with its config, whatever the similarity metric of the model.
    None if the folder holds no such model; stops if it holds models of several similarity metrics.
    """
    directory = model_paths(model_type, model_type, station, tag)["directory"]
    end = f"_{station}_config.json" if station else "_config.json"
    names = sorted(p.name[:-len("_config.json")] for p in directory.glob(f"{model_type}_*{end}"))
    names = [n for n in names if (directory / f"{n}.keras").exists()]
    if len(names) > 1:
        raise SystemExit(f"{directory} holds several models ({', '.join(names)}): train them with different tags.")
    return model_paths(model_type, names[0], station, tag) if names else None


def model_label(model_type: str, tag=None, k: int = K, rolling: bool = False) -> str:
    """
    Model name in the metric CSV and the per-sample folder: A2E, A2E_<tag>, A2E_<tag>_k<k> (k other than K), with
    the suffix _rolling for the rolling archive.
    """
    return (model_type + (f"_{tag.replace('/', '_')}" if tag else "") + (f"_k{k}" if k != K else "")
            + ("_rolling" if rolling else ""))


def evaluate(model_type: str, argv=None, tag=None, k: int = K, rolling: bool = False):
    """
    Scores of `model_type` (A2E: model per station, CA2E: one model) and of the raw IFS forecast.

    Args:
        argv: station IDs (default: the command line, all stations if empty)
        tag: models in Trained_Models/<model type>/<tag>/ (A2E_Train.py --tag)
        k: ensemble members (softmax top-k)
        rolling: archive up to the issue time of each query (module docstring)
    """
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)   # GPU memory as needed (other runs on the GPU)
    data = StationData()
    label = model_label(model_type, tag, k, rolling)
    results = {label: {}, "IFS": {}}
    api = None
    if model_type == "CA2E":
        paths = trained_paths(model_type, tag)
        if paths is None:
            raise SystemExit(f"No trained model in {model_paths(model_type, model_type, tag=tag)['directory']}")
        api = load_api(paths)

    for station in data.stations_from_argv(argv):
        if model_type == "A2E":
            paths = trained_paths(model_type, tag, station)
            if paths is None:
                print(f"Station {station}: no trained model in "
                      f"{model_paths(model_type, model_type, station, tag)['directory']}, skipped")
                continue
            api = load_api(paths)
        elif station not in api.config.location_ids:
            print(f"Station {station}: not among the stations of the CA2E model, skipped")
            continue

        ensemble = model_ensemble(api, data, station, k, rolling)
        results[label][station] = score(label, station, data, ensemble)
        if "wind_speed_10m" in data.variables:
            results["IFS"][station] = score("IFS", station, data, ifs_ensemble(data, station, ensemble))

        print(f"Station {station} ({len(ensemble.queries)} queries) - "
              + ", ".join(f"{m}: {results[label][station][m]:.4f}" for m in METRICS)
              + (f" | IFS CRPS: {results['IFS'][station]['CRPS']:.4f}" if station in results["IFS"] else ""))

    report(results)


def main(model_type: str):
    """Command line of a2e_metrics.py and ca2e_metrics.py: station IDs, --tag, --k, --rolling."""
    import argparse
    parser = argparse.ArgumentParser(description=f"Evaluation of {model_type} on the test period.")
    parser.add_argument("stations", nargs="*", help="station IDs, default all stations")
    parser.add_argument("--tag", default=None, help="models trained with this tag (Trained_Models/<model>/<tag>/)")
    parser.add_argument("--k", type=int, default=K, help=f"ensemble members (softmax top-k), default {K}")
    parser.add_argument("--rolling", action="store_true",
                        help="archive up to the issue time of each query (model <model>_rolling)")
    args = parser.parse_args()
    evaluate(model_type, args.stations, tag=args.tag, k=args.k, rolling=args.rolling)
