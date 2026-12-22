"""
Evaluation on the test period (2024) of the DWD/IFS dataset, shared by a2e_metrics.py, ca2e_metrics.py,
sa2e_metrics.py, anen_metrics.py, anen_fs_metrics.py, baselines_metrics.py and deepanalog_metrics.py.

Queries: target times from 2024-01-01 00:00 to 2024-12-31 22:00 with an observed target (StationData.test_queries),
the same for all models.
Archive (rolling): each query uses all earlier windows whose value is known at its own issue time, without windows
with missing values, i.e. the windows before the test period and the windows of the test period before the query
(a2e.io.evaluation_split, a2e.io.rolling_archive; key mask for A2E, CA2E and SA2E, mask of the historical windows
for AnEn, nearest neighbours among the usable windows for Deep Analog). The archive of the first query ends at its
issue time.
AnEn uses the predictor standard deviations of the windows before the first query.
A2E, CA2E, SA2E: softmax over the whole usable archive of each query, without top-k (--k all, the default), or
softmax-weighted top-k of the attention weights (--k <number>; --k station: k selected per station on the validation
period; --k global: one k for all stations selected on the validation period, see below).
The model of a folder is found with
any similarity metric (cosine similarity, scaled dot product). CA2E embeds with the location
index of the station in the model (StationData.location_index), SA2E embeds the forecasts of the stations of its
config.location_ids (StationData.inputs). Models trained with a tag (option --tag) are written
as model A2E_<tag> (CA2E_<tag>). The label always names k: A2E[_<tag>]_kall (--k all), A2E[_<tag>]_k<k>,
A2E[_<tag>]_kstation (--k station), A2E[_<tag>]_kglobal (--k global).
Sensitivity to k (--k curve; A2E, CA2E, SA2E, with --uniform also for the uniform top-k): validation CRPS of every
station for each k of CURVE_K_GRID and for all usable windows, from the ensemble over the whole usable archive
(k_curve); no test evaluation. Written to dwd_ifs/evaluation/k_selection/<model>_kcurve.csv (column k: the k of
CURVE_K_GRID with the lowest CRPS).
Uniform top-k (option --uniform, label A2E[_<tag>]_uniform[_k<k>|_kstation|_kglobal]): the k members with the highest
logits with equal weights 1/k; with --k station and --k global, k is selected for these ensembles. Not with --k all or
--ess-match.
ESS matching (option --ess-match, label suffix _ess; A2E, CA2E, SA2E with a pairwise similarity): the logits of each
query are multiplied by a factor c so that the ESS of its softmax over all usable archive windows equals the ESS of
the softmax with the learned temperature over its newest TRAINING_WINDOW usable windows, the archive length of the
training (lookback − seq_len + 1 windows). c is found by bisection on ln c in ESS_MATCH_RANGE; the ranking of the
members does not change, top-k and k selection apply to the rescaled logits.
k selected on the validation period (--k station; A2E, CA2E, SA2E, Deep Analog): for each station the k of GLOBAL_K_GRID
(the k candidates of AnEn_FS, AnEn_Train.py, extended to 2000) with the lowest mean CRPS on the validation period 2023,
evaluated like the test (StationData.validation_split: queries 2023-01-01 00:00 to 2023-12-31 22:00, common queries,
rolling archive, rows of the test period not read). The ensemble of k members is the top-k ensemble (A2E, CA2E:
softmax over the top-k logits, with --uniform equal weights; Deep Analog: k nearest neighbours, equal weights).
Selected k and validation CRPS per k: dwd_ifs/evaluation/k_selection/<model>.csv.
k selected globally (--k global; A2E, CA2E, SA2E, Deep Analog, AnEn and AnEn_FS with their own scripts): the validation
CRPS of every station with a model for each k of GLOBAL_K_GRID (K_GRID extended to 2000), evaluated like --k station;
the k with the lowest mean over these stations is used at every station (select_global_k). The validation CRPS per
station and k are kept in dwd_ifs/evaluation/k_selection/<model>.csv (column k: the global k); stations with all k
of GLOBAL_K_GRID there are not evaluated again.
AnEn: dissimilarity of Delle Monache et al. (2013) over the forecast variables of the dataset in the window t ± 1
(x_{t-1}, x_t, x_{t+1}), predictor weights 1, standard deviations of the archive, k = ANEN_K = 50 analogs with equal
weights at every station: the k of GLOBAL_K_GRID with the lowest mean CRPS over all stations on the validation period 2023
(anen_metrics.py --select-k). Same queries and same archive end as A2E; windows with a missing value are not selected
as analogs.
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
    dwd_ifs/evaluation/k_selection/<model>.csv (k selected on the validation period)
"""
import fcntl
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from types import SimpleNamespace
import numpy as np
import pandas as pd
import tensorflow as tf
import a2e
from .scores import K, METRICS, SCORE_CHUNK, Ensemble, scores, summary
from a2e.layer.cross_attention import PAIRWISE_SIMILARITY
from .data import StationData, model_paths, EVALUATION_DIR, EVALUATION_WINDOW

SIMILARITY = "cosine_similarity"
CSV = EVALUATION_DIR / "metrics_evaluation.csv"

# AnEn window t ± 1 with the index convention of a2e.io.build_features (seq_len 3 = 2 * temporal_window + 1)
ANEN_WINDOW = dict(seq_len=3, foresight=1, time_to_target=2)
ANEN_CHUNK_SIZE = 256  # query windows per dissimilarity computation (memory), does not change the result
K_ALL = 0              # k of A2E and CA2E for "--k all": no top-k, softmax over the whole usable archive
K_STATION = -1         # k of "--k station": selected per station from GLOBAL_K_GRID on the validation period
K_GLOBAL = -2          # k of "--k global": one k for all stations from GLOBAL_K_GRID, selected on the validation period
K_CURVE = -3           # "--k curve": validation CRPS for each k of CURVE_K_GRID and the whole archive, no test
K_GRID = [10, 20, 30, 50, 75, 100, 150, 200, 300, 400]   # k candidates of the forward selection (AnEn_Train.py)
# k candidates of the selection per station (--k station) and of the global selection (--k global), the same for every
# method (AnEn, AnEn_FS, Deep Analog, A2E, CA2E, SA2E): K_GRID and larger k, so that the optimum of the softmax-weighted
# ensembles and of Deep Analog does not lie at the edge
GLOBAL_K_GRID = K_GRID + [500, 750, 1000, 1500, 2000]
# k of the sensitivity curve (--k curve): GLOBAL_K_GRID and larger k up to about the usable archive of the validation
# period (2017-2022, about 52 000 windows); k beyond the usable windows of a query: all its usable windows
CURVE_K_GRID = GLOBAL_K_GRID + [3000, 5000, 10000, 20000, 50000]
K_SELECTION_DIR = EVALUATION_DIR / "k_selection"
ESS_MATCH_RANGE = (0.05, 50.0)   # search interval of the factor c on the logits (--ess-match)
ESS_MATCH_STEPS = 30             # bisection steps on ln c: precision ln(1000) / 2^30
ESS_MATCH_CHUNK = 256            # queries per logit computation (memory only)
# Analogs of AnEn with predictor weights 1 (anen_metrics.py, backtest.py, reference of AnEn_Train.py): one k for all
# stations, the k of GLOBAL_K_GRID with the lowest mean CRPS over all stations on the validation period 2023
# (anen_metrics.py --select-k)
ANEN_K = 50


def load_api(paths) -> a2e.io.Api:
    api = a2e.io.Api(a2e.io.ModelConfig.load_from_json(paths["config"]))
    api.model = tf.keras.models.load_model(paths["model"], compile=False)  # inference only
    return api


def period_split(data, config, station: str, period: str = "test"):
    """Features, targets and evaluation split of the test or the validation period (StationData)."""
    if period == "test":
        return data.test_split(config, station)
    if period == "validation":
        return data.validation_split(config, station)
    raise ValueError(f"Unknown period {period!r}")


def training_window(config) -> int:
    """Number of archive windows of a training sample (TRAINING_WINDOW of --ess-match): lookback − seq_len + 1."""
    return int(config.lookback) - int(config.seq_len) + 1


def _log_ess(logits, mask):
    """ln ESS of softmax(logits) over the keys in `mask` per row, ESS = (Σ e)² / Σ e²."""
    x = tf.where(mask, logits, tf.constant(-1e9, logits.dtype))
    x = x - tf.reduce_max(x, axis=-1, keepdims=True)
    e = tf.where(mask, tf.exp(x), tf.zeros_like(x))
    return 2.0 * tf.math.log(tf.reduce_sum(e, axis=-1)) - tf.math.log(tf.reduce_sum(e * e, axis=-1))


def ess_matched_logits(logits, n_usable, window_start):
    """
    Logits c · logits per row with ESS(c · logits over the first n_usable keys) = ESS(logits over the keys
    window_start ... n_usable − 1); c = 1 where both sets are equal. Returns the rescaled logits and c.
    """
    positions = tf.range(tf.shape(logits)[1])[None, :]
    full = positions < n_usable[:, None]
    window = tf.logical_and(full, positions >= window_start[:, None])
    target = _log_ess(logits, window)
    low = tf.fill(tf.shape(target), float(np.log(ESS_MATCH_RANGE[0])))
    high = tf.fill(tf.shape(target), float(np.log(ESS_MATCH_RANGE[1])))
    for _ in range(ESS_MATCH_STEPS):
        middle = 0.5 * (low + high)
        too_wide = _log_ess(logits * tf.exp(middle)[:, None], full) > target     # ESS above the target: c larger
        low = tf.where(too_wide, middle, low)
        high = tf.where(too_wide, high, middle)
    c = tf.where(window_start > 0, tf.exp(0.5 * (low + high)), tf.ones_like(low))
    return logits * c[:, None], c


def ess_matched_retrieve(api, query, archive, y_h, n_usable, window_start, k):
    """Values and weights of the softmax (top-k, k = K_ALL: all usable windows) over the ESS-matched logits."""
    attention = api.model.cross_attention
    if attention.similarity_metric not in PAIRWISE_SIMILARITY:
        raise SystemExit(f"--ess-match needs a pairwise similarity, the model has {attention.similarity_metric}.")
    n_usable = tf.constant(n_usable, tf.int32)
    window_start = tf.constant(window_start, tf.int32)
    values, weights, factors = [], [], []
    for i in range(0, int(query.shape[0]), ESS_MATCH_CHUNK):
        chunk = slice(i, i + ESS_MATCH_CHUNK)
        logits = attention.pairwise_scores(query[chunk], archive)                    # (chunk, archive)
        logits, c = ess_matched_logits(logits, n_usable[chunk], window_start[chunk])
        key_mask = tf.range(tf.shape(logits)[1])[None, :] < n_usable[chunk][:, None]
        x, w = attention.attend(logits, tf.broadcast_to(y_h[None, :], tf.shape(logits)), k=k or False,
                                key_mask=key_mask)
        values.append(x)
        weights.append(w)
        factors.append(c.numpy())
    return tf.concat(values, axis=0), tf.concat(weights, axis=0), np.concatenate(factors)


def model_ensemble(api, data, station, k: int = K, period: str = "test", ess_match: bool = False,
                   uniform: bool = False) -> Ensemble:
    """
    Ensembles of the common queries of the test (or validation) period, archive up to the issue time of each query.
    k = K_ALL: all archive windows, those after the issue time of a query with weight 0. Top-k members ordered by
    their logits. ess_match: logits rescaled per query (ess_matched_logits, module docstring). uniform: equal weights
    for the members with weight > 0 (uniform top-k).
    """
    config = api.config
    features, targets, split = period_split(data, config, station, period)
    queries = data.test_queries(split, station)
    location = data.location_index(config, station) if config.model_type == "CA2E" else None
    embeddings = api.embed(features, verbose=False, location=location)
    query = tf.gather(embeddings[split.query], queries)
    rolling = a2e.io.rolling_archive(features, targets, config, split)
    n_usable = rolling.usable_counts()[queries]
    archive = tf.boolean_mask(embeddings[rolling.archive], rolling.archive_valid)
    y_h = tf.boolean_mask(rolling.y_h, rolling.archive_valid)
    if not ess_match:
        values, weights = api.retrieve(query, archive, y_h, k=k, n_usable=n_usable)
        if uniform:
            member = tf.cast(weights > 0, weights.dtype)
            weights = member / tf.reduce_sum(member, axis=-1, keepdims=True)
        return Ensemble(values, weights, split, queries)
    # First usable window among the newest training_window archive windows of each query (order of the usable ones)
    counts = np.concatenate([[0], np.cumsum(rolling.archive_valid)])
    newest = rolling.last_archive_row[queries] - rolling.first_archive_row
    window_start = counts[np.clip(newest - training_window(config) + 1, 0, None)]
    values, weights, c = ess_matched_retrieve(api, query, archive, y_h, n_usable, window_start, k)
    low, median, high = np.percentile(c, [10, 50, 90])
    print(f"Station {station}, {period}: ESS matching, factor c on the logits median {median:.2f} "
          f"(10–90 %: {low:.2f}–{high:.2f}), at the search bound: {np.mean((c < 0.051) | (c > 49.9)):.1%}")
    return Ensemble(values, weights, split, queries)


def k_scores(ensemble: Ensemble, ks=GLOBAL_K_GRID) -> dict:
    """
    Mean CRPS of the ensemble of the first k members for each k in `ks`, weights renormalized. The members of
    `ensemble` must be ordered by similarity (Api.retrieve, deepanalog_metrics.deepanalog_ensemble) and number at
    least max(ks): the first k members with renormalized weights are then the top-k ensemble (softmax over the top-k
    logits, or k nearest neighbours with equal weights).
    """
    if ensemble.values.shape[-1] < max(ks):
        raise ValueError(f"The ensemble has {ensemble.values.shape[-1]} members, the largest k is {max(ks)}.")
    y = ensemble.y_t
    out = {}
    for k in ks:
        w = ensemble.weights[:, :k]
        w = w / tf.reduce_sum(w, axis=-1, keepdims=True)
        out[k] = float(np.mean(-a2e.metrics.computation.compute_crps(ensemble.values[:, :k], w, y).numpy()))
    return out


def k_curve(ensemble: Ensemble, ks, uniform: bool = False) -> dict:
    """
    Mean CRPS of the top-k ensembles for each k in `ks` and of all members with weight > 0 ("all"), from an ensemble
    over the whole usable archive (k = K_ALL): the members of each query are ordered by their weights (softmax over all
    logits, the same order as the logits), the first k keep their weights renormalized (softmax top-k) or get equal
    weights (uniform). Computed in blocks of SCORE_CHUNK queries.
    """
    n = int(ensemble.values.shape[0])
    sums = {k: 0.0 for k in list(ks) + ["all"]}
    for i in range(0, n, SCORE_CHUNK):
        x, w = ensemble.values[i:i + SCORE_CHUNK], ensemble.weights[i:i + SCORE_CHUNK]
        y = ensemble.y_t[i:i + SCORE_CHUNK]
        order = tf.argsort(w, axis=-1, direction="DESCENDING")
        x, w = tf.gather(x, order, batch_dims=1), tf.gather(w, order, batch_dims=1)
        if uniform:
            w = tf.cast(w > 0, w.dtype)
        for k in sums:
            xk, wk = (x, w) if k == "all" else (x[:, :k], w[:, :k])
            wk = wk / tf.reduce_sum(wk, axis=-1, keepdims=True)
            sums[k] += float(tf.reduce_sum(-a2e.metrics.computation.compute_crps(xk, wk, y)))
    return {k: total / n for k, total in sums.items()}


def select_k(crps: dict) -> int:
    """k with the lowest validation CRPS ({k: CRPS}); the smaller k on equal values."""
    return min(crps, key=lambda k: (crps[k], k))


def read_k_selection(model: str, ks=GLOBAL_K_GRID) -> dict:
    """Validation CRPS per station ({station: {k: CRPS}}) of K_SELECTION_DIR/<model>.csv, stations with all `ks` only."""
    path = K_SELECTION_DIR / f"{model}.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path, index_col=0)
    table.index = table.index.astype(str).str.zfill(5)
    columns = {k: f"CRPS_k{k}" for k in ks}
    if not set(columns.values()) <= set(table.columns):
        return {}
    table = table[list(columns.values())].dropna()
    return {station: {k: float(row[c]) for k, c in columns.items()} for station, row in table.iterrows()}


def global_k(crps: dict) -> tuple[int, dict]:
    """
    k with the lowest mean validation CRPS over the stations ({station: {k: CRPS}}), the smaller k on equal values,
    and the mean CRPS per k.
    """
    ks = sorted(next(iter(crps.values())))
    mean = {k: float(np.mean([by_k[k] for by_k in crps.values()])) for k in ks}
    return select_k(mean), mean


def select_global_k(validation_crps, stations, model: str) -> int:
    """
    One k for all `stations` from GLOBAL_K_GRID: validation_crps(station) gives {k: CRPS} for every k of
    GLOBAL_K_GRID; stations with these values in K_SELECTION_DIR/<model>.csv are not evaluated again. Writes the
    values of all stations with the selected k to K_SELECTION_DIR/<model>.csv and returns the selected k.
    """
    if not stations:
        raise SystemExit(f"{model}: no station with a model for the global selection of k.")
    cached = read_k_selection(model)
    crps = {}
    for n, station in enumerate(stations, 1):
        if station in cached:
            crps[station] = cached[station]
            continue
        crps[station] = validation_crps(station)
        best = select_k(crps[station])
        print(f"Validation {n}/{len(stations)} station {station}: best k = {best} (CRPS {crps[station][best]:.4f})",
              flush=True)
    k, mean = global_k(crps)
    print(f"\n{model}: mean validation CRPS over {len(crps)} stations ({len(crps) - len(set(crps) - set(cached))} "
          f"from {K_SELECTION_DIR / (model + '.csv')}): " + ", ".join(f"k {c}: {v:.4f}" for c, v in mean.items()))
    if k == max(GLOBAL_K_GRID):
        print(f"Warning: the selected k is the largest candidate of {GLOBAL_K_GRID}.")
    print(f"Selected k = {k} for all stations\n", flush=True)
    write_k_selection(model, {station: (k, by_k) for station, by_k in crps.items()})
    return k


def write_k_selection(model: str, selections: dict):
    """
    Selected k and validation CRPS per k ({station: (k, {k: CRPS})}) into K_SELECTION_DIR/<model>.csv; the rows of
    other stations are kept. Reading and writing hold a lock as write_metrics.
    """
    if not selections:
        return
    table = pd.DataFrame.from_dict(
        {station: {"k": k, **{f"CRPS_k{c}": v for c, v in crps.items()}} for station, (k, crps) in
         selections.items()}, orient="index")
    path = K_SELECTION_DIR / f"{model}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            old = pd.read_csv(path, index_col=0)
            old.index = old.index.astype(str).str.zfill(5)
            table = table.combine_first(old)
        table["k"] = table["k"].astype(int)
        table.index.name = "station_id"
        table.sort_index().to_csv(path)
    print(f"Selected k: {path}")


def member_ensemble(members, split, queries) -> Ensemble:
    """Ensemble with equally weighted members, shape (n_queries, k), at the queries of `split`."""
    values = tf.constant(np.asarray(members), tf.float32)
    return Ensemble(values, tf.ones_like(values) / values.shape[-1], split, queries)


def anen_split(data, station, period: str = "test"):
    """
    Features, targets and evaluation split of the AnEn window in the test (or validation) period, and the common
    queries in the split.
    """
    settings = SimpleNamespace(**ANEN_WINDOW, d_vars=data.n_variables)
    features, targets, split = period_split(data, settings, station, period)
    return features, targets, split, data.test_queries(split, station)


def anen_test_split(data, station):
    """Features, targets and evaluation split of the AnEn window, and the common test queries in the split."""
    return anen_split(data, station, "test")


def anen_ensemble(data, station, weights=None, k: int = ANEN_K, period: str = "test") -> Ensemble:
    """
    AnEn ensembles of the common test (or validation) queries, archive up to the issue time of each query
    (a2e.io.anen_inputs), members ordered by dissimilarity (nearest first).

    Args:
        weights: Predictor weights in the order of data.variables (AnEn_Train.py), default 1 for every predictor.
        k: Number of analogs, default ANEN_K.
    """
    features, targets, split, queries = anen_split(data, station, period)
    window = ANEN_WINDOW["foresight"]
    inputs = a2e.io.anen_inputs(features, targets, split, temporal_window=window, rolling=True)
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
    """
    Station means into CSV, columns (Metric, Model); the values of other stations and models are kept. Reading and
    writing hold a lock (CSV.lock), so evaluation runs at the same time do not lose each other's values.
    """
    table = pd.DataFrame({(metric, model): {s: r[metric] for s, r in by_station.items()}
                          for model, by_station in results.items() for metric in METRICS})
    table.columns = pd.MultiIndex.from_tuples(table.columns, names=["Metric", "Model"])
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if CSV.exists():
            old = pd.read_csv(CSV, index_col=0, header=[0, 1])
            old.index = old.index.astype(str).str.zfill(5)  # station IDs with leading zeros
            old.columns = old.columns.set_names(["Metric", "Model"])
            table = table.combine_first(old)
        table = table[sorted(table.columns, key=lambda c: (METRICS.index(c[0]), c[1]))].sort_index()
        table.index.name = "station_id"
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


def model_label(model_type: str, tag=None, k: int = K, ess_match: bool = False, uniform: bool = False) -> str:
    """
    Model name in the metric CSV and the per-sample folder: A2E_k<k>, A2E_<tag>_k<k>,
    A2E_<tag>_kall (k = K_ALL), A2E_<tag>_kstation (k = K_STATION), A2E_<tag>_kglobal (k = K_GLOBAL), A2E_<tag>_kcurve
    (k = K_CURVE, validation curve in K_SELECTION_DIR only), with _uniform before
    the k suffix for the uniform top-k and the suffix _ess for ESS matching.
    """
    suffix = {K_ALL: "_kall", K_STATION: "_kstation", K_GLOBAL: "_kglobal", K_CURVE: "_kcurve"}.get(k, f"_k{k}")
    return (model_type + (f"_{tag.replace('/', '_')}" if tag else "") + ("_uniform" if uniform else "") + suffix
            + ("_ess" if ess_match else ""))


def evaluate(model_type: str, argv=None, tag=None, k: int = K_ALL, ess_match: bool = False, uniform: bool = False):
    """
    Scores of `model_type` (A2E, SA2E: model per station, CA2E: one model) and of the raw IFS forecast.

    Args:
        argv: station IDs (default: the command line, all stations if empty)
        tag: models in Trained_Models/<model type>/<tag>/ (A2E_Train.py --tag)
        k: ensemble members (softmax top-k), K_ALL for the whole usable archive, K_STATION for k selected per station on
            the validation period, K_GLOBAL for one k of all stations with a model selected on the validation period
            (select_global_k)
        ess_match: logits rescaled per query to the ESS of the training archive length (module docstring)
        uniform: uniform top-k, equal weights for the k members with the highest logits (not with K_ALL, ess_match)
    """
    if uniform and (k == K_ALL or ess_match):
        raise SystemExit("--uniform needs a finite k (number, val or global) and no --ess-match")
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)   # GPU memory as needed (other runs on the GPU)
    data = StationData()
    label = model_label(model_type, tag, k, ess_match, uniform)
    results = {label: {}, "IFS": {}}
    selections = {}
    api = None
    if model_type == "CA2E":
        paths = trained_paths(model_type, tag)
        if paths is None:
            raise SystemExit(f"No trained model in {model_paths(model_type, model_type, tag=tag)['directory']}")
        api = load_api(paths)

    k_global = None
    if k == K_GLOBAL:
        shared = api

        def validation_crps(station):
            station_api = shared if model_type == "CA2E" else load_api(trained_paths(model_type, tag, station))
            ensemble = model_ensemble(station_api, data, station, max(GLOBAL_K_GRID), period="validation",
                                      ess_match=ess_match, uniform=uniform)
            return k_scores(ensemble, GLOBAL_K_GRID)

        with_model = [s for s in data.station_ids if (s in shared.config.location_ids if model_type == "CA2E"
                                                      else trained_paths(model_type, tag, s) is not None)]
        k_global = select_global_k(validation_crps, with_model, label)

    for station in data.stations_from_argv(argv):
        if model_type in ("A2E", "SA2E"):
            paths = trained_paths(model_type, tag, station)
            if paths is None:
                print(f"Station {station}: no trained model in "
                      f"{model_paths(model_type, model_type, station, tag)['directory']}, skipped")
                continue
            api = load_api(paths)
        elif station not in api.config.location_ids:
            print(f"Station {station}: not among the stations of the CA2E model, skipped")
            continue

        if k == K_CURVE:
            ensemble = model_ensemble(api, data, station, K_ALL, period="validation", ess_match=ess_match)
            curve = k_curve(ensemble, CURVE_K_GRID, uniform)
            selections[station] = (select_k({c: v for c, v in curve.items() if c != "all"}), curve)
            print(f"Station {station}, validation CRPS: " + ", ".join(f"k {c}: {v:.4f}" for c, v in curve.items()))
            continue
        k_station = k_global if k == K_GLOBAL else k
        if k == K_STATION:
            crps = k_scores(model_ensemble(api, data, station, max(GLOBAL_K_GRID), period="validation",
                                           ess_match=ess_match, uniform=uniform), GLOBAL_K_GRID)
            k_station = select_k(crps)
            selections[station] = (k_station, crps)
        ensemble = model_ensemble(api, data, station, k_station, ess_match=ess_match, uniform=uniform)
        results[label][station] = score(label, station, data, ensemble)
        if "wind_speed_10m" in data.variables:
            results["IFS"][station] = score("IFS", station, data, ifs_ensemble(data, station, ensemble))

        print(f"Station {station} ({len(ensemble.queries)} queries"
              + (f", k = {k_station}" if k in (K_STATION, K_GLOBAL) else "") + ") - "
              + ", ".join(f"{m}: {results[label][station][m]:.4f}" for m in METRICS)
              + (f" | IFS CRPS: {results['IFS'][station]['CRPS']:.4f}" if station in results["IFS"] else ""))

    report(results)
    write_k_selection(label, selections)


def k_option(text: str) -> int:
    """
    Value of --k: a positive number of ensemble members, "all" (K_ALL), "station" (K_STATION), "global" (K_GLOBAL)
    or "curve" (K_CURVE).
    """
    import argparse
    special = {"all": K_ALL, "station": K_STATION, "global": K_GLOBAL, "curve": K_CURVE}
    if text in special:
        return special[text]
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"k must be a positive integer, 'all', 'station', 'global' or 'curve', not "
                                         f"{text!r}")
    return int(text)


def main(model_type: str):
    """Command line of a2e_metrics.py, ca2e_metrics.py and sa2e_metrics.py: station IDs, --tag, --k, --uniform."""
    import argparse
    parser = argparse.ArgumentParser(description=f"Evaluation of {model_type} on the test period.")
    parser.add_argument("stations", nargs="*", help="station IDs, default all stations")
    parser.add_argument("--tag", default=None, help="models trained with this tag (Trained_Models/<model>/<tag>/)")
    parser.add_argument("--k", type=k_option, default=K_ALL,
                        help=f"ensemble members (softmax top-k), 'all' (whole usable archive), 'station' (selected per "
                             f"station on the validation period from {GLOBAL_K_GRID}) or 'global' (one k for all "
                             f"stations selected on the validation period from {GLOBAL_K_GRID}) or 'curve' "
                             f"(validation CRPS for each k of {CURVE_K_GRID} and all windows, no test), default all")
    parser.add_argument("--ess-match", action="store_true",
                        help="rescale the logits of each query so that the ESS over the usable archive equals the ESS "
                             "over its newest lookback − seq_len + 1 windows (archive length of the training)")
    parser.add_argument("--uniform", action="store_true",
                        help="uniform top-k: the k members with the highest logits with equal weights "
                             "(not with --k all)")
    args = parser.parse_args()
    evaluate(model_type, args.stations, tag=args.tag, k=args.k, ess_match=args.ess_match, uniform=args.uniform)
