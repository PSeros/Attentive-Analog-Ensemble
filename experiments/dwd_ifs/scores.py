"""
Ensembles and per-sample scores of the DWD/IFS evaluation.

- Ensemble: members and weights of the evaluated queries of an evaluation split (a2e.io.evaluation_split).
- Scores per sample (bias, CRPS, SCRPS, ensemble mean, randomized PIT, randomized rank, effective ensemble size) and
  their means; RMSE is the RMSE of the ensemble mean, sqrt(mean((sum_i w_i x_i - y)^2)).
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from dataclasses import dataclass
from typing import Dict
import numpy as np
import tensorflow as tf
import a2e

K = 500                 # ensemble members (softmax top-k of A2E/CA2E/SA2E, analogs of Deep Analog; AnEn: ANEN_K in
                        # evaluation.py)
METRICS = ["Bias", "RMSE", "CRPS", "SCRPS"]


@dataclass
class Ensemble:
    values: tf.Tensor      # (n_samples, k)
    weights: tf.Tensor     # (n_samples, k)
    split: a2e.io.EvaluationSplit
    queries: np.ndarray    # positions of the evaluated queries in the split (StationData.test_queries)

    @property
    def y_t(self):
        return tf.gather(self.split.y_t, self.queries)

    @property
    def target_index(self) -> np.ndarray:
        return self.split.target_index[self.queries]


SCORE_CHUNK = 512   # samples per score computation (GPU memory with k = all), does not change the result


def scores(ensemble: Ensemble, pit_seed: int) -> Dict[str, np.ndarray]:
    """
    Per-sample scores: bias of the ensemble mean, CRPS, SCRPS, ensemble mean, randomized PIT, randomized rank and
    effective ensemble size ESS = (sum w)^2 / sum w^2 of the weights. Computed in blocks of SCORE_CHUNK samples: with
    k = all, the intermediate tensors of the CRPS over the whole ensemble do not fit on the GPU.

    pit: value of the weighted ensemble CDF at y, drawn uniformly from its jump at y (ties).
    pit_rank: (r + v (n_tie + 1)) / (k + 1) with r members below y, n_tie members equal to y and k members (weight > 0),
    v uniform in [0, 1): the rank of y among the k + 1 values, spread uniformly over its interval of width 1 / (k + 1).
    For k equally weighted members it is uniform on [0, 1] if y and the members are exchangeable, for every number of
    histogram classes; the PIT of such an ensemble takes only the k + 1 values 0, 1/k, ..., 1 (no ties).
    """
    x, w, y = ensemble.values, ensemble.weights, ensemble.y_t
    computation = a2e.metrics.computation
    rng = np.random.default_rng(pit_seed)
    u = rng.uniform(size=int(x.shape[0]))
    v = rng.uniform(size=int(x.shape[0]))
    parts = {"bias": [], "crps": [], "scrps": [], "pit": [], "pit_rank": [], "ess": []}
    for i in range(0, int(x.shape[0]), SCORE_CHUNK):
        c = slice(i, i + SCORE_CHUNK)
        parts["bias"].append(computation.compute_bias(x[c], w[c], y[c]).numpy()[:, 0])
        parts["crps"].append(-computation.compute_crps(x[c], w[c], y[c]).numpy())
        parts["scrps"].append(-computation.compute_scrps(x[c], w[c], y[c]).numpy())
        parts["pit"].append(computation.compute_pit(x[c], w[c], y[c], u[c]).numpy())
        parts["pit_rank"].append(rank_pit(x[c], w[c], y[c], v[c]))
        parts["ess"].append((tf.reduce_sum(w[c], axis=-1) ** 2 / tf.reduce_sum(w[c] ** 2, axis=-1)).numpy())
    parts = {name: np.concatenate(values) for name, values in parts.items()}
    return {
        "y": np.asarray(y, dtype=np.float32),
        "ens_mean": np.asarray(y, dtype=np.float32) + parts["bias"],
        **parts,
    }


def rank_pit(x, w, y, v) -> np.ndarray:
    """Randomized rank of y among the members with weight > 0, in [0, 1] (see scores)."""
    member = tf.cast(w > 0, tf.float32)
    y = tf.reshape(tf.cast(y, tf.float32), (-1, 1))
    x = tf.cast(x, tf.float32)
    below = tf.reduce_sum(member * tf.cast(x < y, tf.float32), axis=1)
    ties = tf.reduce_sum(member * tf.cast(x == y, tf.float32), axis=1)
    k = tf.reduce_sum(member, axis=1)
    return ((below + tf.cast(v, tf.float32) * (ties + 1)) / (k + 1)).numpy()


def summary(sample_scores: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Means over the samples; RMSE of the ensemble mean."""
    return {
        "Bias": float(np.mean(sample_scores["bias"])),
        "RMSE": float(np.sqrt(np.mean(sample_scores["bias"] ** 2))),
        "CRPS": float(np.mean(sample_scores["crps"])),
        "SCRPS": float(np.mean(sample_scores["scrps"])),
    }
