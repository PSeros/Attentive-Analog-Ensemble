"""
Feature construction and evaluation split shared by all training and evaluation scripts.

Index convention, with idx = foresight + time_to_target (paper: 1 + 2 = 3) and x/y the raw forecasts/observations:

    features[r] = [x_{r+idx}, y_r]        targets[r] = y_{r+idx}

A window that ends in row r contains the forecasts up to x_{t+foresight} and the observations up to
y_{t-time_to_target}, with target time t = r + time_to_target. Its target value is y_t = targets[r - foresight].
The issue time t - time_to_target is the time of the newest observation in the window (raw time index r).
The same convention holds for every archive window: its ensemble value is the value at its own target time.

Missing values: forecasts and observations may contain NaN. A window is valid if the rows that determine its
embedding (`window_length`) have no missing value; a query or archive window is usable if its window is valid and its
value (target or ensemble value) is observed. The training pipelines and `evaluation_split` derive these masks from
the NaN. Invalid archive windows get the weight 0 in the cross-attention (training) or are removed from the archive
(evaluation); invalid queries are not used. Without missing values, all masks are True and the results are unchanged.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import tensorflow as tf
from a2e.layer.encoder import receptive_field


def build_features(
        forecasts: tf.Tensor,
        observations: tf.Tensor,
        config,
        target_location: Optional[int] = None,
        observation_inputs: bool = True,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Builds the model inputs and the target values with the index convention of the module docstring.
    Missing values (NaN) are kept, see the module docstring.

    Args:
        forecasts: Raw forecasts, shape (time, vars) or (time, locations, vars).
        observations: Raw observations with the same leading shape as `forecasts` and one variable.
        config: ModelConfig (or any object with `foresight`, `time_to_target` and `d_vars`).
        target_location: For inputs with a location axis, return only the targets of this location
            (SA2E: 0, the location the model is trained for). None keeps all locations (CA2E training).
        observation_inputs: If False, the features contain only the forecasts (ablation without observations).

    Returns:
        features: shape (time - idx, [locations,] d_vars)
        targets: shape (time - idx, [locations,] 1), or (time - idx, 1) if `target_location` is given.
    """
    forecasts = tf.cast(forecasts, tf.float32)
    observations = tf.cast(observations, tf.float32)[..., :1]
    idx = config.foresight + config.time_to_target

    if observation_inputs:
        features = tf.concat([forecasts[idx:], observations[:-idx]], axis=-1)
    else:
        features = forecasts[idx:]
    targets = observations[idx:]
    if target_location is not None:
        targets = targets[:, target_location]

    if features.shape[-1] != config.d_vars:
        raise ValueError(f"The features have {features.shape[-1]} variables, but config.d_vars is {config.d_vars}. "
                         f"Check `observation_inputs` and the forecast variables.")
    return features, targets


def finite_rows(x, n_leading: int = 1) -> np.ndarray:
    """
    True for the entries of the first `n_leading` axes of `x` without a missing (non-finite) value.

    Examples: features (time, d_vars) -> (time,); features (time, locations, d_vars) -> (time,) with n_leading = 1
    (all locations complete) or (time, locations) with n_leading = 2.
    """
    finite = np.isfinite(np.asarray(x))
    return finite.reshape(finite.shape[:n_leading] + (-1,)).all(axis=-1)


def valid_windows(row_valid: np.ndarray, length: int) -> np.ndarray:
    """
    True for the rows r in which a window of `length` rows ends that has only valid rows (r - length + 1 ... r), along
    axis 0. Rows before the first row count as valid: the encoder sees zero padding there.

    Args:
        row_valid: bool, shape (time, ...), e.g. from `finite_rows`.
        length: Window length, see `window_length`.
    """
    invalid = np.cumsum(~np.asarray(row_valid, dtype=bool), axis=0)
    before = np.zeros_like(invalid)
    before[length:] = invalid[:-length]
    return (invalid - before) == 0


def window_length(config) -> int:
    """
    Number of rows that determine the embedding of a window: seq_len, or the receptive field of the WaveNet encoder
    (A2E, CA2E, SA2E) if it is larger (see `a2e.layer.encoder.warn_receptive_field`). MiniA2E and settings without
    `n_blocks` (AnEn) use seq_len.
    """
    n_blocks = getattr(config, "n_blocks", None)
    if not n_blocks or getattr(config, "model_type", None) == "MiniA2E":
        return config.seq_len
    return max(config.seq_len, receptive_field(config.seq_len, n_blocks))


def evaluation_test_size(num_timesteps: int, lookback: int, test_fraction: float = 0.3) -> int:
    """
    Number of evaluation samples per location as in the submitted evaluation (Table 2: 3720 samples).

    Args:
        num_timesteps: Length of the raw data (before `build_features`).
        lookback: Archive length used in training (config.lookback).
        test_fraction: Fraction of the data used for validation in training.
    """
    return int((num_timesteps - lookback) * test_fraction) - 2


@dataclass(frozen=True)
class EvaluationSplit:
    """
    Queries and static archive for the evaluation of a trained model.

    The embeddings are `Api.embed(features)`: embedding j belongs to the window that ends in row j + seq_len - 1.
    `query_valid` and `archive_valid` mark the windows without missing values whose value is observed (module
    docstring); y_t and y_h are NaN where the value is missing.

    Attributes:
        query: Slice of the embeddings used as queries.
        archive: Slice of the embeddings used as archive keys.
        y_t: Target value of each query, shape (n_queries,).
        y_h: Ensemble value of each archive window, shape (n_archive,).
        target_index: Index of each target time on the raw time axis (row of the data before `build_features`).
        first_query_row: Row of `features` in which the first query window ends.
        last_archive_row: Row of `features` in which the newest archive window ends.
        foresight: config.foresight used for the split.
        query_valid: Usable queries, bool, shape (n_queries,).
        archive_valid: Usable archive windows, bool, shape (n_archive,).
    """
    query: slice
    archive: slice
    y_t: tf.Tensor
    y_h: tf.Tensor
    target_index: np.ndarray
    first_query_row: int
    last_archive_row: int
    foresight: int
    query_valid: np.ndarray
    archive_valid: np.ndarray


def evaluation_split(
        features: tf.Tensor,
        targets: tf.Tensor,
        config,
        test_size: int,
        end: Optional[int] = None,
) -> EvaluationSplit:
    """
    Splits features and targets into queries and a static archive.

    - Queries: the `test_size` windows that end in rows end - test_size ... end - 1 (default end: last row).
    - Targets: y_t = targets[r - foresight] for the query window ending in row r.
    - Archive: all earlier windows whose ensemble value targets[r - foresight] lies at or before the issue time of
      the first query. The ensemble value of an archive window is its value at its own target time.
    - Validity: a query or archive window ending in row r is usable if the `window_length(config)` rows up to r have
      no missing value and targets[r - foresight] is observed (`query_valid`, `archive_valid`).

    Args:
        features: Output of `build_features`, shape (time, ..., d_vars).
        targets: Output of `build_features`, shape (time, 1).
        config: ModelConfig (or any object with `seq_len`, `foresight` and `time_to_target`; `model_type` and
            `n_blocks` for the receptive field, see `window_length`).
        test_size: Number of queries.
        end: Row after the last query window. Defaults to len(features).

    Returns:
        EvaluationSplit
    """
    n_rows = int(features.shape[0])
    end = n_rows if end is None else int(end)
    seq_len, fs, ttt = config.seq_len, config.foresight, config.time_to_target
    idx = fs + ttt

    first_query_row = end - test_size
    # Newest archive window: its value (target time r + time_to_target) must not lie after the issue time of the
    # first query (first_query_row); it must also end before the first query window.
    last_archive_row = first_query_row - max(ttt, 1)
    first_archive_row = max(seq_len - 1, fs)
    if first_query_row - (seq_len - 1) < 0 or last_archive_row < first_archive_row:
        raise ValueError("Not enough rows for the requested test_size and seq_len.")

    offset = seq_len - 1  # embedding j <-> window ending in row j + seq_len - 1
    if len(targets.shape) > 2 or (len(targets.shape) == 2 and targets.shape[-1] != 1):
        raise ValueError(f"targets must have shape (time,) or (time, 1), got {tuple(targets.shape)}.")
    y = targets[:, 0] if len(targets.shape) == 2 else targets
    target_rows = np.arange(first_query_row - fs, end - fs)

    # Usable windows: no missing value in the rows that determine the embedding, value observed
    window_valid = valid_windows(finite_rows(features), window_length(config))
    value_valid = finite_rows(y)
    query_rows = np.arange(first_query_row, end)
    archive_rows = np.arange(first_archive_row, last_archive_row + 1)
    return EvaluationSplit(
        query=slice(first_query_row - offset, end - offset),
        archive=slice(first_archive_row - offset, last_archive_row - offset + 1),
        y_t=y[first_query_row - fs: end - fs],
        y_h=y[first_archive_row - fs: last_archive_row - fs + 1],
        target_index=target_rows + idx,
        first_query_row=first_query_row,
        last_archive_row=last_archive_row,
        foresight=fs,
        query_valid=window_valid[query_rows] & value_valid[query_rows - fs],
        archive_valid=window_valid[archive_rows] & value_valid[archive_rows - fs],
    )


@dataclass(frozen=True)
class RollingArchive:
    """
    Archive that grows with the queries of an EvaluationSplit: each query uses every archive window whose value is
    known at its own issue time, i.e. the static archive of the split and the windows of the evaluation period
    before the query. The rule is that of `evaluation_split` applied to each query: the archive windows of the query
    ending in row r_q end in rows up to r_q - max(time_to_target, 1).

    Attributes:
        archive: Slice of the embeddings used as archive keys, up to the newest archive window of the last query.
        y_h: Ensemble value of each archive window, shape (n_archive,).
        archive_valid: Usable archive windows, bool, shape (n_archive,) (rule of `evaluation_split`).
        first_archive_row: Row of `features` in which the oldest archive window ends.
        last_archive_row: Row of `features` in which the newest archive window of each query ends, shape
            (n_queries,); the first entry is `EvaluationSplit.last_archive_row` (static archive).
    """
    archive: slice
    y_h: tf.Tensor
    archive_valid: np.ndarray
    first_archive_row: int
    last_archive_row: np.ndarray

    def usable_counts(self) -> np.ndarray:
        """
        Number of usable archive windows of each query, shape (n_queries,): query q uses the first usable_counts[q]
        of the usable windows (`archive_valid`), in the order of the archive.
        """
        counts = np.cumsum(self.archive_valid)
        return counts[self.last_archive_row - self.first_archive_row]


def rolling_last_archive_rows(split: EvaluationSplit) -> np.ndarray:
    """Row of the newest archive window of each query of `split` with a rolling archive, shape (n_queries,)."""
    return split.last_archive_row + np.arange(int(split.y_t.shape[0]))


def rolling_archive(features: tf.Tensor, targets: tf.Tensor, config, split: EvaluationSplit) -> RollingArchive:
    """
    Rolling archive for the queries of `split` (see RollingArchive). The archive of the first query is the static
    archive of `split`.

    Args:
        features, targets, config: as for `evaluation_split`, which created `split`.
        split: Output of `evaluation_split`.
    """
    seq_len, fs = config.seq_len, config.foresight
    offset = seq_len - 1  # embedding j <-> window ending in row j + seq_len - 1
    first_archive_row = split.archive.start + offset
    last_rows = rolling_last_archive_rows(split)
    newest = int(last_rows[-1])
    y = targets[:, 0] if len(targets.shape) == 2 else targets
    window_valid = valid_windows(finite_rows(features), window_length(config))
    value_valid = finite_rows(y)
    archive_rows = np.arange(first_archive_row, newest + 1)
    return RollingArchive(
        archive=slice(first_archive_row - offset, newest - offset + 1),
        y_h=y[first_archive_row - fs: newest - fs + 1],
        archive_valid=window_valid[archive_rows] & value_valid[archive_rows - fs],
        first_archive_row=first_archive_row,
        last_archive_row=last_rows,
    )


def anen_inputs(features: tf.Tensor, targets: tf.Tensor, split: EvaluationSplit,
                temporal_window: int, rolling: bool = False) -> List[tf.Tensor]:
    """
    Inputs of `a2e.model.AnEn` for the queries and the archive of `split`.

    AnEn compares windows t ± temporal_window and takes the target of the window center. With
    temporal_window = foresight the center row of a window ending in row r is r - foresight, which is the convention
    of `build_features`. The archive ends with the same window as the A2E archive of `split`.
    AnEn skips archive windows with missing values; the ensembles of queries with missing values are undefined and
    are removed with `split.query_valid`.

    With `rolling`, the archive grows with the queries as in `rolling_archive`: the archive inputs reach the newest
    archive window of the last query, and a fourth input gives the number of historical windows each query may use
    (historical window j ends in row j + 2 temporal_window).

    Returns:
        [current features, archive features, archive targets] for `AnEn(...)(inputs)`, with `rolling` and the number
        of usable historical windows per query, shape (n_queries,).
    """
    if temporal_window != split.foresight:
        raise ValueError(f"temporal_window ({temporal_window}) must equal foresight ({split.foresight}).")
    width = 2 * temporal_window
    n_queries = int(split.y_t.shape[0])
    first = split.first_query_row - width
    current = features[first: split.first_query_row + n_queries]
    if not rolling:
        return [current, features[: split.last_archive_row + 1], targets[: split.last_archive_row + 1]]
    last_rows = rolling_last_archive_rows(split)
    newest = int(last_rows[-1])
    return [current, features[: newest + 1], targets[: newest + 1], (last_rows - width + 1).astype(np.int32)]
