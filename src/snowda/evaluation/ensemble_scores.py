"""Scores for a weighted ensemble.

Every function takes ``values`` shaped ``(time, member)`` and ``weights``
from ``snowda.evaluation.weights.effective_weights``. One member with weight
one is a deterministic run, and equal weights are an unweighted ensemble, so
a deterministic run, an ensemble and an SIS-weighted ensemble are all scored
by the same code and on the same scale.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from snowda.core.particle_filter import weighted_crps_rows
from snowda.evaluation.weights import weighted_mean, weighted_variance

PIT_BINS = 10


def weighted_crps(values: np.ndarray, weights: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """CRPS of the weighted empirical distribution, one value per time.

    ``CRPS = sum_i w_i |x_i - y| - 0.5 sum_ij w_i w_j |x_i - x_j|``
    (Gneiting and Raftery 2007, Eq. 21, with weights). With one member this
    is the absolute error. It is the plain, not the "fair", estimator, and
    the ESP forecast scores use the same one (``weighted_crps_rows``), so
    historic and forecast CRPS are on one scale.
    """
    return weighted_crps_rows(values, weights, obs)


def weighted_pit(
    values: np.ndarray, weights: np.ndarray, obs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Interval of the probability integral transform for each time.

    With ``N`` equally weighted members the observation has one of ``N + 1``
    ranks, each covering ``1 / (N + 1)`` of [0, 1]. This is that rank
    interval, generalised to unequal weights: ``b`` is the weight below the
    observation (half of any tied weight included) and ``N`` is the
    effective sample size ``1 / sum(w^2)``. The interval is
    ``[b N / (N + 1), b N / (N + 1) + 1 / (N + 1)]``. Returns its lower and
    upper bounds, NaN where the observation or every member is missing.
    """
    data = np.asarray(values, dtype=float)
    y = np.asarray(obs, dtype=float)[:, None]
    w = np.nan_to_num(np.asarray(weights, dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        below = np.sum(w * (data < y), axis=1) + 0.5 * np.sum(w * (data == y), axis=1)
        size = 1.0 / np.sum(np.square(w), axis=1)
    lower = np.clip(below, 0.0, 1.0) * size / (size + 1.0)
    upper = lower + 1.0 / (size + 1.0)
    valid = np.isfinite(y[:, 0]) & np.isfinite(data).any(axis=1)
    return np.where(valid, lower, np.nan), np.where(valid, upper, np.nan)


def pit_histogram(
    lower: np.ndarray, upper: np.ndarray, bins: int = PIT_BINS
) -> np.ndarray:
    """Relative frequency of PIT intervals in ``bins`` equal bins on [0, 1].

    Each interval is spread over the bins it overlaps, so the result does not
    depend on how the ensemble size divides the number of bins. A calibrated
    ensemble gives a flat histogram.
    """
    valid = np.isfinite(lower) & np.isfinite(upper) & (upper > lower)
    if not valid.any():
        return np.full(bins, np.nan)
    low = lower[valid][:, None]
    high = upper[valid][:, None]
    edges = np.linspace(0.0, 1.0, bins + 1)
    overlap = np.clip(
        np.minimum(high, edges[None, 1:]) - np.maximum(low, edges[None, :-1]), 0.0, None
    )
    return (overlap / (high - low)).sum(axis=0) / int(valid.sum())


def spread_skill_ratio(values: np.ndarray, weights: np.ndarray, obs: np.ndarray) -> float:
    """Root mean ensemble variance over RMSE of the ensemble mean.

    Near one for a well-dispersed ensemble, below one when it is too narrow.
    NaN for a single member, which has no spread.
    """
    if np.isfinite(values).sum(axis=1).max(initial=0) < 2:
        return float("nan")
    y = np.asarray(obs, dtype=float)
    mean = weighted_mean(values, weights)
    variance = weighted_variance(values, weights)
    valid = np.isfinite(y) & np.isfinite(mean) & np.isfinite(variance)
    if not valid.any():
        return float("nan")
    rmse = np.sqrt(np.mean((mean[valid] - y[valid]) ** 2))
    if rmse == 0:
        return float("nan")
    return float(np.sqrt(np.mean(variance[valid])) / rmse)


def interval_coverage(lower: np.ndarray, upper: np.ndarray, obs: np.ndarray) -> float:
    """Fraction of observations inside ``[lower, upper]``."""
    y = np.asarray(obs, dtype=float)
    valid = np.isfinite(y) & np.isfinite(lower) & np.isfinite(upper)
    if not valid.any():
        return float("nan")
    inside = (y[valid] >= lower[valid]) & (y[valid] <= upper[valid])
    return float(np.mean(inside))


# ---- categorical (RPS and ROC events) ----------------------------------------

# Tercile categories (below, near and above normal) of the reference climatology.
DEFAULT_CATEGORY_QUANTILES = (1.0 / 3.0, 2.0 / 3.0)
BELOW_NORMAL = "below_normal"
ABOVE_NORMAL = "above_normal"


def category_edges(
    reference: np.ndarray, quantiles: Sequence[float] = DEFAULT_CATEGORY_QUANTILES
) -> np.ndarray:
    """Category boundaries for each row: quantiles of a reference ensemble.

    ``reference`` is ``(time, member)`` (or one row of shape ``(member,)``),
    normally the observed climatology for that day or window with the
    verification year left out. Returns ``(time, K - 1)`` boundaries for
    ``K = len(quantiles) + 1`` categories. A row with fewer finite members
    than categories is all NaN.
    """
    ref = np.atleast_2d(np.asarray(reference, dtype=float))
    q = np.asarray(quantiles, dtype=float)
    edges = np.full((ref.shape[0], q.size), np.nan)
    enough = np.isfinite(ref).sum(axis=1) >= q.size + 1
    if enough.any():
        edges[enough] = np.nanquantile(ref[enough], q, axis=1).T
    return edges


def weighted_cumulative_probabilities(
    values: np.ndarray, weights: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Forecast probability of not exceeding each boundary, ``(time, K - 1)``.

    ``weights`` come from ``effective_weights`` (zero on missing members), so
    a likelihood-weighted ensemble issues the probabilities of its weighted
    distribution. NaN where every member or the boundary is missing. A ratio
    that rounds a ulp outside ``[0, 1]`` is clipped back into that range.
    """
    data = np.atleast_2d(np.asarray(values, dtype=float))
    w = np.nan_to_num(np.atleast_2d(np.asarray(weights, dtype=float)))
    w = np.where(np.isfinite(data), w, 0.0)
    total = w.sum(axis=1)
    below = data[:, :, None] <= edges[:, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        cdf = np.sum(w[:, :, None] * below, axis=1) / total[:, None]
    cdf = np.where((total[:, None] > 0) & np.isfinite(edges), cdf, np.nan)
    return np.clip(cdf, 0.0, 1.0)


def observed_cumulative(obs: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """One where the observation does not exceed a boundary, ``(time, K - 1)``."""
    y = np.atleast_1d(np.asarray(obs, dtype=float))[:, None]
    out = (y <= edges).astype(float)
    return np.where(np.isfinite(y) & np.isfinite(edges), out, np.nan)


def ranked_probability_score(cdf: np.ndarray, obs_cdf: np.ndarray) -> np.ndarray:
    """``RPS = sum_k (F_k - O_k)^2`` over the ``K - 1`` cumulative categories.

    The unnormalised form (Epstein 1969; Wilks 2019): zero for a
    perfect forecast, at most ``K - 1``. The last cumulative category is
    always one for both and adds nothing. NaN where any term is missing.
    """
    terms = np.square(np.asarray(cdf, dtype=float) - np.asarray(obs_cdf, dtype=float))
    return np.where(np.isfinite(terms).all(axis=1), np.nansum(terms, axis=1), np.nan)


def weighted_rps(
    values: np.ndarray, weights: np.ndarray, obs: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """RPS of a weighted ensemble for each time, categories given by ``edges``."""
    return ranked_probability_score(
        weighted_cumulative_probabilities(values, weights, edges),
        observed_cumulative(obs, edges),
    )


def outer_category_events(
    cdf: np.ndarray, obs_cdf: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Probability and outcome of the lowest and highest category, for ROC.

    With terciles these are the below- and above-normal events of seasonal
    verification (WMO SVS-LRF). Returns ``{event: (probability, observed)}``.
    """
    return {
        BELOW_NORMAL: (cdf[:, 0], obs_cdf[:, 0]),
        ABOVE_NORMAL: (1.0 - cdf[:, -1], 1.0 - obs_cdf[:, -1]),
    }
