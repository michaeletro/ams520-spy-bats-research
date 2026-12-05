"""Date-weighted empirical risks and break-even intervals for affine loss paths."""

import math

import numpy as np


def _positive_weights(weights):
    weights = np.asarray(weights, dtype=float)
    if (
        weights.ndim != 1
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0)
        or not np.any(weights > 0)
    ):
        raise ValueError("Weights must be a finite nonnegative vector with positive mass")
    keep = weights > 0
    normalized = weights[keep] / weights[keep].max()
    return keep, normalized / normalized.sum()


def _finite_vector(values, shape):
    values = np.asarray(values, dtype=float)
    if values.shape != shape or not np.all(np.isfinite(values)):
        raise ValueError("Losses and loadings must be finite and aligned with weights")
    return values


def _sorted_losses(losses, weights):
    order = np.argsort(losses, axis=-1, kind="stable")
    return np.take_along_axis(losses, order, axis=-1), weights[order]


def _sorted_cvar(sorted_losses, sorted_weights, alpha):
    # Allocate exactly the upper tail weight, including a partial cutoff
    # atom. A tied loss gives the same CVaR under any allocation of that atom.
    tail_mass = 1.0 - alpha
    tail_losses = sorted_losses[..., ::-1]
    tail_weights = sorted_weights[..., ::-1]
    previously_allocated = np.cumsum(tail_weights, axis=-1) - tail_weights
    allocation = np.clip(tail_mass - previously_allocated, 0.0, tail_weights)
    return np.sum(tail_losses * (allocation / tail_mass), axis=-1)


def weighted_risk(base, weights, alpha=0.95):
    """Return (mean, VaR, CVaR) with fractional allocation of the cutoff mass."""
    alpha = float(alpha)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    keep, normalized = _positive_weights(weights)
    losses = _finite_vector(base, keep.shape)[keep]
    sorted_losses, sorted_weights = _sorted_losses(losses, normalized)
    cdf = np.cumsum(sorted_weights)
    # Match the original empirical VaR convention at exact CDF boundaries.
    index = min(np.searchsorted(cdf + 1e-14, alpha, side="left"), len(cdf) - 1)
    return (
        float(losses @ normalized),
        float(sorted_losses[index]),
        float(_sorted_cvar(sorted_losses, sorted_weights, alpha)),
    )


def _line_crossings(base, loading, limit):
    i, j = np.triu_indices(len(base), k=1)
    distinct = loading[i] != loading[j]
    i, j = i[distinct], j[distinct]
    with np.errstate(over="ignore"):
        candidates = (base[j] - base[i]) / (loading[i] - loading[j])
    return candidates[(candidates > 0) & (candidates < limit)]


def _cvar_at(points, base, loading, weights):
    with np.errstate(over="raise", invalid="raise"):
        losses = base[None, :] + points[:, None] * loading[None, :]
    return _sorted_cvar(*_sorted_losses(losses, weights), 0.95)


def _linear_root(left, right, left_delta, right_delta):
    # Opposite signs guarantee a root in this bracket. Rescale first so
    # two large finite deltas cannot overflow when calculating the weight.
    scale = max(abs(left_delta), abs(right_delta))
    left_magnitude = abs(left_delta) / scale
    fraction = left_magnitude / (left_magnitude + abs(right_delta) / scale)
    return float(left + (right - left) * fraction)


def cvar_intervals(base_paced, loading_paced, base_fast, loading_fast, weights, limit):
    """Find intervals of strict paced CVaR improvement on the finite domain.

    Inputs are one intercept/loading per matched outcome, where loss is
    intercept + coefficient * loading. Intervals use increasing real
    coefficient values and are represented by their endpoint coordinates.
    Interior crossover endpoints are ties. A domain endpoint may itself
    favor pacing. If a single tie separates two favorable open intervals,
    the intervals remain separate at their shared coordinate.
    """
    limit = float(limit)
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("Require a finite nonnegative coefficient limit")
    keep, normalized = _positive_weights(weights)
    paced, paced_loading, fast, fast_loading = (
        _finite_vector(v, keep.shape)[keep]
        for v in (base_paced, loading_paced, base_fast, loading_fast)
    )
    points = np.unique(np.concatenate((
        [0.0, limit],
        _line_crossings(paced, paced_loading, limit),
        _line_crossings(fast, fast_loading, limit),
    )))
    paced_cvar = _cvar_at(points, paced, paced_loading, normalized)
    fast_cvar = _cvar_at(points, fast, fast_loading, normalized)
    delta = paced_cvar - fast_cvar
    # Near-equal CVaRs at a breakpoint can yield a spurious sign. Treat
    # differences of a few floating-point rounding units as ties.
    scale = np.maximum(np.maximum(np.abs(paced_cvar), np.abs(fast_cvar)), 1.0)
    delta[np.abs(delta) <= 32 * np.finfo(float).eps * scale] = 0.0
    if len(points) == 1:
        return [(0.0, 0.0)] if delta[0] < 0 else []
    intervals = []
    for j in range(len(points) - 1):
        left, right = float(points[j]), float(points[j + 1])
        a, b = delta[j], delta[j + 1]
        if a >= 0 and b >= 0:
            continue
        if a > 0:
            left = _linear_root(left, right, a, b)
        if b > 0:
            right = _linear_root(left, right, a, b)
        if intervals and intervals[-1][1] == left and a < 0:
            intervals[-1] = (intervals[-1][0], right)
        elif left < right:
            intervals.append((left, right))
    return intervals

