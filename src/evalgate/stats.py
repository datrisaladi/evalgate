"""Statistical building blocks. All functions are pure and seedable.

Differences are always candidate minus baseline, oriented so that positive
means better.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps

_CHUNK_CELLS = 4_000_000  # bounds memory of resampling matrices


def mcnemar_exact(losses: int, wins: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    n = losses + wins
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * sps.binom.cdf(min(losses, wins), n, 0.5)))


def paired_binary_ci(losses: int, wins: int, n: int, alpha: float = 0.05):
    """Bonett-Price adjusted Wald interval for a paired difference in proportions.

    A bootstrap collapses to zero width when no pair disagrees. This interval
    stays honest there, which matters because a narrow interval means PASS.
    """
    p_loss, p_win = (losses + 1) / (n + 2), (wins + 1) / (n + 2)
    d = p_win - p_loss
    half = sps.norm.ppf(1 - alpha / 2) * math.sqrt((p_loss + p_win - d * d) / (n + 2))
    return max(-1.0, d - half), min(1.0, d + half)


def clustered_binary_ci(diffs, alpha: float = 0.05):
    """Bonett-Price style interval for per-example mean differences in [-1, 1].

    Adds one pseudo-example at +1 and one at -1, as Bonett-Price does, and
    equals `paired_binary_ci` when every example has a single trial.
    """
    diffs = np.asarray(diffs, dtype=float)
    m = diffs.size + 2
    d = diffs.sum() / m
    var = (np.square(diffs).sum() + 2) / m - d * d
    half = sps.norm.ppf(1 - alpha / 2) * math.sqrt(var / m)
    return float(max(-1.0, d - half)), float(min(1.0, d + half))


def _chunks(total: int, n: int):
    size = max(1, _CHUNK_CELLS // max(n, 1))
    while total > 0:
        yield min(size, total)
        total -= size


def bootstrap_ci(diffs, alpha: float = 0.05, resamples: int = 5000, rng=None):
    """Percentile bootstrap interval for the mean of per-example differences.

    With repeated trials the caller passes per-example mean differences, so
    whole examples are resampled. That is the cluster bootstrap with equal
    weight per example.
    """
    diffs = np.asarray(diffs, dtype=float)
    rng = rng or np.random.default_rng(0)
    n = diffs.size
    means = [diffs[rng.integers(0, n, size=(k, n), dtype=np.int32)].mean(axis=1)
             for k in _chunks(resamples, n)]
    lo, hi = np.quantile(np.concatenate(means), [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def permutation_test(diffs, resamples: int = 5000, rng=None) -> float:
    """Two-sided paired sign-flip permutation p-value for a zero mean difference.

    Enumerates every sign pattern when 12 or fewer differences are non-zero.
    """
    diffs = np.asarray(diffs, dtype=float)
    nz = diffs[diffs != 0]
    if nz.size == 0:
        return 1.0
    observed = abs(nz.sum())
    tol = 1e-9 * np.abs(nz).sum()
    if nz.size <= 12:
        patterns = (np.arange(2 ** nz.size)[:, None] >> np.arange(nz.size)) & 1
        sums = (patterns * 2 - 1) @ nz
        return float(np.mean(np.abs(sums) >= observed - tol))
    rng = rng or np.random.default_rng(0)
    hits = 0
    for k in _chunks(resamples, nz.size):
        flips = rng.integers(0, 2, size=(k, nz.size), dtype=np.int8)
        sums = 2.0 * (flips @ nz) - nz.sum()
        hits += int(np.count_nonzero(np.abs(sums) >= observed - tol))
    return (hits + 1) / (resamples + 1)


def holm(pvalues):
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(pvalues, dtype=float)
    out = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (p.size - rank) * p[i]))
        out[i] = running
    return out.tolist()


def decide(diff, ci_low, p_adjusted, margin, alpha, n, min_examples):
    """Return PASS, FAIL or INCONCLUSIVE for one metric.

    PASS: the interval rules out a regression as large as the margin.
    FAIL: a regression is statistically significant and PASS does not hold.
    """
    if n >= min_examples and ci_low > -margin:
        return "PASS"
    if diff < 0 and p_adjusted < alpha:
        return "FAIL"
    return "INCONCLUSIVE"


# ---- planning -------------------------------------------------------------

def mcnemar_power(n: int, effect: float, discordant: float, alpha: float = 0.05) -> float:
    """Exact probability that a true drop of `effect` is flagged as a regression."""
    if not 0 < effect <= discordant <= 1:
        raise ValueError("need 0 < effect <= discordant <= 1")
    p_loss = (discordant + effect) / (2 * discordant)
    m = np.arange(0, n + 1)
    weight = sps.binom.pmf(m, n, discordant)
    keep = weight > 1e-12
    m, weight = m[keep], weight[keep]
    # Largest win count that is still significant for m discordant pairs.
    crit = sps.binom.ppf(alpha / 2, m, 0.5).astype(int)
    crit = np.where(2 * sps.binom.cdf(crit, m, 0.5) < alpha, crit, crit - 1)
    return float(np.sum(weight * sps.binom.cdf(crit, m, 1 - p_loss)))


def numeric_power(n: int, effect: float, sd: float, alpha: float = 0.05) -> float:
    """Normal-theory (noncentral t) power for a paired mean difference."""
    if n < 2:
        return 0.0
    crit = sps.t.ppf(1 - alpha / 2, n - 1)
    return float(sps.nct.sf(crit, n - 1, effect / sd * math.sqrt(n)))


def smallest_n(power_fn, target: float, limit: int = 200_000) -> int | None:
    """Smallest n found by doubling then bisection.

    Exact binomial power is slightly saw-toothed, so the answer can be off by
    a few examples.
    """
    hi = 4
    while power_fn(hi) < target:
        hi *= 2
        if hi > limit:
            return None
    lo = hi // 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if power_fn(mid) >= target else (mid, hi)
    return hi


def n_to_pass(sd: float, margin: float, alpha: float, power: float = 0.8) -> int | None:
    """Approximate n needed to PASS with the given power when nothing changed."""
    if margin <= 0 or sd <= 0:
        return None
    z = sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)
    return math.ceil((z * sd / margin) ** 2)
