"""Video-level bootstrap confidence intervals and paired significance tests.

Reviewers observed that frames drawn from the same video are not independent
observations, so intervals computed over frame counts understate uncertainty.
Every function here resamples the *video* as the unit, which is the level at
which the corpus provides independent samples.

Provides
  bootstrap_ci        : BCa interval for a statistic of one sample
  paired_bootstrap_ci : BCa interval for the difference between two systems
                        evaluated on the same videos
  paired_permutation_p: exact-style permutation p-value for that difference
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

Statistic = Callable[[np.ndarray], float]


def _jackknife_acceleration(x: np.ndarray, stat: Statistic) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    vals = np.empty(n)
    idx = np.arange(n)
    for i in range(n):
        vals[i] = stat(x[idx != i])
    m = vals.mean()
    num = float(np.sum((m - vals) ** 3))
    den = float(6.0 * (np.sum((m - vals) ** 2) ** 1.5))
    return num / den if den != 0 else 0.0


def _norm_cdf(z: float) -> float:
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation to the normal quantile function."""
    if p <= 0.0:
        return -np.inf
    if p >= 1.0:
        return np.inf
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = np.sqrt(-2 * np.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = np.sqrt(-2 * np.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def bootstrap_ci(values: Sequence[float], stat: Statistic = np.mean,
                 n_boot: int = 10000, alpha: float = 0.05,
                 seed: int = 0) -> Dict[str, float]:
    """Bias-corrected and accelerated (BCa) interval for `stat` over videos."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    if n == 1:
        v = float(stat(x))
        return {"point": v, "lo": v, "hi": v, "n": 1}

    rng = np.random.default_rng(seed)
    theta = float(stat(x))
    boots = np.array([float(stat(x[rng.integers(0, n, n)])) for _ in range(n_boot)])

    prop = float(np.mean(boots < theta))
    prop = min(max(prop, 1.0 / n_boot), 1.0 - 1.0 / n_boot)
    z0 = _norm_ppf(prop)
    a = _jackknife_acceleration(x, stat)

    def adj(q: float) -> float:
        z = _norm_ppf(q)
        denom = 1 - a * (z0 + z)
        if denom == 0:
            denom = 1e-12
        return _norm_cdf(z0 + (z0 + z) / denom)

    lo_q, hi_q = adj(alpha / 2), adj(1 - alpha / 2)
    lo = float(np.quantile(boots, np.clip(lo_q, 0, 1)))
    hi = float(np.quantile(boots, np.clip(hi_q, 0, 1)))
    return {"point": theta, "lo": lo, "hi": hi, "n": n,
            "se": float(np.std(boots, ddof=1))}


def paired_bootstrap_ci(a: Sequence[float], b: Sequence[float],
                        stat: Statistic = np.mean, n_boot: int = 10000,
                        alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """BCa interval for stat(a) - stat(b) with videos resampled jointly.

    `a[i]` and `b[i]` must be the two systems' results on the same video i.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("paired inputs must have equal length")
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    n = len(a)
    if n == 0:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}

    d = a - b
    res = bootstrap_ci(d, stat, n_boot, alpha, seed)
    res["stat_a"] = float(stat(a))
    res["stat_b"] = float(stat(b))
    res["significant_at_alpha"] = bool(res["lo"] > 0 or res["hi"] < 0)
    return res


def paired_permutation_p(a: Sequence[float], b: Sequence[float],
                         n_perm: int = 10000, seed: int = 0) -> float:
    """Two-sided p-value for a paired difference by sign-flip permutation."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = (a - b)[ok]
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(float(np.mean(d)))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        signs = rng.integers(0, 2, n) * 2 - 1
        if abs(float(np.mean(d * signs))) >= obs:
            count += 1
    return (count + 1) / (n_perm + 1)


def format_ci(d: Dict[str, float], pct: bool = False, digits: int = 3) -> str:
    """Render an interval as 'point [lo, hi]' for direct use in a table."""
    k = 100.0 if pct else 1.0
    if np.isnan(d.get("point", float("nan"))):
        return "n/a"
    return (f"{d['point']*k:.{digits}f} "
            f"[{d['lo']*k:.{digits}f}, {d['hi']*k:.{digits}f}]")
