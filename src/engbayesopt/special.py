"""Normal distribution functions written in plain Python/NumPy so that the core library has no SciPy
dependency: cumulative distribution function (via ``math.erfc``), density, log-CDF and Mills ratio
(with asymptotic left-tail expansions to avoid underflow/cancellation), and inverse CDF (Wichura's
AS 241, accurate to ~1e-16).

>>> from engbayesopt import special as sf
>>> round(sf.norm_ppf(0.975), 10)
1.9599639845
>>> round(sf.norm_cdf(1.959963984540054), 6)
0.975
"""

from __future__ import annotations

import math

import numpy as np

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_cdf_scalar(x: float) -> float:
    return 0.5 * math.erfc(-x * _INV_SQRT2)


def norm_cdf(x):
    """Standard normal distribution function Phi(x), via ``math.erfc`` (accurate in both tails)."""
    arr = np.asarray(x, float)
    if arr.ndim == 0:
        return _norm_cdf_scalar(float(arr))
    out = np.fromiter((0.5 * math.erfc(-v * _INV_SQRT2) for v in arr.flat), float, count=arr.size)
    return out.reshape(arr.shape)


def norm_pdf(x):
    """Standard normal density phi(x)."""
    arr = np.asarray(x, float)
    out = np.exp(-0.5 * arr * arr) * _INV_SQRT_2PI
    return float(out) if arr.ndim == 0 else out


def _mills_inv_cf(x: float) -> float:
    """Laplace's continued fraction for Phi(x) / phi(x), exact to float64 for x <= -5."""
    t = -x
    v = 0.0
    for k in range(50, 0, -1):
        v = k / (t + v)
    return 1.0 / (t + v)


def _log_norm_cdf_scalar(x: float) -> float:
    if x >= -5.0:
        return math.log(_norm_cdf_scalar(x))
    return -0.5 * x * x - _LOG_SQRT_2PI + math.log(_mills_inv_cf(x))


def log_norm_cdf(x):
    """Logarithm of the standard normal CDF log Phi(x), accurate in the far left tail."""
    arr = np.asarray(x, float)
    if arr.ndim == 0:
        return _log_norm_cdf_scalar(float(arr))
    out = np.fromiter((_log_norm_cdf_scalar(float(v)) for v in arr.flat), float, count=arr.size)
    return out.reshape(arr.shape)


def _mills_ratio_scalar(x: float) -> float:
    """Inverse Mills ratio phi(x) / Phi(x), accurate even for large negative x."""
    if x >= -5.0:
        p = _norm_cdf_scalar(x)
        return math.exp(-0.5 * x * x) * _INV_SQRT_2PI / p
    return 1.0 / _mills_inv_cf(x)


def mills_ratio(x):
    """Inverse Mills ratio phi(x) / Phi(x), stable for large negative x."""
    arr = np.asarray(x, float)
    if arr.ndim == 0:
        return _mills_ratio_scalar(float(arr))
    out = np.fromiter((_mills_ratio_scalar(float(v)) for v in arr.flat), float, count=arr.size)
    return out.reshape(arr.shape)


def _ppf_scalar(p: float) -> float:
    if not 0.0 < p < 1.0:
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        raise ValueError("p must lie in [0, 1]")
    q = p - 0.5
    if abs(q) <= 0.425:  # central region, AS 241 PPND16
        r = 0.180625 - q * q
        num = (
            (
                (
                    (
                        ((2509.0809287301226727 * r + 33430.575583588128105) * r + 67265.770927008700853) * r
                        + 45921.953931549871457
                    )
                    * r
                    + 13731.693765509461125
                )
                * r
                + 1971.5909503065514427
            )
            * r
            + 133.14166789178437745
        ) * r + 3.387132872796366608
        den = (
            (
                (
                    (
                        ((5226.495278852545925 * r + 28729.085735721942674) * r + 39307.89580009271061) * r
                        + 21213.794301586595867
                    )
                    * r
                    + 5394.1960214247511077
                )
                * r
                + 687.1870074920579083
            )
            * r
            + 42.313330701600911252
        ) * r + 1.0
        return q * num / den
    r = p if q < 0 else 1.0 - p
    r = math.sqrt(-math.log(r))
    if r <= 5.0:
        r -= 1.6
        num = (
            (
                (
                    (
                        ((7.7454501427834140764e-4 * r + 0.0227238449892691845833) * r + 0.24178072517745061177) * r
                        + 1.27045825245236838258
                    )
                    * r
                    + 3.64784832476320460504
                )
                * r
                + 5.7694972214606914055
            )
            * r
            + 4.6303378461565452959
        ) * r + 1.42343711074968357734
        den = (
            (
                (
                    (
                        ((1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r + 0.0151986665636164571966) * r
                        + 0.14810397642748007459
                    )
                    * r
                    + 0.68976733498510000455
                )
                * r
                + 1.6763848301838038494
            )
            * r
            + 2.05319162663775882187
        ) * r + 1.0
    else:
        r -= 5.0
        num = (
            (
                (
                    (
                        ((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r
                        + 0.026532189526576123093
                    )
                    * r
                    + 0.29656057182850489123
                )
                * r
                + 1.7848265399172913358
            )
            * r
            + 5.4637849111641143699
        ) * r + 6.6579046435011037772
        den = (
            (
                (
                    (
                        ((2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r
                        + 7.868691311456132591e-4
                    )
                    * r
                    + 0.0148753612908506148525
                )
                * r
                + 0.13692988092273580531
            )
            * r
            + 0.59983220655588793769
        ) * r + 1.0
    val = num / den
    return -val if q < 0 else val


def norm_ppf(p):
    """Inverse of the standard normal distribution function (Wichura 1988, AS 241; relative error ~1e-16)."""
    arr = np.asarray(p, float)
    if arr.ndim == 0:
        return _ppf_scalar(float(arr))
    out = np.fromiter((_ppf_scalar(float(v)) for v in arr.flat), float, count=arr.size)
    return out.reshape(arr.shape)
