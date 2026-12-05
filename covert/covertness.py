"""Detector-agnostic covertness constraint.

Willie observes n i.i.d. samples y = h^H x + n_w. With Gaussian signalling the per-sample
power is lam0 = h^H Z h + s_w^2 without Bob's signal and lam1 = lam0 + |h^H w|^2 with it, so

    D(P0 || P1) = n [ ln(lam1/lam0) + lam0/lam1 - 1 ] = n f(r),   r = lam1/lam0 >= 1.

Pinsker: P_FA + P_MD >= 1 - sqrt(D/2) for every detector, so D <= 2 eps^2 guarantees a total
detection error of at least 1 - eps. f is increasing for r > 1, so the constraint is

    |h^H w|^2 <= c_r (h^H Z h + s_w^2),   c_r = r* - 1,   f(r*) = 2 eps^2 / n_max,

and the worst cases over observation length and noise power are n = n_max and s_w^2 = s_lo^2.
For small eps, c_r ~ 2 eps / sqrt(n_max) (square-root law).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def f_kl(r):
    r = np.asarray(r, float)
    return np.log(r) + 1.0 / r - 1.0


def _f_of_x(x):
    """f(1 + x) computed without cancellation for small x (series below 1e-3)."""
    if x < 1e-3:
        return x ** 2 / 2 - 2 * x ** 3 / 3 + 3 * x ** 4 / 4 - 4 * x ** 5 / 5
    return np.log1p(x) - x / (1 + x)


def c_r(eps: float, n_max: float) -> float:
    """c_r = r* - 1 with f(r*) = 2 eps^2 / n_max."""
    target = 2 * eps ** 2 / n_max
    hi = 1.0
    while _f_of_x(hi) < target:
        hi *= 2
    return brentq(lambda x: _f_of_x(x) / target - 1.0, 0.0, hi, xtol=1e-18, rtol=1e-13)


def r_star(eps: float, n_max: float) -> float:
    return 1.0 + c_r(eps, n_max)


def kl_total(h, w, Z, sw2, n):
    """True KL divergence D(P0||P1) over n samples for a given realised channel h."""
    lam0 = float(np.real(h.conj() @ Z @ h)) + sw2
    lam1 = lam0 + float(np.abs(h.conj() @ w) ** 2)
    return n * float(f_kl(lam1 / lam0))


def pinsker_error_bound(D):
    return max(0.0, 1.0 - np.sqrt(D / 2))


def radiometer_error(rng, lam0, lam1, n, trials=2000):
    """Empirical min_threshold (P_FA + P_MD) of an energy detector with n samples.

    Uses the exact Gamma law of the sample mean of n exponential powers."""
    t0 = rng.gamma(n, lam0 / n, trials)
    t1 = rng.gamma(n, lam1 / n, trials)
    thr = np.sort(np.r_[t0, t1])
    pfa = 1 - np.searchsorted(np.sort(t0), thr, "right") / trials
    pmd = np.searchsorted(np.sort(t1), thr, "right") / trials
    return float(np.min(pfa + pmd))
