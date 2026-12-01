"""
Probability-of-detection (POD) curves for a learned crack detector.

A detector is treated as an inspection method. Each ground-truth crack instance
is a target of known size a (its width, or length). The detector either flags it
(hit) or not (miss). The hit/miss outcomes are fit with a logistic generalised
linear model in log size, following the MIL-HDBK-1823A hit/miss convention:

    P(detect | a) = 1 / (1 + exp(-(b0 + b1 * ln a)))

From the fitted curve we report:
  a50     : size detected with probability 0.50
  a90     : size detected with probability 0.90 (point estimate)
  a90_95  : size at which the one-sided 95% lower confidence bound of the POD
            curve reaches 0.90. This is the number an inspection reliability
            analysis uses, because it is conservative with respect to fit
            uncertainty.

The fit is self-contained (scipy only), so the same code runs on any machine
without statsmodels. Confidence bounds use the delta method on the linear
predictor; bootstrap resampling is provided separately for source-level
intervals, which is what the source-shift experiment reports.

No deep-learning dependency. This module consumes a table of (size, hit) and
knows nothing about images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

Z_95_ONE_SIDED = 1.6448536269514722  # standard normal 95th percentile


@dataclass
class PODFit:
    b0: float                 # intercept
    b1: float                 # slope on ln(size)
    cov: np.ndarray           # 2x2 covariance of (b0, b1)
    n: int                    # number of targets
    n_hits: int               # number detected
    converged: bool

    # ---- the curve ----
    def pod(self, size: np.ndarray | float) -> np.ndarray | float:
        x = np.log(np.asarray(size, dtype=float))
        return _sigmoid(self.b0 + self.b1 * x)

    def _eta_and_se(self, size):
        """Linear predictor and its standard error at given size(s)."""
        x = np.log(np.asarray(size, dtype=float))
        eta = self.b0 + self.b1 * x
        # Var(eta) = [1, x] cov [1, x]^T
        var = (self.cov[0, 0]
               + 2.0 * x * self.cov[0, 1]
               + x * x * self.cov[1, 1])
        return eta, np.sqrt(np.maximum(var, 0.0))

    def pod_lower(self, size, z: float = Z_95_ONE_SIDED):
        """One-sided lower confidence bound on POD at given size(s)."""
        eta, se = self._eta_and_se(size)
        return _sigmoid(eta - z * se)

    # ---- inverse: size at a target POD ----
    def a_at_pod(self, p: float) -> float:
        """Point-estimate size at which POD == p. NaN if slope <= 0."""
        if self.b1 <= 0:
            return float("nan")
        return float(np.exp((_logit(p) - self.b0) / self.b1))

    @property
    def a50(self) -> float:
        return self.a_at_pod(0.50)

    @property
    def a90(self) -> float:
        return self.a_at_pod(0.90)

    def a90_95(self, p: float = 0.90, z: float = Z_95_ONE_SIDED,
               grid: np.ndarray | None = None) -> float:
        """
        Size at which the one-sided 95% lower confidence bound of the POD curve
        first reaches p (default 0.90). Found on a dense size grid. This is the
        MIL-HDBK-1823 a90/95 idea implemented by scanning the lower bound.
        """
        if self.b1 <= 0:
            return float("nan")
        if grid is None:
            lo = self.a_at_pod(0.01)
            hi = self.a_at_pod(0.9999)
            if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
                return float("nan")
            grid = np.exp(np.linspace(np.log(lo), np.log(hi), 4000))
        lower = self.pod_lower(grid, z=z)
        ok = np.where(lower >= p)[0]
        if ok.size == 0:
            return float("nan")   # curve never clears p at 95% lower bound
        return float(grid[ok[0]])


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def _logit(p):
    return np.log(p / (1.0 - p))


def _nll(beta, x, y):
    """Negative log-likelihood of logistic regression; x already = ln(size)."""
    eta = beta[0] + beta[1] * x
    # stable log(1+exp(eta))
    log1pexp = np.logaddexp(0.0, eta)
    return float(np.sum(log1pexp - y * eta))


def _grad(beta, x, y):
    eta = beta[0] + beta[1] * x
    p = _sigmoid(eta)
    r = p - y
    return np.array([np.sum(r), np.sum(r * x)])


def _hessian(beta, x):
    eta = beta[0] + beta[1] * x
    w = _sigmoid(eta) * (1.0 - _sigmoid(eta))
    h00 = np.sum(w)
    h01 = np.sum(w * x)
    h11 = np.sum(w * x * x)
    return np.array([[h00, h01], [h01, h11]])


def fit_pod(size, hit) -> PODFit:
    """
    Fit POD(size) by maximum likelihood. `size` in any consistent unit (px or
    mm); `hit` is 0/1. Returns a PODFit with covariance from the observed
    Fisher information (inverse Hessian at the optimum).
    """
    size = np.asarray(size, dtype=float)
    hit = np.asarray(hit, dtype=float)
    keep = np.isfinite(size) & (size > 0) & np.isfinite(hit)
    size, hit = size[keep], hit[keep]
    if size.size < 3 or hit.sum() == 0 or hit.sum() == hit.size:
        # not enough signal (all hits or all misses) to fit a slope
        return PODFit(float("nan"), float("nan"),
                      np.full((2, 2), np.nan), int(size.size),
                      int(hit.sum()), converged=False)

    x = np.log(size)
    beta0 = np.array([0.0, 1.0])
    res = minimize(_nll, beta0, args=(x, hit), jac=_grad, method="BFGS")
    beta = res.x
    H = _hessian(beta, x)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)
    return PODFit(float(beta[0]), float(beta[1]), cov,
                  int(size.size), int(hit.sum()), converged=bool(res.success))


def bootstrap_a(size, hit, group=None, metric="a90", n_boot=2000,
                seed=20261126, **a_kwargs):
    """
    Bootstrap confidence interval for a POD size metric.

    If `group` is given (e.g. source id or image id), resampling is done at the
    group level, which respects the correlation of targets that share a source
    or an image. This is the same reasoning as the benchmark's source-level
    bootstrap: image- or target-level resampling understates uncertainty.

    metric: "a50", "a90", or "a90_95".
    Returns (point_estimate, lo95, hi95, samples).
    """
    size = np.asarray(size, dtype=float)
    hit = np.asarray(hit, dtype=float)
    rng = np.random.default_rng(seed)

    def compute(s, h):
        f = fit_pod(s, h)
        if metric == "a50":
            return f.a50
        if metric == "a90":
            return f.a90
        if metric == "a90_95":
            return f.a90_95(**a_kwargs)
        raise ValueError(metric)

    point = compute(size, hit)

    if group is None:
        idx = np.arange(size.size)
        samples = []
        for _ in range(n_boot):
            take = rng.choice(idx, size=idx.size, replace=True)
            samples.append(compute(size[take], hit[take]))
    else:
        group = np.asarray(group)
        groups = np.unique(group)
        members = {g: np.where(group == g)[0] for g in groups}
        samples = []
        for _ in range(n_boot):
            chosen = rng.choice(groups, size=groups.size, replace=True)
            take = np.concatenate([members[g] for g in chosen])
            samples.append(compute(size[take], hit[take]))

    samples = np.array([s for s in samples if np.isfinite(s)])
    if samples.size == 0:
        return point, float("nan"), float("nan"), samples
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return point, float(lo), float(hi), samples
