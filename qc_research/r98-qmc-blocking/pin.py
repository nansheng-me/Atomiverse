"""Independent finite-chain references for a stationary, unit-variance AR(1)."""

import math
import operator
from fractions import Fraction

import numpy as np
from scipy.linalg import toeplitz

CORRELATIONS = (-0.6, 0.0, 0.6)
LENGTHS = (1, 2, 7, 64, 512)


def mean_variance(n, rho):
    """Sum the signed covariance diagonals, counting both orders of each pair."""
    # Keep fixed-width counts and narrow correlations out of the arithmetic.
    n = operator.index(n)
    rho = np.asarray(rho).item()
    # Pair adjacent samples. Each sum has variance 2(1+rho), and
    # sums h pairs apart have covariance (1+rho)^2 rho^(2h-1).
    m, odd = divmod(n, 2)
    between = math.fsum((m - h) * rho ** (2 * h - 1) for h in range(1, m))
    variance = 2 * (1 + rho) * (m + (1 + rho) * between)
    if odd:
        # The last sample has unit variance and covaries with every pair.
        variance += 1 + 2 * (1 + rho) * math.fsum(rho ** (2 * h + 1) for h in range(m))
    return variance / n**2


def dense_reference(n, rho):
    """Return the population covariance matrix and variance of its uniform average."""
    # Sum every entry before rounding. Near rho = -1 even rounding the
    # individual powers can overwhelm the variance of the uniform mean.
    n = operator.index(n)
    num, den = np.asarray(rho).item().as_integer_ratio()
    scale = den ** (n - 1)
    column = [scale]
    for _ in range(1, n):
        column.append(column[-1] // den * num)
    lags = toeplitz(np.arange(n))
    total = np.array(column, dtype=object)[lags].sum()
    covariance = np.array([entry / scale for entry in column])[lags]
    return covariance, total / (scale * n**2)


def dense_blocking(samples, b):
    """Apply the dense centering projector to unnormalized block sums."""
    samples = np.asarray(samples, dtype=object)
    m, n = samples.shape
    # Unsigned NumPy counts would promote the signed projector to float64.
    b = operator.index(b)
    k = n // b
    # Project exact rational block sums independently of the estimator.
    projector = k * np.eye(k, dtype=int) - 1
    deviations = np.empty((m, k), dtype=np.longdouble)
    for i, row in enumerate(samples):
        values = (
            Fraction(*x.as_integer_ratio()) if isinstance(x, (float, np.floating)) else operator.index(x) for x in row
        )
        sums = np.fromiter(values, dtype=object).reshape(k, b).sum(axis=1)
        deviations[i] = sums @ projector
    deviations /= n
    q = np.sum(deviations**2, axis=1) / (k * (k - 1))
    single = float(np.sqrt(q.mean()))
    return q.astype(np.float64), single, single / math.sqrt(m)


if __name__ == "__main__":
    for rho in CORRELATIONS:
        for n in LENGTHS:
            _, dense = dense_reference(n, rho)
            analytic = mean_variance(n, rho)
            np.testing.assert_allclose(dense, analytic, rtol=1e-13, atol=1e-15)
            print(f"{rho=} {n=} V_lag={analytic:.17g} V_dense={dense:.17g} SE={math.sqrt(dense):.17g}")
            for b in range(1, n // 2 + 1):
                if n % b == 0:
                    expected = (mean_variance(b, rho) - dense) / (n // b - 1)
                    print(f"  {b=} E[Q]={expected:.17g} variance_bias={expected / dense - 1:+.6%}")
