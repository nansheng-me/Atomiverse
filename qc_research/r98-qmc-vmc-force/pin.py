"""Independent hydrogen energy derivatives from integrated radial moments."""

import numpy as np
from scipy.special import roots_laguerre
from scipy.stats import sem


def block_moments(a, radii, block_size):
    """Evaluate the derivative and SE from raw moments on complete sample blocks."""
    r = radii.reshape(-1, block_size)
    # The cross moment of r and 1/r is exactly one.
    excess = r.mean(axis=1) * (1.0 / r).mean(axis=1) - 1
    g = 2 * (a - 1) * block_size / (block_size - 1) * excess
    return float(g.mean()), float(sem(g))


if __name__ == "__main__":
    np.testing.assert_allclose(block_moments(1.25, np.arange(1.0, 5.0), 2), [7 / 96, 5 / 96], rtol=0, atol=1e-15)
    # With x = 2ar, M_k = integral x**k exp(-x) dx = k! on [0, infinity).
    x, w = roots_laguerre(2)
    m1, m2 = w @ x, w @ (x * x)
    np.testing.assert_allclose([m1, m2], [1, 2], rtol=0, atol=1e-13)
    coulomb = 2 * m1 / m2
    for a in (0.75, 1.0, 1.25):
        # Integration by parts gives T = a**2 / 2 and V = -2a M_1 / M_2.
        exact = a - 1
        derivative = a - coulomb
        np.testing.assert_allclose(derivative, exact, rtol=0, atol=1e-13)
        print(f"a={a} E={a * a / 2 - a * coulomb} quadrature={derivative} pin={exact}")
