"""Independent hydrogen radial law and normalized Gaussian transition pins."""

import json
from math import dist, exp, log, pi

import numpy as np
from scipy.stats import gamma, multivariate_normal


def reference():
    """Return one JSON-ready record after checking SciPy against closed forms."""
    radial = gamma(3, scale=0.5)
    moments = [radial.mean(), radial.moment(2), radial.cdf(1)]
    np.testing.assert_allclose(moments, [1.5, 3, 1 - 5 * exp(-2)], atol=2e-13, rtol=0)

    h = 0.5
    gaussian = multivariate_normal(mean=np.zeros(3), cov=h * np.eye(3))
    pairs = []
    # x, y, specified proposal means, radial change, exact log ratio
    for x, y, mx, my, dr, expected in (
        ((0.5, 0, 0), (0, 1.5, 0), (0, 0, 0), (0, 1, 0), 1, -1),
        ((0, 0, 0), (1, 0, 0), (0, 0, 0), (0.5, 0, 0), 1, -1.25),
        ((1 / 16, 0, 0), (1, 0, 0), (-3 / 16, 0, 0), (0.5, 0, 0), 15 / 16, -21 / 32),
    ):
        forward = gaussian.logpdf(np.subtract(y, mx))
        reverse = gaussian.logpdf(np.subtract(x, my))
        ratio = -2 * dr + reverse - forward
        # At h = 1/2 the log density is -3/2 log(pi) minus squared distance.
        normalization = -1.5 * log(pi)
        np.testing.assert_allclose(
            [forward, reverse, ratio],
            [
                normalization - dist(y, mx) ** 2,
                normalization - dist(x, my) ** 2,
                expected,
            ],
            atol=2e-13,
            rtol=0,
        )
        pairs.append(
            {
                "x": x,
                "y": y,
                "mean_x": mx,
                "mean_y": my,
                "log_forward": forward,
                "log_reverse": reverse,
                "log_ratio": ratio,
            }
        )
    return {"mean_r": moments[0], "mean_r2": moments[1], "cdf_1": moments[2], "h": h, "delta": 1 / 8, "pairs": pairs}


if __name__ == "__main__":
    print(json.dumps(reference(), allow_nan=False))
