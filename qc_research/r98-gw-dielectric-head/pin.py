"""Independent dense reference for the signed static dielectric model."""

import numpy as np

POINTS = (2.0**-4, 2.0**-5, 2.0**-6, 2.0**-12, 2.0**-20, -(2.0**-4), -(2.0**-20), 0.0)


def dense(q):
    """Return the dielectric and its full inverse, with q=0 denoting 0+."""
    sign = -1 if q < 0 else 1
    q = float(q)
    a = np.array([[sign * (1 + q * q), sign / 2], [0.5, 0.25], [0.25j, 0.5]])
    e = np.eye(3) + sum(np.outer(t, t.conj()) for t in a.T)
    return e, np.linalg.inv(e)


if __name__ == "__main__":
    for q in POINTS:
        e, g = dense(q)
        print(q, e[:, 0].tolist(), 1 / g[0, 0], g[:, 0].tolist(), g[0, 1:].tolist())
