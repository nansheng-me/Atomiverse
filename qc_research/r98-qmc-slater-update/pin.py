"""Independent signed Vandermonde and dense references for the Slater replay."""

import json
import math
import platform
from fractions import Fraction
from itertools import combinations

import numpy as np
import scipy

START = (-1.0, 0.0, 1.0)
SEED = 98
TINY = 2.0**-28


def vandermonde(x):
    """Keep the particle order so that odd permutations change sign."""
    return math.prod(b - a for a, b in combinations(x, 2))


def _dense_det(x):
    """Expand the first row with exact entries, including the squared coordinates."""
    a, b, c = map(Fraction, x)
    return float((b * c**2 - c * b**2) - a * (c**2 - b**2) + a**2 * (c - b))


def proposal(x, i, position, uniform):
    """Recompute both determinants and the trial inverse from coordinates alone."""
    trial = list(x)
    trial[i] = position
    candidate = np.vander(trial, increasing=True)
    old, new = _dense_det(x), _dense_det(trial)
    exact = vandermonde(trial)
    ratio = new / old
    analytic_ratio = exact / vandermonde(x)
    accepted = uniform < min(1.0, ratio**2)
    assert accepted == (uniform < min(1.0, analytic_ratio**2))
    inverse = residual = None
    if exact != 0:
        identity = np.eye(len(x))
        b = np.linalg.solve(candidate, identity)
        inverse = b.tolist()
        residual = max(float(np.linalg.norm(product - identity, np.inf)) for product in (candidate @ b, b @ candidate))
    return {
        "x": x,
        "particle": i,
        "position": position,
        "uniform": uniform,
        "det": old,
        "trial_det": new,
        "analytic_det": exact,
        "ratio": ratio,
        "analytic_ratio": analytic_ratio,
        "accepted": -4 <= position <= 4 and accepted,
        "trial_inverse": inverse,
        "residual": residual,
    }


def _replay(moves):
    """Advance coordinates using only the reference decisions."""
    x = START
    for i, shift, uniform in moves:
        position = x[i] + shift
        step = proposal(x, i, position, uniform)
        yield step
        if step["accepted"]:
            x = (*x[:i], position, *x[i + 1 :])


def replay():
    """Draw each displacement before its uniform in the seeded walk."""
    rng = np.random.default_rng(SEED)
    return _replay((k % 3, float(rng.choice([-0.125, 0.125])), rng.random()) for k in range(64))


def clustered_replay():
    """Bring particles together near the left wall, then separate them."""
    particles = [0] * 22 + [1, 2] * 20 + [1] * 9 + [2] * 15
    moves = [(i, -0.125, 0.0) for i in particles]
    return _replay([*moves, (2, 0.125, 0.0), (1, 0.125, 0.0)])


if __name__ == "__main__":
    cases = {
        "sign_accept": proposal(START, 0, 0.5, 1 / 128),
        "sign_reject": proposal(START, 0, 0.5, 1 / 32),
        "node": proposal(START, 0, 0.0, 0.0),
        "tiny_accept": proposal(START, 0, TINY, 0.0),
        "tiny_reject": proposal(START, 0, TINY, 0.5),
        "near_minus_one": proposal(START, 2, -1 + TINY, 2.0**-58 * (1 - TINY)),
        "grid_tie": proposal((-0.875, 0.125, 1.125), 0, -0.75, (105 / 128) ** 2),
        "recovery": proposal((2.0**-23, 0.0, 1.0), 0, -0.875, 0.0),
        "restore": proposal((TINY, 0.0, 1.0), 0, -1.0, 0.5),
    }
    print(
        json.dumps(
            {
                "model": "three labeled same-spin particles, rows (1,x,x^2), [-4,4] step 1/8, separate off-grid stress",
                "seed": SEED,
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
                "cases": cases,
                "steps": list(replay()),
                "clustered": list(clustered_replay()),
            },
            allow_nan=False,
        )
    )
