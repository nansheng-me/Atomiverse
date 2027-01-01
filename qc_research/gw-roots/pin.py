"""Independent offline arrowhead and analytic pins for the diagonal Dyson equation."""

import json
import math
import platform

import numpy as np


def decks():
    """Small, distinct active poles. No solver, screening or fixture imports."""
    yield "free", -0.375, [], []
    for name, lead in (("split", 0), ("below", 0.049), ("boundary", 0.05), ("above", 0.051)):
        # Fix the level splitting at 2 Ha so the absolute weight lead equals lead.
        yield name, 2 * lead, [0.0], [1 - lead**2]
    yield "shifted", 1, [1], [2**-42]
    yield "scaled", 8e-6, [0], [1e-10]
    yield "clear", -0.5, [-0.4], [0.04]
    yield "cubic", 0.25, [0.12, 0.03], [0.0048, 0.0063]
    yield "minority", 0.0, [-1.0, 1.0], [0.75, 0.75]
    # test_gw.py, TestGW.test_two_levels: D=1, K=5/16, Ω=3/2, 2D/Ω=4/3.
    yield "gamma0", -0.5 - 0.75 + 0.54, [-2.0, 2.0], [4 / 3 * a**2 for a in (0.125, 0.3125)]
    yield "gamma1", 0.5 - 0.3125 + 0.32, [-2.0, 2.0], [4 / 3 * a**2 for a in (0.3125, -0.25)]


def reference(name, h, poles, residues):
    """Project the eigensystem onto the physical orbital, in ascending energy."""
    matrix = np.diag(np.asarray([h, *poles], dtype=np.float64))
    matrix[0, 1:] = matrix[1:, 0] = np.sqrt(residues)
    x, vectors = np.linalg.eigh(matrix)
    z = vectors[0] ** 2
    if len(poles) == 1:
        delta = h - poles[0]
        splitting = math.sqrt(delta**2 + 4 * residues[0])
        signs = np.array([-1, 1])
        analytic_x = (h + poles[0] + signs * splitting) / 2
        analytic_z = (1 + signs * delta / splitting) / 2
        np.testing.assert_allclose([x, z], [analytic_x, analytic_z], rtol=0, atol=1e-14)
    return {
        "case": name,
        "source": "numpy.linalg.eigh, physical projection of the Dyson arrowhead",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "h_Ha": h,
        "poles_Ha": poles,
        "residues_Ha2": residues,
        "energies_Ha": x.tolist(),
        "weights": z.tolist(),
        "moments": [float(z @ x**k) for k in range(3)],
    }


if __name__ == "__main__":
    for deck in decks():
        print(json.dumps(reference(*deck), allow_nan=False))
