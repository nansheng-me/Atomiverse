"""Independent PySCF FCI pin for the real Hubbard triangle, emitted as JSON."""

import json
from math import cos, sin

import numpy as np
import pyscf
from pyscf import fci
from scipy.linalg import eigh

a, b = 0.37, -0.61
ROTATION = np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]]) @ np.array(
    [[1, 0, 0], [0, cos(b), -sin(b)], [0, sin(b), cos(b)]]
)


def reference(delta: float) -> dict:
    """Solve in the site basis once, then rotate the CI by determinant minors."""
    h = np.array([[delta, -1.0, -1.0], [-1.0, 0.0, -1.0], [-1.0, -1.0, 0.0]])
    eri = np.zeros((3, 3, 3, 3))
    for i in range(3):
        eri[i, i, i, i] = 5.0
    electrons = (1, 1)
    energies, roots = fci.direct_spin1.FCISolver().kernel(
        h, eri, 3, electrons, nroots=2, pspace_size=9, davidson_only=False
    )
    rotated = fci.addons.transform_ci_for_orbital_rotation(roots[0], 3, electrons, ROTATION)
    result = {"delta": delta, "energies": energies.tolist()}
    for name, basis, ci in (
        ("site", np.eye(3), roots[0]),
        ("rotated", ROTATION, rotated),
    ):
        density = fci.direct_spin1.make_rdm1(ci, 3, electrons)
        negative, vectors = eigh(-density)
        blocks = []
        first = 0
        while first < 3:
            size = np.count_nonzero(np.abs(negative[first:] - negative[first]) <= 1e-10)
            v = vectors[:, first : first + size]
            blocks.append({"rank": int(size), "projector": (v @ v.T).tolist()})
            first += size
        result[name] = {
            "basis": basis.tolist(),
            "density": density.tolist(),
            "occupations": (-negative).tolist(),
            "blocks": blocks,
        }
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "pyscf": pyscf.__version__,
                "model": "CAS(2,3) Hubbard triangle, hopping -1, U=5, offset on site 0",
                "cases": [reference(delta) for delta in (0.0, 0.4)],
            },
            allow_nan=False,
        )
    )
