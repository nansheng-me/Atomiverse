"""Generate the bulk diagonal with PySCF, independently of the CPU split."""

import json

import numpy as np
import pyscf
from pyscf.pbc import gto, tools


def main():
    cell = gto.Cell()
    cell.unit = "Bohr"
    cell.a = np.array([[7.0, 0.6, 0.2], [0.0, 8.0, 1.0], [0.0, -0.3, 9.0]])
    cell.dimension = 3
    cell.mesh = [17, 17, 17]
    labels = np.array([[1, -2, 1], [0, 0, -1], [-1, 0, 0], [0, 0, 0], [0, 0, 1], [-1, 2, -1], [1, 0, 0]])
    index = labels.tolist().index([0, 0, 0])
    vectors = cell.get_abs_kpts(labels)
    oblique = np.array([0.125, -0.2, 0.075])
    shifts = {"gamma": np.zeros(3), "plus": oblique, "minus": -oblique}
    for name, direction in (("axial", np.array([1, 0, 0])), ("oblique", oblique)):
        unit = direction / np.linalg.norm(cell.get_abs_kpts(direction))
        for exponent in (4, 8, 10, 12):
            shifts[f"{name}_1e-{exponent}"] = unit * 10.0**-exponent

    cases = {}
    for name, fractional in shifts.items():
        q = cell.get_abs_kpts(fractional)
        # get_coulG ignores k when sum(abs(k)) <= 1e-9. Shift Gv explicitly.
        diagonal = tools.get_coulG(cell, k=np.zeros(3), Gv=vectors + q, exx=False, omega=0, wrap_around=False)
        if abs(q).sum() > 1e-9:
            ordinary = tools.get_coulG(cell, k=q, Gv=vectors, exx=False, omega=0, wrap_around=False)
            np.testing.assert_array_equal(diagonal, ordinary)
        cases[name] = {
            "fractional": fractional.tolist(),
            "q": q.tolist(),
            "diagonal": diagonal.tolist(),
            "head": float(diagonal[index]) if q.any() else None,
        }

    data = {
        "pyscf": pyscf.__version__,
        "gamma_convention": "get_coulG omits the zero mode (0.0). The divergent head is null.",
        "lattice_bohr": cell.a.tolist(),
        "labels": labels.tolist(),
        "G": vectors.tolist(),
        "index": index,
        "cases": cases,
    }
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
