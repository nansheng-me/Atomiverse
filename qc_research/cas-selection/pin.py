"""Generate the offline CAS(4,4) reference with PySCF 2.15.1 and NumPy."""

import json
import math

import numpy as np
import pyscf
from pyscf.fci import cistring, direct_spin1, selected_ci


def reference():
    """Diagonalize the entire fixed-spin Hamiltonian and project each fresh selection."""
    n, occ = 4, 2
    electrons = (occ, occ)
    h = np.diag([-2.0, -1.0, 1.0, 2.0])
    factor = np.zeros((n, n))
    factor[occ:, :occ] = np.array([[4, 2], [1, 3]]) / 8
    factor[:occ, occ:] = factor[occ:, :occ].T
    g = np.multiply.outer(factor, factor)
    masks = cistring.make_strings(range(n), occ)
    size = len(masks) ** 2
    addresses, matrix = direct_spin1.pspace(h, g, n, electrons, np=size)
    np.testing.assert_array_equal(np.sort(addresses), np.arange(size))
    energies, vectors = np.linalg.eigh(matrix)
    ground = vectors[:, 0]
    gap = energies[1] - energies[0]
    residual = np.linalg.norm(matrix @ ground - energies[0] * ground)
    if not (gap > 1e-8 and residual <= 1e-11 and abs(ground @ ground - 1) <= 1e-12):
        raise ValueError("Unresolved or inaccurate ground state")
    coefficients = np.empty(size)
    coefficients[addresses] = ground
    coefficients = coefficients.reshape(len(masks), len(masks))

    eri = direct_spin1.absorb_h1e(h, g, n, electrons, fac=0.5)
    solver = selected_ci.SelectedCI()
    solver.ci_coeff_cutoff = 0.0
    seed = selected_ci.as_SCIvector(np.ones((1, 1)), (masks[:1], masks[:1]))
    projections = []
    for cutoff in [1 / 4, 1 / 8, 3 / 32, 1 / 16, 1 / 32, 1 / 64, 0.0]:
        solver.select_cutoff = cutoff
        strings = solver.enlarge_space(seed, eri, n, electrons)._strs
        restricted = selected_ci.from_fci(coefficients, strings, n, electrons)
        weights = np.square(np.asarray(restricted))
        recovered = math.fsum(weights.flat)
        projections.append(
            {
                "cutoff": cutoff,
                "alpha": strings[0].tolist(),
                "beta": strings[1].tolist(),
                "count": weights.size,
                "weights": weights.tolist(),
                "recovered": recovered,
                "missing": 1 - recovered,
            }
        )
    return {
        "pyscf": pyscf.__version__,
        "numpy": np.__version__,
        "h": h.tolist(),
        "factor": factor.tolist(),
        "occ": occ,
        "masks": masks.tolist(),
        "energy_ha": energies[0],
        "gap_ha": gap,
        "residual_ha": residual,
        "coefficients": coefficients.tolist(),
        "projections": projections,
    }


if __name__ == "__main__":
    print(json.dumps(reference(), indent=2, allow_nan=False))
