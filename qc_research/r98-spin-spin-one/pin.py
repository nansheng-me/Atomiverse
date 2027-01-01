"""Independent Cartesian spin-1 reference for the finite AKLT chain."""

import json
import operator

import numpy as np
from scipy.linalg import eigvalsh


def dense_spectra(n):
    """Return all energies for the open chain and then the ring."""
    n = operator.index(n)
    if n < 3:
        raise ValueError("A ring needs at least three distinct sites")
    identity = np.eye(9)
    swap = identity.reshape(3, 3, 3, 3).swapaxes(0, 1).reshape(9, 9)
    trace = np.eye(3).ravel()
    projector = (identity + swap) / 2 - np.outer(trace, trace) / 3
    bond = np.kron(projector, np.eye(3 ** (n - 2))).reshape((3,) * (2 * n))
    total = np.zeros_like(bond)
    spectra = {}
    for i in range(n):
        j = (i + 1) % n
        total += np.moveaxis(bond, (0, 1, n, n + 1), (i, j, n + i, n + j))
        if i >= n - 2:
            matrix = total.reshape(3**n, 3**n)
            np.testing.assert_array_equal(matrix, matrix.T)
            boundary = "open" if i == n - 2 else "periodic"
            spectra[boundary] = eigvalsh(matrix, driver="evr")
    return spectra


if __name__ == "__main__":
    for size in (4, 5, 6):
        for boundary, energies in dense_spectra(size).items():
            zeros = int(np.count_nonzero(abs(energies) <= 1e-11))
            if energies[0] < -1e-11 or zeros != (4 if boundary == "open" else 1):
                raise ValueError(f"Unexpected ground space for {size} sites, {boundary}")
            print(
                json.dumps(
                    {
                        "size": size,
                        "boundary": boundary,
                        "normalization": "one unit per spin-2 projector",
                        "zero_count": zeros,
                        "gap": float(energies[zeros] - energies[0]),
                    },
                    allow_nan=False,
                )
            )
