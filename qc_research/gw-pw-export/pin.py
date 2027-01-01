"""Independent dense Fourier projection for cosine_problem in test_davidson.cpp."""

import json
import platform

import numpy as np
import scipy
from scipy.linalg import eigh

H = np.arange(-8, 8)
KX = 0.17
V0, COS, SIN = -0.2, 0.3, 0.4


def dense(h=H):
    """Integrate normalized Bloch waves against the constant, cosine and sine."""
    delta = np.subtract.outer(h, h)
    z = (COS - 1j * SIN) / 2
    matrix = np.diag(0.5 * (h + KX) ** 2 + V0) + z * (delta == 1) + z.conjugate() * (delta == -1)
    np.testing.assert_array_equal(matrix, matrix.conj().T)
    return matrix


def defects(matrix, energies, columns):
    """Measure the two eigenpairs independently by dense multiplication."""
    gram = columns.conj().T @ columns
    return {
        "norm_defects": np.abs(gram.diagonal() - 1).tolist(),
        "overlap": float(abs(gram[0, 1])),
        "residuals_Ha": np.linalg.norm(matrix @ columns - columns * energies, axis=0).tolist(),
    }


if __name__ == "__main__":
    matrix = dense()
    energies, columns = eigh(matrix)
    energies, columns = energies[:2], columns[:, :2]
    scaled = columns * [2, 1]
    shifted = np.add(energies, [1e-3, 0])
    record = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "h": H.tolist(),
        "kx_per_bohr": KX,
        "lengths_bohr": [2 * np.pi, 1, 1],
        "constant_cos_sin_Ha": [V0, COS, SIN],
        "energies_Ha": energies.tolist(),
        "original": defects(matrix, energies, columns),
        "shift_first_0.001_Ha": defects(matrix, shifted, columns),
        "double_first_column": defects(matrix, energies, scaled),
    }
    print(json.dumps(record, allow_nan=False))
