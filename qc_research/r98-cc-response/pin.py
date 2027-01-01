"""Independent full-CI and complex-step reference for the Hubbard dimer."""

import json

import numpy as np
import pyscf
import scipy
from pyscf.fci import direct_spin1
from scipy.linalg import eigh, expm

H1 = np.array([[-0.5, -0.8], [-0.8, 0.5]])
U = 1.5
V = np.array([1.0, -2.0, 0.5])
W = np.array([-0.25, 0.75, 1.0])
TRIAL = np.array([0.21, -0.13, 0.09])
STEPS = (1e-20, 1e-12)


def full_ci():
    """Return the determinant Hamiltonian, energies and ground CC amplitudes."""
    eri = np.zeros((2, 2, 2, 2))
    eri[0, 0, 0, 0] = eri[1, 1, 1, 1] = U
    addresses, h = direct_spin1.pspace(H1, eri, 2, (1, 1), np=4)
    np.testing.assert_array_equal(addresses, [0, 1, 2, 3])
    energies, states = eigh(h)
    x, y, double = states[1:, 0] / states[0, 0]
    return h, energies, np.array([x, y, double - x * y])


def residual(h, t):
    """Project the transformed reference column without conjugating amplitudes."""
    x, y, z = t
    cluster = np.zeros((4, 4), dtype=t.dtype)
    cluster[1, 0] = cluster[3, 2] = x
    cluster[2, 0] = cluster[3, 1] = y
    cluster[3, 0] = z
    return (expm(-cluster) @ h @ expm(cluster))[1:, 0]


def derivatives(h, t, step):
    """Differentiate R and the scalar projections of R along coordinate axes."""
    axes = np.eye(3)
    columns = np.column_stack([residual(h, t + 1j * step * u) for u in axes])
    mixed = residual(h, t + 1j * step * V)
    return {
        "J": columns.imag / step,
        "JT": columns.T.imag / step,
        "Jv": mixed.imag / step,
        "JTw": (W @ columns).imag / step,
    }


if __name__ == "__main__":
    h, energies, root = full_ci()
    record = {
        "versions": {"pyscf": pyscf.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        "h1": H1.tolist(),
        "U": U,
        "electrons": [1, 1],
        "v": V.tolist(),
        "w": W.tolist(),
        "E0": energies[0],
        "gaps": (energies[1:] - energies[0]).tolist(),
    }
    for name, t in (("root", root), ("trial", TRIAL)):
        record[name] = {
            "t": t.tolist(),
            "residual": residual(h, t).tolist(),
            "derivatives": {str(step): {k: a.tolist() for k, a in derivatives(h, t, step).items()} for step in STEPS},
        }
    print(json.dumps(record, allow_nan=False))
