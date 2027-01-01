"""Direct Haar quadrature of polarized Raman intensities, independent of raman.py."""

import json

import numpy as np
from pyscf.data.nist import BOHR

MODELS = {
    "isotropic": 2 * np.eye(3),
    "traceless": np.diag([1, -1, 0]),
    "xy": [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
    "zero": np.zeros((3, 3)),
    "mixed": [[2, 1, -1], [1, 1, 1], [-1, 1, 0]],
}
GRID = (3, 5, 5)


def orientations(nz, nphi, npsi):
    """Return incident polarization, perpendicular analyzer and Haar weights."""
    nodes, weights = np.polynomial.legendre.leggauss(nz)
    z, phi, psi = np.meshgrid(
        nodes,
        np.linspace(0, 2 * np.pi, nphi, endpoint=False),
        np.linspace(0, 2 * np.pi, npsi, endpoint=False),
        indexing="ij",
    )
    z, phi, psi = z.ravel(), phi.ravel(), psi.ravel()
    s = np.sqrt(1 - z**2)
    cphi, sphi = np.cos(phi), np.sin(phi)
    n = np.column_stack((s * cphi, s * sphi, z))
    theta_axis = np.column_stack((z * cphi, z * sphi, -s))
    phi_axis = np.column_stack((-sphi, cphi, np.zeros_like(z)))
    m = theta_axis * np.cos(psi[:, None]) + phi_axis * np.sin(psi[:, None])
    return n, m, np.repeat(weights, nphi * npsi) / (2 * nphi * npsi)


def average(derivatives, grid):
    """Project each tensor and average intensities before taking their ratio."""
    n, m, weights = grid
    tensors = np.ascontiguousarray(derivatives, dtype=np.float64)
    parallel = np.einsum("qi,mij,qj->mq", n, tensors, n)
    crossed = np.einsum("qi,mij,qj->mq", m, tensors, n)
    vv = parallel**2 @ weights
    vh = crossed**2 @ weights
    return {
        "a": parallel @ weights,
        "gamma2": 15 * vh,
        "VV": vv,
        "VH": vh,
        "S": 45 * (vv + vh),
        "rho": np.divide(vh, vv, out=np.full_like(vv, np.nan), where=vv > 0),
    }


def pin():
    """Produce labeled reference rows with both volume and coordinate converted."""
    tensors = np.array(list(MODELS.values()), dtype=np.float64)
    grid = orientations(*GRID)
    result = {"grid": GRID, "angstrom_per_bohr": BOHR}
    for unit, scale in (("bohr", 1.0), ("angstrom", BOHR)):
        values = average((tensors * scale**3) / scale, grid)
        result[unit] = {
            "units": {"a": f"{unit}^2/sqrt(u)", "gamma2,VV,VH,S": f"{unit}^4/u", "rho": "1"},
            "modes": {
                label: {name: None if name == "rho" and np.isnan(data[i]) else data[i] for name, data in values.items()}
                for i, label in enumerate(MODELS)
            },
        }
    return result


if __name__ == "__main__":
    print(json.dumps(pin(), allow_nan=False))
