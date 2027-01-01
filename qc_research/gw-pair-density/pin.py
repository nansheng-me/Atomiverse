"""Offline reference for signed plane-wave transition densities."""

import json
from collections import defaultdict
from math import prod

import numpy as np

ATOL = 1e-12


def direct(h, bra, k, ket):
    """Accumulate one pair on the infinite reciprocal lattice, with no mesh."""

    def modes(labels, coefficients):
        # Widen before subtraction and multiplication, even for unsigned labels and complex64.
        return [(tuple(map(int, label)), complex(c)) for label, c in zip(labels, coefficients, strict=True)]

    rho = defaultdict(complex)
    ket_modes = modes(k, ket)
    for (hx, hy, hz), left in modes(h, bra):
        weight = left.conjugate()
        for (kx, ky, kz), right in ket_modes:
            rho[kx - hx, ky - hy, kz - hz] += weight * right
    return rho


def bloch_reference(h, bra, k, ket, g, mesh, momentum, q):
    """Synthesize full Bloch sums directly and remove q with PySCF fftk."""
    from pyscf.pbc import tools

    s = np.indices(mesh).reshape(3, -1).T / mesh
    phase = np.exp(-2j * np.pi * (s @ q))

    def waves(labels, coefficients, point):
        modes = np.asarray(labels) + point
        return coefficients @ np.exp(2j * np.pi * (modes @ s.T))

    left = waves(h, bra, momentum)
    right = waves(k, ket, np.add(momentum, q))
    result = np.empty((len(bra), len(ket), len(g)), dtype=complex)
    for i, wave in enumerate(left):
        spectrum = tools.fftk(wave.conj() * right, mesh, phase) / prod(mesh)
        result[i] = spectrum.reshape(len(ket), *mesh)[:, *np.asarray(g).T]
    return result


def normalized(rows):
    coefficients = np.asarray(rows, dtype=complex)
    return coefficients / np.linalg.norm(coefficients, axis=1, keepdims=True)


def case(name, h, bra, k, ket, mesh):
    import pyscf

    momentum = [0.375, -0.25, 0.0625]
    q = [0.25, 0.125, -0.1875]
    pairs = [[direct(h, u, k, v) for v in ket] for u in bra]
    # Include all physical differences and known empty bins.
    g = sorted(set(pairs[0][0]) | {(0, 0, 0), (-2, 1, 0), (2, -1, 1)})
    rho = np.array([[[pair.get(label, 0j) for label in g] for pair in row] for row in pairs])
    if name == "single":
        analytic = np.array([[[-1j if label == (1, -1, 1) else 0j for label in g]]])
        np.testing.assert_array_equal(rho, analytic)
    check = bloch_reference(h, bra, k, ket, g, mesh, momentum, q)
    np.testing.assert_allclose(check, rho, atol=ATOL, rtol=0, equal_nan=False, strict=True)

    def components(values):
        return np.stack((values.real, values.imag), axis=-1).tolist()

    return {
        "name": name,
        "convention": "rho[i,a,G] = sum_H conj(bra[i,H]) ket[a,H+G], [real,imag]",
        "numpy": np.__version__,
        "pyscf": pyscf.__version__,
        "atol": ATOL,
        "rtol": 0,
        "k": momentum,
        "q": q,
        "mesh": mesh,
        "H": h,
        "bra": components(bra),
        "K": k,
        "ket": components(ket),
        "G": g,
        "rho": components(rho),
    }


if __name__ == "__main__":
    single = case("single", [[-1, 1, 0]], np.array([[1j]]), [[0, 0, 1]], np.array([[1.0]]), [5, 4, 3])
    mixed = case(
        "mixed",
        [[-1, 0, 1], [0, 1, 0], [1, -1, 0]],
        normalized([[1 + 2j, -2j, 3], [2, 1 - 1j, 1j]]),
        [[0, 1, 0], [1, 2, -1], [-1, 0, -1], [1, -1, 1]],
        normalized([[1j, 2, 1 - 1j, -3], [1, 2j, -1, 1j], [-1j, 1, 2j, 2 + 1j]]),
        [5, 7, 4],
    )
    print("\n".join(json.dumps(row, allow_nan=False, separators=(",", ":")) for row in (single, mixed)))
