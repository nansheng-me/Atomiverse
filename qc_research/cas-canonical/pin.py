"""Offline dense amplitudes and self-overlaps for small open chains."""

import json

import numpy as np


def two_branch():
    """Represent 2|1100> + 3i|0011> in a nonunitary internal gauge."""
    zero, one = np.eye(2)
    first = np.stack((2 * one, 3j * zero), axis=1)[None, :, :]
    second = np.zeros((2, 2, 2))
    second[0, 1, 0] = second[1, 0, 1] = 1
    third = second[:, ::-1, :]
    last = np.stack((zero, one))[:, :, None]
    gauge = np.array([[2, 1j], [0, 0.5]])
    inverse = np.array([[0.5, -1j], [0, 2]])
    return [first, second @ gauge, np.einsum("ab,bic->aic", inverse, third), last]


def complex_chain():
    """Four asymmetric sites with unequal local dimensions and internal bonds."""
    rng = np.random.default_rng(93)
    shapes = [(1, 2, 2), (2, 3, 3), (3, 2, 2), (2, 2, 1)]
    return [(rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / 2 for shape in shapes]


def dense(sites):
    """Sum over all bonds in double precision, keeping physical axes in site order."""
    n = len(sites)
    operands = []
    for i, site in enumerate(sites):
        dtype = np.complex128 if np.iscomplexobj(site) else np.float64
        operands.extend((np.asarray(site, dtype=dtype), [i, n + 1 + i, i + 1]))
    state = np.einsum(*operands, list(range(n + 1, 2 * n + 1)), optimize=False)
    return state, np.vdot(state, state).real


if __name__ == "__main__":
    for case in (two_branch, complex_chain):
        sites = case()
        state, norm2 = dense(sites)
        record = {
            "case": case.__name__,
            "sites": [site.shape for site in sites],
            "basis": "orthonormal, site order, C flattening (last site fastest)",
            "shape": state.shape,
            "real": state.real.ravel().tolist(),
            "imag": state.imag.ravel().tolist(),
            "norm2": norm2,
            "source": f"NumPy {np.__version__} einsum(optimize=False), vdot",
        }
        print(json.dumps(record, allow_nan=False))
