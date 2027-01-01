#!/usr/bin/env python3
"""Independent dense Fock-space oracle and real PySCF transition pins."""

import json
from functools import reduce

import numpy as np

# Fock indices for |01;0>, |01;1>, |01;2>, |02;0>, ..., |12;2>.
COLUMNS = [11, 19, 35, 13, 21, 37, 14, 22, 38]

A, B, C, D = np.eye(9)[[0, 6, 2, 8]].reshape(4, 3, 3)
LEFT = (A + B) / np.sqrt(2)
RIGHT = (A - B + 2 * C) / np.sqrt(6)


def _annihilator(p):
    identity = np.eye(2)
    lower = np.diag([1.0, -1.0])
    destroy = np.array([[0.0, 1.0], [0.0, 0.0]])
    factors = [identity] * (5 - p) + [destroy] + [lower] * p
    return reduce(np.kron, factors)[:, COLUMNS]


_OPERATORS = np.stack([_annihilator(p) for p in range(6)])


def dense(left, right):
    """Apply all six annihilators to both CI columns, retaining all 64 output rows."""
    states = np.column_stack((left.ravel(), right.ravel()))
    images = _OPERATORS @ states
    return images[:, :, 1] @ images[:, :, 0].conj().T


def _entries(array):
    return {"real": array.real.tolist(), "imag": array.imag.tolist()}


def main():
    """Check the independent references and emit one JSON record."""
    import pyscf
    from pyscf.fci import cistring, direct_spin1

    spins = (2, 1)
    strings = [cistring.make_strings(range(3), n) for n in spins]
    np.testing.assert_array_equal((strings[0][:, None] + 8 * strings[1]).ravel(), COLUMNS)
    links = tuple(cistring.gen_linkstr_index(range(3), n, masks) for n, masks in zip(spins, strings, strict=True))
    cases = {}
    for name, bra, ket in [
        ("L,R", LEFT, RIGHT),
        ("B,A", B, A),
        ("A,C", A, C),
        ("D,A", D, A),
        ("L,L", LEFT, LEFT),
    ]:
        alpha, beta = direct_spin1.trans_rdm1s(bra, ket, 3, spins, links)
        spatial = direct_spin1.trans_rdm1(bra, ket, 3, spins, links)
        reference = np.zeros((6, 6))
        reference[:3, :3] = alpha
        reference[3:, 3:] = beta
        full = dense(bra, ket)
        np.testing.assert_allclose(full, reference, rtol=0, atol=1e-12, equal_nan=False)
        np.testing.assert_allclose(full[:3, :3] + full[3:, 3:], spatial, rtol=0, atol=1e-12, equal_nan=False)
        cases[name] = {
            "left": _entries(bra),
            "right": _entries(ket),
            "pyscf": _entries(reference),
            "spatial": _entries(spatial),
            "dense": _entries(full),
        }

    phased_left = np.exp(0.37j) * LEFT
    phased_right = np.exp(-0.61j) * RIGHT
    cases["phased"] = {
        "left": _entries(phased_left),
        "right": _entries(phased_right),
        "dense": _entries(dense(phased_left, phased_right)),
    }
    record = {
        "numpy": np.__version__,
        "pyscf": pyscf.__version__,
        "modes": ["α0", "α1", "α2", "β0", "β1", "β2"],
        "fock_indices": COLUMNS,
        "convention": "T[p,q] = <left|a†_q a_p|right>",
        "cases": cases,
    }
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
