"""Independent full-space exact diagonalization of the open Heisenberg ladder."""

import json
from functools import reduce
from operator import itemgetter

import numpy as np
import scipy

CLUSTER_TOL = 1e-11


def _operators(rungs):
    """Embed a single rung or a pair of adjacent rungs in the tensor product."""
    identity = np.eye(2)
    z = np.diag([0.5, -0.5])
    plus = np.array([[0.0, 1.0], [0.0, 0.0]])
    minus = plus.T

    def embed(block, width):
        total = np.zeros((4**rungs, 4**rungs))
        for r in range(rungs - width + 1):
            right = np.eye(4 ** (rungs - width - r))
            total += np.kron(np.eye(4**r), np.kron(block, right))
        return total

    rung = np.kron(z, z) + 0.5 * (np.kron(plus, minus) + np.kron(minus, plus))
    adjacent = np.zeros((16, 16))
    for leg in (0, 1):
        sz, sp, sm = (np.kron(op, identity) if leg == 0 else np.kron(identity, op) for op in (z, plus, minus))
        adjacent += np.kron(sz, sz) + 0.5 * (np.kron(sp, sm) + np.kron(sm, sp))
    magnetization = embed(np.kron(z, identity) + np.kron(identity, z), 1)
    swap = np.eye(4)[[0, 2, 1, 3]]
    parity = reduce(np.kron, [swap] * rungs)
    return embed(rung, 1), embed(adjacent, 2), magnetization, parity


def _spectrum(h, magnetization, parity):
    """Diagonalize P at fixed M, then H in each joint symmetry subspace."""
    m = magnetization.diagonal()
    for value in np.unique(m):
        rows = np.flatnonzero(m == value)
        block = np.ix_(rows, rows)
        p, rotation = np.linalg.eigh(parity[block])
        signs = np.sign(p).astype(int)
        np.testing.assert_allclose(p, signs, atol=CLUSTER_TOL, rtol=0)
        for sign in np.unique(signs):
            basis = rotation[:, signs == sign]
            energies, vectors = np.linalg.eigh(basis.T @ h[block] @ basis)
            for energy, vector in zip(energies, (basis @ vectors).T, strict=True):
                yield energy, value, int(sign), rows, vector


def references(rungs, couplings):
    """Yield one full-space singlet and first-triplet reference per coupling."""
    rung, legs, magnetization, parity = _operators(rungs)
    for coupling in couplings:
        h = rung + coupling * legs
        np.testing.assert_array_equal(h, h.T)
        states = sorted(_spectrum(h, magnetization, parity), key=itemgetter(0))
        copies = rungs if coupling == 0 else 1
        levels = []
        for start, expected_m in enumerate(([0], np.repeat([-1, 0, 1], copies))):
            energy = states[start][0]
            members = []
            for e, m, sign, rows, vector in states[start:]:
                if e > energy + CLUSTER_TOL:
                    break
                # Split triplets can share the energy window. Keep the lowest
                # state per symmetry block, but count every exact dimer copy.
                if start == 1 and coupling != 0 and (m, sign) in members:
                    continue
                state = np.zeros(len(h))
                state[rows] = vector
                for operator, target in ((h, energy), (magnetization, m), (parity, sign)):
                    error = np.linalg.norm(operator @ state - target * state)
                    np.testing.assert_allclose(error, 0, atol=1e-10, rtol=0)
                members.append((m, sign))
            values, signs = zip(*sorted(members), strict=True)
            np.testing.assert_allclose(values, expected_m, atol=CLUSTER_TOL, rtol=0)
            if len(set(signs)) != 1 or signs[0] not in (-1, 1):
                raise AssertionError(f"Expected a common rung parity, got {signs}")
            levels.append((float(energy), signs[0], len(members)))
        (e0, p0, n0), (e1, p1, n1) = levels
        yield {
            "rungs": rungs,
            "J_rung": 1.0,
            "J_leg": coupling,
            "E0": e0,
            "E1": e1,
            "gap": e1 - e0,
            "parities": [p0, p1],
            "multiplicities": [n0, n1],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        }


if __name__ == "__main__":
    for length in range(1, 5):
        for record in references(length, [0.0] if length == 1 else [0.0, 0.05, 0.10]):
            print(json.dumps(record, allow_nan=False))
