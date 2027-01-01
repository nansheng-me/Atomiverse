"""Offline restricted singles pin from the fixed-spin determinant Hamiltonian."""

import json
from itertools import combinations, product

import numpy as np


def deck():
    """Return the five-orbital separable model with unequal exchange amplitudes."""
    # tests/cpu/scf/test_ccsd_spatial.cpp, UpdateContractsCC2SinglesAndDoubles.
    eps = np.array([-2.0, -1.0, 1.0, 2.0, 3.0])
    m = np.array([[2, 1, 3, 0, 4], [1, 3, 0, 2, 1], [3, 0, 1, 2, 0], [0, 2, 2, 4, 3], [4, 1, 0, 3, 5]], dtype=float)
    t1 = np.array([[0.25, 0.0, -0.5], [0.0, 0.5, 0.25]])
    t2 = np.zeros((2, 2, 3, 3))
    t2[0, 1, 0, 1] = t2[1, 0, 1, 0] = 1 / 8
    t2[0, 1, 1, 0] = t2[1, 0, 0, 1] = -1 / 16
    return eps, np.multiply.outer(m, m), t1, t2


def determinant_update(eps, eri, t1, t2):
    """Project exp(-T) H exp(T) on spin-summed singles for tiny real systems."""
    # Promote before subtracting Coulomb and exchange terms or orbital energies.
    eps, eri, t1, t2 = (
        np.asarray(value).astype(np.float64, casting="same_kind", copy=False) for value in (eps, eri, t1, t2)
    )
    occ, vir = t1.shape
    n = occ + vir
    # Alpha spin orbitals precede beta. E[p,q] sums both signed one-body moves.
    masks = [sum(1 << p for p in subset) for subset in combinations(range(n), occ)]
    states = [alpha | (beta << n) for alpha, beta in product(masks, repeat=2)]
    index = {state: col for col, state in enumerate(states)}
    e = np.zeros((n, n, len(states), len(states)))
    for col, state in enumerate(states):
        for offset, q in product((0, n), range(n)):
            source = 1 << (offset + q)
            if not state & source:
                continue
            hole = state ^ source
            parity = (state & (source - 1)).bit_count()
            for p in range(n):
                target = 1 << (offset + p)
                if not hole & target:
                    sign = (-1) ** (parity + (hole & (target - 1)).bit_count())
                    e[p, q, index[hole | target], col] += sign

    h = np.diag(eps)
    for i in range(occ):
        h -= 2 * eri[:, :, i, i] - eri[:, i, i, :]
    ham = np.zeros_like(e[0, 0])
    for p, q in np.ndindex(n, n):
        ham += h[p, q] * e[p, q]
        for r, s in np.ndindex(n, n):
            pair = e[p, q] @ e[r, s]
            if q == r:
                pair -= e[p, s]
            ham += 0.5 * eri[p, q, r, s] * pair

    cluster = np.zeros_like(ham)
    for i, a in np.ndindex(t1.shape):
        move = e[occ + a, i]
        cluster += t1[i, a] * move
        for j, b in np.ndindex(t1.shape):
            cluster += 0.5 * t2[i, j, a, b] * (move @ e[occ + b, j])

    def exponential_action(vector, sign):
        # Each factor of T raises the excitation rank by at least one.
        result = vector.copy()
        term = vector
        for power in range(1, 2 * min(occ, vir) + 1):
            term = (sign / power) * (cluster @ term)
            result += term
        return result

    phi = np.zeros(len(states))
    phi[0] = 1.0  # First combination occupies the lowest orbitals in both spin sectors.
    projected = exponential_action(ham @ exponential_action(phi, 1), -1)
    residual = np.empty_like(t1)
    for i, a in np.ndindex(t1.shape):
        residual[i, a] = 0.5 * (e[occ + a, i] @ phi) @ projected
    return t1 + residual / (eps[:occ, None] - eps[None, occ:])


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "input": "separable-2o3v-exchange",
                "conventions": "real restricted, occupied first, (pq|rs) and eps in Ha, t2[ijab], zero shift",
                "t1new": determinant_update(*deck()).tolist(),
                "atol": 1e-12,
                "rtol": 0,
            },
            allow_nan=False,
        )
    )
