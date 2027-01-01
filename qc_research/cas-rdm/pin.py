"""Generate tiny spin-summed CAS density pins by dense Fock-space annihilation."""

import json
from functools import reduce

import numpy as np

# Spatial orbitals, (alpha, beta) populations, (alpha mask, beta mask, amplitude).
CASES = (
    (1, (1, 1), [(1, 1, 1)]),
    (2, (1, 0), [(1, 0, 1), (2, 0, -1)]),
    (3, (2, 1), [(3, 1, 2), (5, 1, -1), (6, 2, 1)]),
)


def dense_rdms(m, terms):
    """Evaluate both densities directly for the tiny integer CI expansions above."""
    dim = 1 << (2 * m)
    state = np.zeros(dim, dtype=np.int64)
    for alpha, beta, amplitude in terms:
        state[alpha | (beta << m)] = amplitude
    norm2 = state @ state

    # Kronecker factors run high bit first. Each occupied lower mode gives a minus sign.
    identity = np.eye(2, dtype=np.int64)
    lower = np.array([[0, 1], [0, 0]], dtype=np.int64)
    parity = np.diag([1, -1])
    operators = np.empty((2, m, dim, dim), dtype=np.int64)
    for k in range(2 * m):
        factors = [identity] * (2 * m - k - 1) + [lower] + [parity] * k
        spin_index, orbital = divmod(k, m)
        operators[spin_index, orbital] = reduce(np.kron, factors)

    one = np.zeros((m, m), dtype=np.int64)
    two = np.zeros((m,) * 4, dtype=np.int64)
    for spin in operators:
        u = spin @ state
        one += u @ u.T
        for other_spin in operators:
            v = np.einsum("rij,pj->pri", other_spin, u)
            two += np.einsum("pri,qsi->pqrs", v, v)
    return one / norm2, two / norm2


if __name__ == "__main__":
    for m, sector, terms in CASES:
        one, two = dense_rdms(m, terms)
        n = sum(sector)
        record = {
            "m": m,
            "nelec": sector,
            "terms": terms,
            "gamma": one.tolist(),
            "Gamma": two.tolist(),
            "electrons": n,
            "pairs": n * (n - 1),
        }
        print(json.dumps(record, allow_nan=False))
