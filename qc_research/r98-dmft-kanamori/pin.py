"""Independent full determinant blocks for the two-orbital atom, in eV."""

import json
from itertools import product
from math import comb

import numpy as np
import pyscf
from pyscf.fci import direct_spin1


def reference(u, j):
    """Return PySCF levels by particle number and signed couplings in mask order."""
    delta = np.eye(2)
    eri = (u - 2 * j) * np.einsum("pq,rs->pqrs", delta, delta) + j * (
        np.einsum("pr,qs->pqrs", delta, delta) + np.einsum("ps,qr->pqrs", delta, delta)
    )
    one_body = np.zeros((2, 2))
    levels = [[] for _ in range(5)]
    for alpha, beta in product(range(3), repeat=2):
        size = comb(2, alpha) * comb(2, beta)
        addresses, block = direct_spin1.pspace(one_body, eri, 2, (alpha, beta), np=size)
        np.testing.assert_array_equal(addresses, np.arange(size))
        levels[alpha + beta].extend(np.linalg.eigvalsh(block).tolist())
        if (alpha, beta) == (1, 1):
            # Addresses 0,1,2,3 map to masks 3,9,6,12. Only b↑ a↓ needs a swap.
            phase = np.diag([1, 1, -1, 1])
            signed = phase @ block @ phase
    return {
        "U": u,
        "J": j,
        "levels_by_N": [sorted(sector) for sector in levels],
        "flip_9_6": signed[1, 2],
        "pair_3_12": signed[0, 3],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "pyscf": pyscf.__version__,
                "numpy": np.__version__,
                "unit": "eV",
                "creation_order_low_bit_first": ["a_up", "a_down", "b_up", "b_down"],
                "cases": [reference(4, 0.5), reference(3.7, 0.37), reference(4, 0)],
            },
            allow_nan=False,
        )
    )
