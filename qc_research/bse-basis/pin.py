"""Generate exact (p, k, i, a) rows independently of the transition map."""

import json
from itertools import product

import numpy as np
import pyscf
from pyscf.pbc.tdscf.krhf import _unpack

from qc_research.fixtures.bse.bse import solve


def pin(counts):
    """Cross-check ordered Cartesian products against Γ pairs and periodic amplitude tags."""
    triples = []
    occupations = []
    for k, (occupied, empty) in enumerate(counts):
        bands = occupied + empty
        pairs = list(product(range(occupied), range(occupied, bands)))
        gamma = solve(np.arange(bands), np.zeros((bands,) * 4), occupied)
        np.testing.assert_array_equal(np.column_stack((gamma["i"], gamma["a"])), pairs)
        triples.extend((k, i, a) for i, a in pairs)
        occupations.append(np.array([2] * occupied + [0] * empty))

    tags = _unpack(np.arange(len(triples)), occupations, np.arange(len(counts)))
    rows = [(p, k, i, a) for p, (k, i, a) in enumerate(triples)]
    for p, k, i, a in rows:
        if tags[k][i, a - counts[k][0]] != p:
            raise AssertionError(f"periodic amplitude tag mismatch at {(p, k, i, a)}")
    return {"counts": counts, "rows": rows}


if __name__ == "__main__":
    reference = {
        "convention": "zero-based (p, k, i, a), input k order, absolute empty band a fastest, zero transfer",
        "pyscf": pyscf.__version__,
        "atol": 0,
        "rtol": 0,
        "cases": {
            "gamma": pin([(2, 3)]),
            "singleton": pin([(1, 1)]),
            "ragged": pin([(2, 3), (1, 2), (3, 1)]),
        },
    }
    print(json.dumps(reference, allow_nan=False))
