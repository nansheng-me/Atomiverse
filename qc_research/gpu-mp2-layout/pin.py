"""Independent scalar and PySCF pins for the full chemist (ia|jb) tensor."""

import json
import math
from itertools import product

import numpy as np
import pyscf
from pyscf import ao2mo


def cases():
    """Yield bounded AO tensors, coefficient blocks and absolute tolerances."""
    rng = np.random.Generator(np.random.PCG64(42))
    eri = rng.uniform(-1, 1, (5,) * 4)
    blocks = tuple(rng.uniform(-1, 1, (5, width)) for width in (2, 3, 1, 4))
    yield "asymmetric", "PCG64(42), uniform(-1,1), draw ERI then four blocks in order", eri, blocks, 1e-12

    rng = np.random.Generator(np.random.PCG64(43))
    eri = rng.uniform(-1, 1, (5,) * 4)
    coeff = rng.uniform(-1, 1, (5, 5))
    occ, vir = coeff[:, :2], coeff[:, 2:]
    yield "restricted", "PCG64(43), uniform(-1,1), draw ERI then C[5,5], split at 2", eri, (occ, vir, occ, vir), 1e-12

    eri = np.zeros((4,) * 4)
    eri[3, 0, 1, 2] = 2
    blocks = tuple(np.arange(1, 4 * width + 1).reshape(4, width) for width in (2, 3, 3, 2))
    yield "impulse", "ERI[3,0,1,2]=2 only, each block filled from 1 in C order", eri, blocks, 0.0


def reference(name, eri, blocks, atol):
    """Sum each element independently and check PySCF ao2mo.incore.general."""
    occ_l, vir_l, occ_r, vir_r = blocks
    values = np.empty(tuple(c.shape[1] for c in blocks))
    for i, a, j, b in np.ndindex(values.shape):
        values[i, a, j, b] = math.fsum(
            eri[p, q, r, s] * occ_l[p, i] * vir_l[q, a] * occ_r[r, j] * vir_r[s, b]
            for p, q, r, s in product(range(len(eri)), repeat=4)
        )
    if name == "impulse":
        analytic = 2 * np.einsum("i,a,j,b->iajb", occ_l[3], vir_l[0], occ_r[1], vir_r[2])
        np.testing.assert_array_equal(values, analytic)
    external = ao2mo.incore.general(eri, blocks, compact=False)
    np.testing.assert_allclose(external, values, atol=atol, rtol=0, equal_nan=False)
    return values


if __name__ == "__main__":
    for name, recipe, eri, blocks, atol in cases():
        values = reference(name, eri, blocks, atol)
        record = {
            "case": name,
            "recipe": recipe,
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "n": len(eri),
            "widths": values.shape,
            "axes": "iajb",
            "atol": atol,
            "rtol": 0,
            "values": values.tolist(),
        }
        print(json.dumps(record, allow_nan=False))
