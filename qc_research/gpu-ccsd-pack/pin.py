"""Independent dense-coordinate oracle for spin-conserving UCCSD, with no rank arithmetic."""

import json
from itertools import product

import numpy as np

CASES = ((5, 3, 2), (7, 4, 2), (2, 1, 1), (4, 2, 0), (3, 3, 1))
SECTORS = ("S_alpha", "D_aa", "S_beta", "D_bb", "D_ab")


def _orient(x, y, spin):
    """Equal spins descend, different spins put alpha first."""
    exchange = x < y if spin[x] == spin[y] else spin[x] > spin[y]
    return (y, x, -1) if exchange else (x, y, 1)


def reference(n, oa, ob):
    """Evaluate each signed coordinate independently and list canonical coordinates by sector."""
    occ = [0] * oa + [1] * ob
    vir = [0] * (n - oa) + [1] * (n - ob)
    no, nv = len(occ), len(vir)
    t1 = np.zeros((no, nv))
    t2 = np.zeros((no, no, nv, nv))
    sectors = [[] for _ in SECTORS]
    for i, a in product(range(no), range(nv)):
        if occ[i] == vir[a]:
            t1[i, a] = -(1 + i * nv + a)
            sectors[2 * occ[i]].append((i, a))

    for i, j, a, b in product(range(no), range(no), range(nv), range(nv)):
        if i == j or a == b or occ[i] + occ[j] != vir[a] + vir[b]:
            continue
        p, q, so = _orient(i, j, occ)
        r, s, sv = _orient(a, b, vir)
        label = 1 + ((p * no + q) * nv + r) * nv + s
        t2[i, j, a, b] = so * sv * label
        if so == sv == 1:
            sector = 4 if occ[i] != occ[j] else 1 + 2 * occ[i]
            sectors[sector].append((i, j, a, b))

    vector = np.array([(t1 if len(key) == 2 else t2)[key] for sector in sectors for key in sector])
    return sectors, vector, t1, t2


if __name__ == "__main__":
    for n, oa, ob in CASES:
        sectors, vector, t1, t2 = reference(n, oa, ob)
        record = {
            "n": n,
            "oa": oa,
            "ob": ob,
            "order": SECTORS,
            "sizes": list(map(len, sectors)),
            "convention": "alpha first on each axis, i>j and a>b for like spins, alpha-beta for unlike spins, C order",
            "atol": 0,
            "rtol": 0,
            "vector": vector.tolist(),
            "t1": t1.tolist(),
            "t2": t2.tolist(),
        }
        print(json.dumps(record, allow_nan=False))
