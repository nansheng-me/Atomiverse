"""Emit independent unrestricted PySCF TDA spin matrices and singlet energies in Ha."""

import json
from functools import partial
from itertools import product

import numpy as np
import pyscf
from pyscf.gw.bse import bse_full_diagonalization


def pin(name, eps, nocc, factors, atol):
    """Recover the entire spin Hamiltonian so degenerate roots need no spin labels."""
    eps = np.asarray(eps, dtype=np.float64)
    factors = np.asarray(factors, dtype=np.float64)
    np.testing.assert_array_equal(factors, factors.swapaxes(1, 2))
    pairs = list(product(range(nocc), range(nocc, eps.size)))
    m = len(pairs)
    energies, (alpha, beta), _ = bse_full_diagonalization(
        "u", [nocc, nocc], np.stack([eps, eps]), np.stack([factors, factors]), TDA=True
    )
    rows = np.hstack((alpha.reshape(2 * m, m), beta.reshape(2 * m, m)))
    close = partial(np.testing.assert_allclose, atol=atol, rtol=0, equal_nan=False)
    close(rows @ rows.T, np.eye(2 * m), atol=1e-12)
    spin = rows.T @ (energies[:, None] * rows)
    aa, ab = spin[:m, :m], spin[:m, m:]
    ba, bb = spin[m:, :m], spin[m:, m:]
    close(spin, spin.T)
    close(aa, bb)
    close(ab, ba)

    if m > 1:
        direct = aa - ab - np.diag([eps[a] - eps[i] for i, a in pairs])
        exchange = ab + ba
        for term in (direct, exchange):
            if np.max(np.abs(np.triu(term, 1))) <= 100 * atol:
                raise ValueError("Expected coupled transitions in both terms")
        if np.linalg.matrix_rank([direct.ravel(), exchange.ravel()], tol=100 * atol) != 2:
            raise ValueError("Direct and exchange terms must be linearly independent")

    singlet = np.linalg.eigvalsh((aa + ab + ba + bb) / 2)
    record = {
        "case": name,
        "pyscf": pyscf.__version__,
        "eps_Ha": eps.tolist(),
        "nocc": nocc,
        "factors": factors.tolist(),
        "pairs": pairs,
        "spin_Ha": spin.tolist(),
        "singlet_Ha": singlet.tolist(),
        "atol_Ha": atol,
    }
    print(json.dumps(record, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    pin("scalar", [-0.3, 0.2], 1, [[[0.2, 0.1], [0.1, 0.3]]], 1e-13)
    pin(
        "coupled",
        [-0.6, -0.3, 0.1, 0.11, 0.6],
        2,
        np.array(
            [
                [[12, 3, 5, -4, 1], [3, 8, -2, 7, 4], [5, -2, 9, 3, 2], [-4, 7, 3, 6, -1], [1, 4, 2, -1, 11]],
                [[3, -2, 1, 6, -3], [-2, 7, 4, 1, 5], [1, 4, -2, 5, 4], [6, 1, 5, 8, 3], [-3, 5, 4, 3, 9]],
                [[5, 1, -3, 2, 7], [1, -4, 6, 3, -1], [-3, 6, 7, 1, 3], [2, 3, 1, -6, 5], [7, -1, 3, 5, 2]],
            ]
        )
        / 100,
        1e-12,
    )
