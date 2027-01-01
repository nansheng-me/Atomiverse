"""Independent analytic, PySCF and dense SVD references for fitted pair integrals."""

import json

import numpy as np
import pyscf
import scipy
from pyscf import ao2mo, df, gto
from scipy.linalg import pinv

CUTOFF = 1e-7
FULL_ATOL = 1e-12
H2_ATOL = 1e-11
OV_ROWS = [3, 6, 10, 4, 7, 11]
EXPONENTS = [1.0, 1.0 + 2**-14]


def full_fit():
    """Return J, pair-major C, exact packed G and its restored (ia|jb) block."""
    k = np.arange(15)
    u = (-1.0) ** k * (k + 1) / 32
    gram = np.diag(1 + k / 16) + np.outer(u, u)
    transform = np.eye(15) + np.diag(np.full(14, 0.25), 1)
    pairs = gram @ transform
    restored = ao2mo.restore(1, gram, 5)
    ov = restored[:2, 2:, :2, 2:].reshape(6, 6)
    np.testing.assert_array_equal(ov, gram[np.ix_(OV_ROWS, OV_ROWS)])
    return transform.T @ pairs, pairs, gram, ov


def hydrogen():
    """Return J, packed C and the forced-eigenvalue PySCF fit for H2."""
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr", basis="sto-3g", verbose=0)
    aux = df.addons.make_auxmol(mol, {"H": [[0, [a, 1.0]] for a in EXPONENTS]})
    metric = aux.intor("int2c2e")
    pairs = df.incore.aux_e2(mol, aux, intor="int3c2e", aosym="s2ij")
    factors = df.incore.cholesky_eri(mol, auxmol=aux, aosym="s2ij", decompose_j2c="eig", lindep=CUTOFF)
    return metric, np.ascontiguousarray(pairs), factors.shape[0], factors.T @ factors


def dense_fit(metric, pairs, cutoff=CUTOFF):
    """Apply the SVD pseudoinverse with a purely absolute threshold."""
    inverse, rank = pinv(metric, atol=cutoff, rtol=0, return_rank=True)
    return int(rank), pairs @ inverse @ pairs.T


if __name__ == "__main__":
    j, c, packed, ov = full_fit()
    h, h_pairs, retained, fitted = hydrogen()
    np.testing.assert_equal(retained, 2)
    record = {
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "pyscf": pyscf.__version__},
        "cutoff": CUTOFF,
        "units": "Ha",
        "full": {
            "orbitals": 5,
            "occupied": 2,
            "order": "lower triangle by row",
            "u": "(-1)^k (k+1)/32",
            "diagonal": "1+k/16",
            "superdiagonal": 0.25,
            "ov_rows": OV_ROWS,
            "gram": packed.tolist(),
            "ov_gram": ov.tolist(),
            "ov_gram_rank": int(np.linalg.matrix_rank(ov)),
            "atol": FULL_ATOL,
        },
        "h2": {
            "basis": "STO-3G",
            "distance_bohr": 1.4,
            "aux_s_exponents_bohr^-2": EXPONENTS,
            "coefficient": 1,
            "order": ["00", "10", "11"],
            "gram": fitted.tolist(),
            "eigenvalues": np.linalg.eigvalsh(h).tolist(),
            "atol": H2_ATOL,
        },
    }
    for name, metric, pairs, anchor, expected_rank in (
        ("full", j, c, packed, 15),
        ("h2", h, h_pairs, fitted, retained),
    ):
        rank, dense = dense_fit(metric, pairs)
        np.testing.assert_equal(rank, expected_rank)
        np.testing.assert_allclose(dense, anchor, atol=record[name]["atol"], rtol=0, equal_nan=False)
        record[name]["aux_rank"] = rank
        record[name]["svd_max_error"] = float(np.max(np.abs(dense - anchor)))
    print(json.dumps(record, allow_nan=False))
