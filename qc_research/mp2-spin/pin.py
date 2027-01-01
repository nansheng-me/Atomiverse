"""Check a water reference record on stdin by enumerating spin determinants."""

import json
import sys
from itertools import combinations, product
from math import fsum

import numpy as np

# python/tests/test_hf_bindings.py, test_mp2_spin_scaling, PySCF 2.15.1.
WATER_OS_SS = (-0.033515820085086, -0.002029831561832)


def determinant_energies(eps, ovov):
    """Sum unique double excitations by occupied spin, in Hartree."""
    eps = np.asarray(eps, dtype=np.float64)
    ovov = np.asarray(ovov, dtype=np.float64)
    nocc, nvir = ovov.shape[:2]
    occupied = combinations(product(range(nocc), (0, 1)), 2)
    virtual = list(combinations(product(range(nvir), (0, 1)), 2))
    opposite, same = [], []
    for (i, si), (j, sj) in occupied:
        terms = same if si == sj else opposite
        for (a, sa), (b, sb) in virtual:
            matrix = 0.0
            if si == sa and sj == sb:
                matrix += ovov[i, a, j, b]
            if si == sb and sj == sa:
                matrix -= ovov[i, b, j, a]
            if matrix:
                energy = fsum((eps[i], eps[j], -eps[nocc + a], -eps[nocc + b]))
                terms.append(matrix**2 / energy)
    return fsum(opposite), fsum(same)


if __name__ == "__main__":
    record = json.load(sys.stdin)
    if (
        record["version"] != "2.15.1"
        or record["atom_A"] != "O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692"
        or record["basis"] != "sto-3g"
        or record["conv_tol"] != 1e-12
    ):
        raise ValueError("Expected the PySCF 2.15.1 water/STO-3G reference at RHF tolerance 1e-12")
    eps = np.asarray_chkfinite(record["eps_Ha"], dtype=float)
    ovov = np.asarray_chkfinite(record["ovov_Ha"], dtype=float)
    if eps.shape != (7,) or ovov.shape != (5, 2, 5, 2) or eps[:5].max() >= eps[5:].min():
        raise ValueError("Expected five occupied and two virtual water orbitals with a positive gap")
    channels = determinant_energies(eps, ovov)
    np.testing.assert_allclose(channels, record["os_ss_Ha"], atol=1e-12, rtol=0, equal_nan=False)
    np.testing.assert_allclose(channels, WATER_OS_SS, atol=1e-8, rtol=0, equal_nan=False)
    np.testing.assert_allclose(fsum(channels), record["corr_Ha"], atol=1e-12, rtol=0, equal_nan=False)
    print(json.dumps(record, allow_nan=False))
