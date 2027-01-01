"""Exact Pulay pins with independently chosen suffixes and an offline PySCF check."""

import json
import platform
from fractions import Fraction
from math import sumprod

import numpy as np
import pyscf
from pyscf.lib.diis import DIIS

ATOL = 1e-12
U = (1, 0, 0)
V = (0, 2, 0)
# Error stream and zero-based surviving indices for every prefix.
CASES = {
    "duplicate_recovery": ((U, U, V), ((0,), (1,), (1, 2))),
    "one_eviction": ((U, V, U), ((0,), (0, 1), (1, 2))),
    "two_evictions": ((U, V, V), ((0,), (0, 1), (2,))),
    "singular_gram": ((U, (2, 0, 0)), ((0,), (0, 1))),
}


def pins():
    """Yield a record for each insertion, independent of the research mixer."""
    basis = np.eye(3, dtype=int)
    for name, (errors, suffixes) in CASES.items():
        for step, retained in enumerate(suffixes):
            weights = (Fraction(1),)
            if len(retained) == 2:
                a, b = (errors[i] for i in retained)
                delta = tuple(y - x for x, y in zip(a, b, strict=True))
                t = Fraction(sumprod(b, delta), sumprod(delta, delta))
                weights = (t, 1 - t)

            # Basis amplitudes put each exact weight in its original slot.
            expected = [0.0] * len(basis)
            reference = DIIS(incore=True)
            for i, weight in zip(retained, weights, strict=True):
                expected[i] = float(weight)
                result = reference.update(basis[i].astype(float), xerr=np.array(errors[i], dtype=float))
            np.testing.assert_allclose(result, expected, atol=ATOL, rtol=0, equal_nan=False)
            yield {
                "case": name,
                "step": step,
                "depth": 3,
                "amp": basis[step].tolist(),
                "err": errors[step],
                "retained": retained,
                "weights": list(map(str, weights)),
                "amplitude": expected,
                "pyscf_amplitude": result.tolist(),
                "atol": ATOL,
                "rtol": 0,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pyscf": pyscf.__version__,
            }


if __name__ == "__main__":
    for record in pins():
        print(json.dumps(record, allow_nan=False))
