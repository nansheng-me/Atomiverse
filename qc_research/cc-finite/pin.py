"""Independent scalar CC reference. Run as a script for the offline PySCF pin."""

import json
import math
import sys
from fractions import Fraction

import numpy as np

ATOL = 1e-14
MAX = sys.float_info.max


def cases():
    """Yield binary64 inputs with distinct numerators in row-major order."""
    energies = {
        "one_pair": ([-1.0], [1.0]),
        "unequal": ([-2.0, -0.5], [0.25, 1.0, 3.0]),
        "boundary": ([-MAX / 2], [0.0]),
        "nan": ([math.nan], [1.0]),
        "positive_infinity": ([-1.0], [math.inf]),
        "negative_infinity": ([-math.inf], [1.0]),
        "subtraction_overflow": ([-MAX], [MAX]),
        "zero": ([0.5], [0.5]),
        "inverted": ([1.0], [0.5]),
        "doubles_overflow": ([-0.75 * MAX], [0.0]),
        "late_overflow": ([-1.0, -0.30 * MAX], [0.0, 0.30 * MAX]),
    }
    for name, (occupied, virtual) in energies.items():
        o, v = len(occupied), len(virtual)
        count = o * v
        n1 = np.arange(1, count + 1, dtype=float).reshape(o, v)
        n2 = np.arange(count + 1, count + count**2 + 1, dtype=float).reshape(o, o, v, v)
        if name == "boundary":
            n1.fill(MAX / 2)
            n2.fill(MAX)
        yield name, (np.array(occupied), np.array(virtual), n1, n2)


def denominators(occupied, virtual):
    """Check each rounded difference and every ordered pair, including repeats."""
    o, v = len(occupied), len(virtual)
    d1 = np.empty((o, v))
    d2 = np.empty((o, o, v, v))
    for i, a in np.ndindex(d1.shape):
        gap = float(occupied[i]) - float(virtual[a])
        if not math.isfinite(gap) or gap >= 0:
            raise ValueError("singles")
        d1[i, a] = gap
    for i, j, a, b in np.ndindex(d2.shape):
        pair = float(d1[i, a]) + float(d1[j, b])
        if not math.isfinite(pair) or pair >= 0:
            raise ValueError("doubles")
        d2[i, j, a, b] = pair
    return d1, d2


def quotients(numerator, denominator):
    """Round the exact rational quotient of two binary64 values once."""
    result = np.empty(denominator.shape)
    for index in np.ndindex(result.shape):
        result[index] = float(Fraction(float(numerator[index])) / Fraction(float(denominator[index])))
    return result


def main():
    import pyscf

    records = []
    for name, (occupied, virtual, n1, n2) in cases():
        record = {
            "name": name,
            "occupied": [x if math.isfinite(x) else str(x) for x in occupied.tolist()],
            "virtual": [x if math.isfinite(x) else str(x) for x in virtual.tolist()],
            "n1": n1.tolist(),
            "n2": n2.tolist(),
        }
        try:
            d1, d2 = denominators(occupied, virtual)
        except ValueError as error:
            record["reject"] = str(error)
        else:
            gaps = occupied[:, None] - virtual
            np.testing.assert_array_equal(d1, gaps)
            np.testing.assert_array_equal(d2, pyscf.lib.direct_sum("ia,jb->ijab", gaps, gaps))
            record["t1"] = quotients(n1, d1).tolist()
            record["t2"] = quotients(n2, d2).tolist()
        records.append(record)
    pin = {"pyscf": pyscf.__version__, "atol": ATOL, "rtol": 0, "boundary_atol": 0, "cases": records}
    print(json.dumps(pin, allow_nan=False))


if __name__ == "__main__":
    main()
