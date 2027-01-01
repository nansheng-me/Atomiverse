"""Exact singlet/triplet reference for the thermal spin dimer."""

import json
from fractions import Fraction
from math import log, pi

J = 1.5
BETA = (log(2) / J, log(4) / J)
Q = (0.0, pi / 3, -pi / 3, pi, -pi)


def pins():
    """Yield one record per (beta, q), rounding rational observables only at output."""
    for beta, r in zip(BETA, (Fraction(1, 2), Fraction(1, 4)), strict=True):
        partition = 1 + 3 * r
        correlation = (r - 1) / (4 * partition)
        for q, cosine in zip(Q, (1, Fraction(1, 2), Fraction(1, 2), -1, -1), strict=True):
            absorption = (1 - cosine) / (4 * partition)
            elastic = r * (1 + cosine) / (2 * partition)
            yield {
                "beta": beta,
                "q": q,
                "omega": [-J, 0.0, J],
                "weights": [float(r * absorption), float(elastic), float(absorption)],
                "static": float(Fraction(1, 4) + cosine * correlation),
            }


if __name__ == "__main__":
    for record in pins():
        print(json.dumps(record, allow_nan=False))
