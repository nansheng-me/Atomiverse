#!/usr/bin/env python3
"""Exact dyadic two-transition BSE inputs and analytic expectations in Hartree."""

import json

import numpy as np


def blocks(m, n):
    """Convert M = A - B and N = A + B to the two JSON input blocks."""
    return {"a": ((n + m) / 2).tolist(), "b": ((n - m) / 2).tolist()}


if __name__ == "__main__":
    p = np.array([[1, 1], [0, 2]])
    q = np.array([[1, 0], [-0.5, 0.5]])  # P^(-T)
    cases = []
    for u, v in [(1, 1), (1, -1), (-1, 1), (1, 0), (-1, -1)]:
        m = p @ np.diag([u, 2]) @ p.T
        n = q @ np.diag([v, 2]) @ q.T
        case = {"u": u, "v": v, **blocks(m, n)}
        if u * v < 0:
            case["reject"] = "imaginary pair"
        elif u * v == 0:
            case["reject"] = "double zero"
        elif v < 0:
            case["reject"] = "negative norm"
        else:
            # The only stable member of this deck has u = v = 1.
            x, y = (p + q) / 2, (p - q) / 2
            case["omega"] = [1, 2, -1, -2]
            case["z"] = np.block([[x, y], [y, x]]).tolist()
        cases.append(case)

    # In the sum/difference basis, MN has eigenvalues (1/128, 0) and (2, 2d).
    singular_m = blocks(np.full((2, 2), 0.5), np.array([[513, -511], [-511, 513]]) / 256)
    d = 2**-25
    soft = blocks(np.eye(2), np.array([[1 + d, 1 - d], [1 - d, 1 + d]]))
    soft["omega"] = [2**-12, np.sqrt(2), -(2**-12), -np.sqrt(2)]

    # N has rank one and MN = N / 1024, so one squared frequency is exactly zero.
    n = np.outer([7, 5], [7, 5]) / 64
    singular_n = blocks(1185 * np.eye(2) / 1024 - n, n)
    data = {"cases": cases, "singular_m": singular_m, "singular_n": singular_n, "soft": soft}
    print(json.dumps(data, allow_nan=False))
