#!/usr/bin/env python3
"""Analytic spectral data for two nonunitary similarities and a Jordan defect."""

import json

import numpy as np


def encode_complex(value):
    return {"real": value.real.tolist(), "imag": value.imag.tolist()}


def reference(delta, z):
    identity = np.eye(3)
    # The outer product uses a transpose, so v.T @ u = 0 and N squared vanishes.
    nilpotent = np.outer([1, 1j, 1], [1, 0.5j, -0.5])
    s, t = identity + nilpotent, identity - nilpotent
    roots = np.array([1, 1 + delta, 3])
    a = (s * roots) @ t
    projectors = [s[:, c] @ t[c, :] for c in (slice(2), slice(2, 3))]
    response = (s / (z - roots)) @ t
    dense = np.linalg.solve(z * identity - a, identity)
    np.testing.assert_allclose(response, dense, rtol=0, atol=1e-12, equal_nan=False)
    return {
        "delta": delta,
        "matrix": a,
        "spectrum": roots.tolist(),
        "right": projectors,
        "left": [p.conj().T for p in projectors],
        "response": response,
    }


if __name__ == "__main__":
    shift = np.complex128(2 + 0.5j)
    # (J - I)x = (x2, 0, 2*x3), leaving only x1 free at a double root.
    jordan = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 3]], dtype=complex)
    spectrum = jordan.diagonal().real.tolist()
    defect = {
        "matrix": jordan,
        "spectrum": spectrum,
        "multiplicity": spectrum.count(1),
        "nullity": 1,
    }
    defect["reject"] = defect["nullity"] < defect["multiplicity"]
    data = {"z": shift, "cases": [reference(d, shift) for d in (2**-26, 0)], "defect": defect}
    print(json.dumps(data, default=encode_complex, allow_nan=False))
