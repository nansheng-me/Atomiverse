"""Analytic CAS(2,1) reference from tests/cpu/scf/test_casscf.cpp:475-500."""

import json
from fractions import Fraction
from math import sqrt
from numbers import Integral

import numpy as np


def cases():
    """Yield stationary points in principal and 45-degree external frames."""
    energies = (-2.0, -1.0, 1.0)
    s = 1 / sqrt(2)
    directions = ((1, 0), (0, 1), (s, s), (s, -s))
    for occupied, label in enumerate(("minimum", "saddle", "maximum")):
        external = [j for j in range(3) if j != occupied]
        gaps = [4 * (energies[j] - energies[occupied]) for j in external]
        for rotated in (False, True):
            axes = directions[2:] if rotated else directions[:2]
            frame = [[int(i == occupied), 0, 0] for i in range(3)]
            for i, j in enumerate(external):
                frame[j][1:] = [axis[i] for axis in axes]

            # Resolve each direction in the original eigenbasis. Its curvature
            # is a weighted mean of the gaps, independent of polarization.
            curvatures = []
            for x, y in directions:
                u = x * axes[0][0] + y * axes[1][0]
                v = x * axes[0][1] + y * axes[1][1]
                curvatures.append(gaps[0] * u**2 + gaps[1] * v**2)
            yield {
                "units": {"energies": "Ha", "slopes": "Ha/rad", "curvature": "Ha/rad^2"},
                "energies": energies,
                "frame": frame,
                "rotated": rotated,
                "directions": directions,
                "curvatures": curvatures,
                "slopes": [0.0, 0.0],
                "spectrum": sorted(gaps),
                "diagnosis": label,
            }


def _fraction(value):
    if isinstance(value, Integral):
        return Fraction(int(value))
    if not isinstance(value, (float, np.floating)) or not np.isfinite(value):
        raise ValueError("h must contain finite real entries")
    return Fraction(*value.as_integer_ratio())


def stationary_derivatives(h, frame):
    """Dense float64 gaps for a symmetric h and a complete orthonormal frame with stationary first column."""
    if np.iscomplexobj(h) or np.iscomplexobj(frame):
        raise ValueError("h and frame must be real")
    # Preserve mixed signed and unsigned integers in nested sequences.
    h = np.asarray(h, dtype=object)
    frame = np.asarray_chkfinite(frame, dtype=np.float64)
    if h.ndim != 2 or not h.size or h.shape[0] != h.shape[1] or frame.shape != h.shape:
        raise ValueError("h and frame must be nonempty square matrices of the same shape")
    if not np.allclose(frame.T @ frame, np.eye(len(h)), rtol=0, atol=1e-12):
        raise ValueError("frame columns must be orthonormal")
    c, external = frame[:, 0], frame[:, 1:]
    # Rounding the midpoint of adjacent entries can erase a nonzero slope.
    exact = np.vectorize(_fraction, otypes=[object])
    entries = exact(h)
    if np.any(abs(entries - entries.T) > 1e-12):
        raise ValueError("h must be symmetric")
    symmetric = (entries + entries.T) / 2
    slopes = np.asarray(4 * (exact(external).T @ (symmetric @ exact(c))), dtype=np.float64)
    if np.linalg.norm(slopes) > 1e-12:
        raise ValueError("gap reference requires a stationary occupied orbital")
    # A scalar shift leaves all eigenvalue gaps unchanged. Remove it before
    # the float64 eigensolve so it cannot mask a resolved diagonal splitting.
    pivot = np.argmax(np.abs(c))
    np.fill_diagonal(symmetric, symmetric.diagonal() - symmetric[pivot, pivot])
    energies, orbitals = np.linalg.eigh(symmetric.astype(np.float64))
    occupied = np.argmax(np.abs(orbitals.T @ c))
    gaps = 4 * (energies - energies[occupied])
    axes = orbitals.T @ external
    axes /= np.linalg.norm(axes, axis=0)
    return slopes, (axes.T * gaps) @ axes, np.delete(gaps, occupied)


if __name__ == "__main__":
    for case in cases():
        print(json.dumps(case, allow_nan=False))
