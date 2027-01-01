"""Finite-q electron and hole pairing on a full three-dimensional mesh."""

from fractions import Fraction
from numbers import Integral, Rational, Real

import numpy as np

_STEP_TOLERANCE = Fraction(1, 10**12)


def _components(values, kind, message):
    # Iterating arrays directly preserves masks and the units of time scalars.
    if not isinstance(values, np.ndarray):
        values = np.asarray(values, dtype=object)
    if values.shape != (3,) or any(isinstance(x, (bool, np.timedelta64)) or not isinstance(x, kind) for x in values):
        raise ValueError(message)
    return values


class FiniteQMesh:
    """Store the C-ordered hole coordinates for three positive integer extents."""

    def __init__(self, mesh):
        message = "mesh must contain three positive integers"
        dims = _components(mesh, Integral, message)
        if any(n <= 0 for n in dims):
            raise ValueError(message)
        self._mesh = tuple(map(int, dims))
        grid = np.indices(self._mesh, dtype=np.int64)
        self._holes = np.ascontiguousarray(grid.reshape(3, -1).T)

    def pairs(self, q):
        """Return electron indices (N,) and signed images (N, 3) for k_h + q = k_e + G."""
        transfer = _components(q, Real, "expected three real fractional reciprocal components")
        steps = []
        for n, x in zip(self._mesh, transfer, strict=True):
            # Scaling a large float first can round away an entire mesh step.
            if isinstance(x, (float, np.floating)):
                if not np.isfinite(x):
                    raise ValueError("q must be finite")
                component = Fraction(*x.as_integer_ratio())
            elif isinstance(x, Rational):
                # A Fraction can retain fixed-width NumPy integers in both fields.
                component = Fraction(int(x.numerator), int(x.denominator))
            else:
                component = x
            step = n * component
            shift = round(step)
            if not -(2**63) <= shift <= 2**63 - n:
                raise ValueError("q must give finite signed 64-bit shifted coordinates")
            if abs(step - shift) > _STEP_TOLERANCE:
                raise ValueError("q is not commensurate with the mesh")
            steps.append(shift)

        # The common grid origin cancels. Floor division keeps j in [0, n).
        images, j = np.divmod(self._holes + steps, self._mesh)
        return np.ravel_multi_index(j.T, self._mesh), images
