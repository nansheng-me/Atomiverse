"""CPU single-row updates of a real three-particle Slater determinant."""

import warnings
from math import isfinite
from typing import NamedTuple

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve

_IDENTITY = np.eye(3)


class Move(NamedTuple):
    """Signed ratio (undefined outside the box), decision and dense fallback flag."""

    ratio: float | None
    accepted: bool
    dense: bool


def _determinant(matrix):
    # Factor the differences before squaring can erase a near-node separation.
    x, y, z = matrix[:, 1]
    return float((y - x) * (z - x) * (z - y))


def _valid_inverse(matrix, inverse, tolerance):
    return np.isfinite(inverse).all() and all(
        np.linalg.norm(product - _IDENTITY, np.inf) <= tolerance for product in (matrix @ inverse, inverse @ matrix)
    )


def _inverse(matrix):
    try:
        with warnings.catch_warnings(action="error", category=LinAlgWarning):
            factors = lu_factor(matrix)
    except LinAlgWarning as exc:
        raise np.linalg.LinAlgError("Slater matrix is singular in float64") from exc
    inverse = lu_solve(factors, _IDENTITY)
    x, y, z = matrix[:, 1]
    near_node = min(abs(x - y), abs(x - z), abs(y - z)) <= 1e-8
    if not _valid_inverse(matrix, inverse, 1e-6 if near_node else 1e-11):
        raise np.linalg.LinAlgError("Unstable Slater inverse in float64")
    return inverse


class Slater:
    """One labeled walker starting at (-1, 0, 1). Array properties return snapshots."""

    def __init__(self):
        self._a = np.array([[1.0, x, x * x] for x in (-1.0, 0.0, 1.0)])
        self._det = _determinant(self._a)
        self._b = np.asfortranarray(_inverse(self._a))
        self._roundoff = 0.0

    @property
    def coordinates(self):
        return tuple(self._a[:, 1].tolist())

    @property
    def matrix(self):
        return self._a.copy()

    @property
    def determinant(self):
        return self._det

    @property
    def inverse(self):
        return self._b.copy(order="F")

    def move(self, i: int, position: float, uniform: float) -> Move:
        """Try replacing particle i's coordinate.

        Raise LinAlgError without changing the walker if the accepted trial
        has no numerically stable float64 inverse.
        """
        if not 0 <= i < len(self._a) or not isfinite(position) or not 0 <= uniform < 1:
            raise ValueError("Expected particle 0..2, a finite position and a uniform in [0,1)")
        if not -4 <= position <= 4:
            return Move(None, False, False)
        position = float(position)
        trial = self._a.copy()
        trial[i] = (1.0, position, position * position)
        # The cached inverse can drift enough to reverse a strict decision.
        det = _determinant(trial)
        if det == 0.0:
            return Move(0.0, False, False)
        ratio = det / self._det
        column = self._b[:, i]
        pivot = float(trial[i] @ column)
        dense = bool(self._roundoff > 1e-12 or not isfinite(pivot) or abs(pivot) <= 1e-8)
        if uniform >= min(1.0, abs(ratio)) ** 2:
            return Move(ratio, False, dense)

        if not dense:
            delta = trial[i] - self._a[i]
            inverse = self._b - np.outer(column, delta @ self._b) / pivot
            dense = not _valid_inverse(trial, inverse, 1e-11)
        if dense:
            inverse = _inverse(trial)
        self._a = trial
        self._b = np.asfortranarray(inverse)
        self._det = det
        # Estimate accumulated dot-product error. Even a fresh solve has
        # condition-dependent error that the next update can amplify.
        condition = np.linalg.norm(self._a, np.inf) * np.linalg.norm(self._b, np.inf)
        self._roundoff = (0.0 if dense else self._roundoff) + len(trial) * np.finfo(float).eps * condition
        return Move(ratio, True, dense)
