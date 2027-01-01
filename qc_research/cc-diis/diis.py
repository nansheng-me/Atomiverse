"""CPU Pulay extrapolation for flat, dimensionless CC amplitudes."""

from collections import deque
from fractions import Fraction
from math import sumprod

import numpy as np


def _exact_mix(amplitudes, errors):
    """Solve DᵀD x = Dᵀb and mix exactly before rounding each component."""
    # Write every entry as an integer times the same power of two. The
    # common factor cancels on both sides of the normal equations.
    mantissa, exponent = np.frexp(np.column_stack(errors))
    integers = np.ldexp(mantissa, 53).astype(np.int64).astype(object)
    integers <<= exponent - exponent.min()
    # Subtract only after conversion. A rounded difference can destroy
    # orthogonality to a shared offset before the exact solve even starts.
    integers[:, :-1] = integers[:, -1:] - integers[:, :-1]
    system = integers[:, :-1].T @ integers

    # Full column rank makes the Gram matrix positive definite, so every
    # leading pivot is nonzero.
    for i, row in enumerate(system):
        row[:] *= Fraction(1, row[i])
        factors = system[:, i].copy()
        factors[i] = 0
        system -= factors[:, None] * row

    # Opposing weights can lose their sum even for bounded amplitudes.
    weights = system[:, -1].tolist()
    weights.append(1 - sum(weights))
    return np.fromiter(
        (sumprod(weights, map(Fraction, values)) for values in zip(*amplitudes, strict=True)),
        dtype=np.float64,
    )


class CcAmplitudeDiis:
    """Store at most max_vectors amplitude and Jacobi increment pairs."""

    def __init__(self, max_vectors=8):
        if isinstance(max_vectors, bool) or not isinstance(max_vectors, (int, np.integer)) or max_vectors < 1:
            raise ValueError("history depth must be a positive integer")
        self._pairs = deque(maxlen=int(max_vectors))

    @property
    def size(self):
        """Number of pairs retained after truncation and retries."""
        return len(self._pairs)

    def step(self, amp, err):
        """Snapshot T_new and T_new - T_old and return a fresh float64 extrapolant."""
        amp, err = np.asarray(amp), np.asarray(err)
        if amp.ndim != 1 or amp.shape != err.shape or (self.size and amp.shape != self._pairs[-1][0].shape):
            raise ValueError("flat amplitude and error shapes must match each other and the history")
        if amp.dtype.kind not in "iuf" or err.dtype.kind not in "iuf":
            raise ValueError("amplitude and error must be real")
        amp, err = np.asarray(amp, dtype=np.float64), np.asarray(err, dtype=np.float64)
        if not np.isfinite(amp).all() or not np.isfinite(err).all():
            raise ValueError("amplitude and error must be finite")

        self._pairs.append((amp.copy(), err.copy()))
        if self.size == 1:
            return amp.copy()

        # Eliminate the newest weight using sum(c) = 1. Each retry removes
        # one column of the difference matrix while keeping the same anchor.
        amplitudes, errors = zip(*self._pairs, strict=True)
        with np.errstate(over="ignore", invalid="ignore"):
            differences = err - np.stack(errors[:-1])
            for start in range(len(amplitudes)):
                if start:
                    self._pairs.popleft()
                if self.size == 1:
                    break
                block = differences[start:].T
                if not np.isfinite(block).all():
                    continue
                # Zero rows add only a fixed cost. Keep the block shape
                # for the rank cutoff, but exclude that cost from the solve.
                rhs = np.where(block.any(axis=1), err, 0.0)
                try:
                    coeff, _, rank, singular = np.linalg.lstsq(block, rhs, rcond=None)
                except np.linalg.LinAlgError:
                    continue
                if rank != block.shape[1] or not np.isfinite(coeff).all():
                    continue
                _, exponent = np.frexp(np.max(np.abs(block)))
                target = np.ldexp(rhs, -exponent)
                # Nearly parallel columns amplify errors in D even for a small target.
                reciprocal_condition = singular[-1] / singular[0]
                if np.linalg.norm(target) <= np.ldexp(singular[-1], -exponent) * reciprocal_condition:
                    offsets = np.stack(amplitudes[start:-1])
                    offsets -= amp
                    mixed = amp + coeff @ offsets
                else:
                    try:
                        mixed = _exact_mix(amplitudes[start:], errors[start:])
                    except (OverflowError, ZeroDivisionError):
                        continue
                if np.isfinite(mixed).all():
                    return mixed
        return amp.copy()
