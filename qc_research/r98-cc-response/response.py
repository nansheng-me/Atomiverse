"""Real CC Jacobian actions for the biased two-site Hubbard model."""

import numpy as np


def _promote(values):
    """Use at least float64 before summing components, preserving wider numeric dtypes."""
    array = np.asarray(values)
    # result_type retains object, leaving sums to the boxed scalar types.
    dtype = np.float64 if array.dtype == object else np.result_type(array, np.float64)
    return array.astype(dtype, copy=False)


def _contract(coefficients, values):
    """Sum two or three products per direction without scaling the inputs."""
    c, coefficient_exp = np.frexp(coefficients)
    v, value_exp = np.frexp(np.asarray(values).T)
    products = c * v
    exponents = coefficient_exp + value_exp
    limits = np.finfo(products.dtype)
    largest = np.max(exponents, axis=-1, where=products != 0, initial=0)
    # Two extra exponent bits suffice for a sum of at most three products.
    shift = np.maximum(0, largest + 2 - limits.maxexp)
    # Nonzero mantissa products have magnitude >= 1/4. Keep terms at risk of
    # underflow unscaled so they survive cancellation of the larger products.
    scaled_exp = exponents - shift[..., None]
    defer = scaled_exp < limits.minexp + 2
    terms = np.ldexp(products, np.where(defer, exponents, scaled_exp))
    total = np.sum(terms, axis=-1, where=~defer)
    return np.ldexp(total, shift) + np.sum(terms, axis=-1, where=defer)


class Response:
    """Linearize at one (beta single, alpha single, connected double) vector or column."""

    _k = -0.8

    def __init__(self, amplitudes):
        t = _promote(amplitudes)
        if t.shape not in ((3,), (3, 1)):
            raise ValueError("Expected amplitudes of shape (3,) or (3, 1)")
        x, y, z = t.reshape(3)
        # Diagonal energies for the two doubly occupied sites (Hartree).
        a, b = 1.5 - 1.0, 1.5 + 1.0
        self._j11 = -a - 2 * self._k * x
        self._j22 = -a - 2 * self._k * y
        self._j31 = _contract((a + b, -2 * self._k), (y, z))
        self._j32 = _contract((a + b, -2 * self._k), (x, z))
        self._j33 = b - a - 2 * self._k * (x + y)

    def right(self, v):
        """Apply J to a vector or a batch of columns, returning Hartree."""
        p, q, r = _promote(v)
        return np.array(
            [
                _contract((self._j11, self._k), (p, r)),
                _contract((self._j22, self._k), (q, r)),
                _contract((self._j31, self._j32, self._j33), (p, q, r)),
            ]
        )

    def left(self, w):
        """Apply J transpose to a vector or a batch of columns, returning Hartree."""
        p, q, r = _promote(w)
        return np.array(
            [
                _contract((self._j11, self._j31), (p, r)),
                _contract((self._j22, self._j32), (q, r)),
                _contract((self._k, self._k, self._j33), (p, q, r)),
            ]
        )
