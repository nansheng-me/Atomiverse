"""CPU inversion of isotropic one-dimensional spin-spiral energies."""

from collections.abc import Sequence
from decimal import Context, Decimal, localcontext
from math import ceil, cos, log10, sin, tau

import numpy as np


def _has_masked_point(values):
    # Even ma.asarray loses a row's mask inside nested sequences such as [[row]].
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes, memoryview)):
        return any(_has_masked_point(item) for item in values)
    return np.ma.is_masked(values)


def _cosine_weights(n, bits):
    """Round cos(2*pi*m/N) to a common binary scale, with guard digits."""
    scale = 1 << bits
    precision = ceil(bits * log10(2)) + 2 * len(str(n)) + 10
    with localcontext(Context(prec=precision)):
        x, y = Decimal(cos(tau / n)), Decimal(sin(tau / n))
        # Refine z = x + iy with z <- z + z(1 - z**n)/n. The error
        # squares each pass near the desired root of unity.
        for _ in range(bits.bit_length()):
            real, imag = Decimal(1), Decimal(0)
            for _ in range(n):
                real, imag = real * x - imag * y, real * y + imag * x
            x, y = x + (x * (1 - real) + y * imag) / n, y + (y * (1 - real) - x * imag) / n

        weights = []
        real, imag = Decimal(1), Decimal(0)
        for _ in range(n):
            weights.append(round(real * scale))
            real, imag = real * x - imag * y, real * y + imag * x
        return weights


def _at_limit(samples, k, factor, signed_limit):
    """Test exact equality at the primitive Nth root, using integer arithmetic."""
    n = len(samples)
    # Twice the cosine sum minus twice the signed bound, as a polynomial
    # in z = exp(2*pi*i/N), with exponents reduced modulo N.
    terms = [0] * n
    terms[0] = -2 * signed_limit
    for m, sample in enumerate(samples):
        terms[m * k % n] += factor * sample
        terms[-m * k % n] += factor * sample

    # A rational polynomial vanishing at z vanishes at all primitive roots.
    # Multiply by (1 - z**d) for each proper divisor to kill the other roots.
    for d in range(1, n):
        if n % d == 0:
            terms = [value - terms[i - d] for i, value in enumerate(terms)]
    return not any(terms)


def _wide_coefficients(rows, factors):
    """Project large energies without rounding intermediate sums or products."""
    n = rows.shape[-1]
    # Keep 64 fractional bits even after multiplying by the largest sample.
    bits = int(np.frexp(np.abs(rows).max())[1]) + 64
    weights = _cosine_weights(n, bits)
    coefficients = np.empty((len(rows), len(factors)))
    for row, result in zip(rows, coefficients, strict=True):
        ratios = [value.as_integer_ratio() for value in row]
        # All denominators are powers of two, so the largest is a common one.
        denominator = max(q for _, q in ratios)
        samples = [p * (denominator // q) for p, q in ratios]
        limit = int(np.finfo(np.float64).max) * denominator * n
        # Allow one table unit for rounding and root refinement, then doubling.
        error = 2 * sum(map(abs, samples))
        for k, factor in enumerate(factors):
            while True:
                total = factor * sum(sample * weights[m * k % n] for m, sample in enumerate(samples))
                if abs(abs(total) - (limit << bits)) > error:
                    break
                signed_limit = limit if total > 0 else -limit
                if _at_limit(samples, k, factor, signed_limit):
                    total = signed_limit << bits
                    break
                bits *= 2
                weights = _cosine_weights(n, bits)
            # Division can round a just-out-of-range exchange back to float64 max.
            if abs(total) > (limit << bits):
                raise ValueError("Fitted coefficients must be finite in float64")
            result[k] = total / ((denominator * n) << bits)
    return coefficients


def fit_spiral(energies):
    """Fit E(q) = C - sum_r J_r cos(rq) to one or more complete real meshes.

    The final axis samples q = 2*pi*m/N for m = 0, ..., N-1 in meV/site.
    A numeric memoryview uses its buffer shape, including batch axes.
    Return [..., C, J_1, ..., J_floor(N/2)] with C in meV/site and J in meV
    per forward bond. Longer ranges fold into these effective coefficients.
    On even meshes the Nyquist exchange is the negative alternating mean
    of the original samples. Large energies use wider cosine projections.
    Raise ValueError for masked, empty, nonfinite or nonreal series, or when
    opposite wave vectors differ in energy by more than 1e-12 meV/site.
    Coefficients outside the finite float64 range also raise ValueError.
    """
    if _has_masked_point(energies):
        raise ValueError("Supply every mesh point without masked energies")
    values = np.asarray(energies)
    if values.ndim == 0 or values.shape[-1] == 0:
        raise ValueError("Supply a nonempty final axis of spiral energies")
    if values.dtype.kind not in "iuf":
        raise ValueError("Spiral energies must be real numbers")
    if values.dtype.kind == "f" and isinstance(energies, Sequence):
        # NumPy can infer float64 for Python integers spanning the int64 limit.
        # Read the original sequence at the precision used for inversion.
        values = np.asarray(energies, dtype=np.longdouble)
    if not np.isfinite(values).all():
        raise ValueError("Spiral energies must be finite")

    n = values.shape[-1]
    pairs = (n - 1) // 2
    positive = values[..., 1 : pairs + 1]
    negative = values[..., : -pairs - 1 : -1]
    symmetric = np.array_equal(positive, negative)
    if not symmetric and values.dtype.kind == "f":
        # Opposite signs add magnitudes. Reject large pairs before subtraction can overflow.
        tol = np.longdouble(1e-12)
        opposite = np.signbit(positive) != np.signbit(negative)
        large = np.maximum(np.abs(positive), np.abs(negative)) > tol
        symmetric = not np.any(opposite & large) and np.all(
            np.abs(np.subtract(positive, negative, dtype=np.longdouble)) <= tol
        )
    if not symmetric:
        raise ValueError("E(q) and E(-q) must agree within 1e-12 meV/site")

    values = np.ascontiguousarray(values, dtype=np.longdouble)
    # Budget for rounding at each FFT stage and at conversion to float64.
    eps = max(16 * n.bit_length() * np.finfo(np.longdouble).eps, 2 * np.finfo(np.float64).eps)
    wide = np.max(np.abs(values), axis=-1) > 1e-12 / eps
    # A pair of Fourier bins contributes to each interior exchange.
    factors = [1] + [-2] * pairs
    if n % 2 == 0:
        factors.append(-1)
    coefficients = np.empty((*values.shape[:-1], len(factors)))
    if np.any(wide):
        coefficients[wide] = _wide_coefficients(values[wide], factors)
    if not np.all(wide):
        coefficients[~wide] = np.fft.rfft(values[~wide], norm="forward").real * factors
    return coefficients
