"""Delete-one uncertainty for a ratio of paired block sums."""

from fractions import Fraction
from math import frexp, fsum, isfinite, isqrt, ldexp, sqrt
from numbers import Real
from statistics import pvariance
from sys import float_info


def _blocks(values):
    blocks = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError("blocks must contain finite real numbers")
        blocks.append(Fraction(float(value)))
    return blocks


def _checked_ratio(num, den, magnitude, index=None):
    sample = "full sample" if index is None else f"deleted index {index}"
    if 10**12 * abs(den) <= magnitude:
        raise ValueError(f"unsafe denominator in {sample}")
    ratio = num / den
    try:
        float(ratio)
    except OverflowError as exc:
        raise ValueError(f"nonfinite ratio in {sample}") from exc
    return ratio


def ratio_error(x, y):
    """Return the ratio of sums and its paired jackknife standard error.

    Supply at least two equally weighted independent blocks per column.
    ValueError identifies an unsafe full denominator or a zero-based deletion.
    OverflowError indicates a standard error too large for binary64.
    The cutoff and differences between retained ratios use exact binary64 inputs.
    """
    x, y = _blocks(x), _blocks(y)
    n = len(x)
    if n < 2 or n != len(y):
        raise ValueError("need equal lengths and at least two paired blocks")

    total_x, total_y = sum(x), sum(y)
    magnitude = sum(map(abs, y))
    ratio = _checked_ratio(total_x, total_y, magnitude)
    ratios = [
        _checked_ratio(total_x - a, total_y - b, magnitude - abs(b), i)
        for i, (a, b) in enumerate(zip(x, y, strict=True))
    ]

    # Subtract a retained ratio exactly before rounding away a common offset.
    offsets = [r - ratios[0] for r in ratios]
    largest = max(map(abs, offsets))
    exponent = largest.numerator.bit_length() - largest.denominator.bit_length()
    scale = Fraction(2) ** exponent
    scaled = [float(delta / scale) for delta in offsets]
    center = fsum(scaled) / n
    spread = fsum((r - center) ** 2 for r in scaled)
    scaled_error = sqrt((n - 1) / n * spread)
    if frexp(scaled_error)[1] + exponent < float_info.max_exp:
        return float(ratio), ldexp(scaled_error, exponent)

    # Rounding the offsets can cross the overflow boundary in either direction.
    variance = (n - 1) * pvariance(ratios)
    root = isqrt(variance.numerator // variance.denominator)
    # At this scale all binary64 rounding midpoints are integers. Preserve
    # exact ties and put any nonintegral root strictly between the same integers.
    error = root if root**2 == variance else root + Fraction(1, 2)
    return float(ratio), float(error)
