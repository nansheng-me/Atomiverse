"""CPU blocking estimates for independent replicas of a stationary chain."""

import math

import numpy as np


def blocking(samples, block_size):
    """Return per-row mean variances Q, a typical single-chain SE and the grand-mean SE.

    Rows must be independent replicas with finite real samples in time order.
    Each row must divide into at least two complete blocks of equal length.
    Keep exact block sum differences for integer and binary floating-point
    samples. Compute both SEs from unrounded variances before returning float64 Q.
    """
    # A floating replica must not force integer samples through float64.
    rows = np.asarray(samples, dtype=None if isinstance(samples, np.ndarray) else object)
    if rows.ndim != 2 or not rows.size or rows.dtype.kind not in "iufO":
        raise ValueError("Supply a nonempty real matrix with one chain per row")
    if (
        isinstance(block_size, (bool, np.timedelta64))
        or not isinstance(block_size, (int, np.integer))
        or block_size <= 0
    ):
        raise ValueError("Block size must be a positive integer")
    b = int(block_size)
    m, n = rows.shape
    k, remainder = divmod(n, b)
    if remainder or k < 2:
        raise ValueError("Each row must contain at least two whole blocks with no remainder")

    # Every denominator is a power of two. Accumulate in the smallest
    # unit of each row so even cancellation between blocks is exact.
    contrasts = np.empty((m, k), dtype=np.longdouble)
    for i, row in enumerate(rows):
        values = row.tolist()
        if rows.dtype.kind == "O":
            for j, x in enumerate(values):
                if isinstance(x, np.integer) and not isinstance(x, np.timedelta64):
                    values[j] = int(x)
                elif isinstance(x, bool) or not isinstance(x, (int, float, np.floating)):
                    raise ValueError("Chain samples must be real numbers")
        try:
            ratios = [x.as_integer_ratio() for x in values]
        except (OverflowError, ValueError) as error:
            raise ValueError("Chain samples must be finite") from error
        scale = max(den for _, den in ratios)
        units = [num * (scale // den) for num, den in ratios]
        sums = [sum(units[j : j + b]) for j in range(0, n, b)]
        # Read the exact binary exponent and significand together. Even
        # when a contrast fits, scale alone can exceed longdouble's range.
        exponent = 1 - scale.bit_length()
        contrasts[i] = [f"{hex(s - sums[0])}p{exponent}" for s in sums]

    # Var(Y) / k = k Var(Y / k). The scaled sum of squares is at most Q.
    contrasts /= n
    q = contrasts.var(axis=1, ddof=1) * k
    single_se = float(np.sqrt(q.mean()))
    return q.astype(np.float64), single_se, single_se / math.sqrt(m)
