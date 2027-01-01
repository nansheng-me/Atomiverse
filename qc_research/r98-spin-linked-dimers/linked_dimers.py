"""Zero-field thermodynamics of two linked spin-half dimers in units of J."""

from math import hypot, isfinite, sqrt

import numpy as np


def multiplets(link):
    """Return (spin, energy) pairs, one per multiplet, for K/J = link."""
    link = float(link)
    if not isfinite(link):
        raise ValueError("K/J must be finite")

    # The two singlets mix under the link. Reflection splits the M=1
    # sector into an even triplet and quintet, and two odd triplets.
    singlet = hypot(link - 1, sqrt(3)) / 2
    odd = hypot(1, link) / 2
    quarter = link / 4
    return (
        (0, -0.5 - quarter - singlet),
        (0, -0.5 - quarter + singlet),
        (1, -0.5 + quarter),
        (1, -quarter - odd),
        (1, -quarter + odd),
        (2, 0.5 + quarter),
    )


def susceptibility(link, temperature):
    """Return whole-cluster Jχ for scalar K/J and scalar or array T/J > 0."""
    t = np.asarray(temperature, dtype=np.float64)
    if not np.all(np.isfinite(t) & (t > 0)):
        raise ValueError("T/J must be finite and positive")

    spin, energy = np.asarray(multiplets(link)).T
    degeneracy = 2 * spin + 1
    moment = spin * (spin + 1) * degeneracy / 3
    weights = np.exp((energy.min() - energy) / t[..., None])
    return (weights @ moment) / (weights @ degeneracy) / t
