#!/usr/bin/env python3
"""Zero-temperature longitudinal XX ring moments from Jordan-Wigner fermions."""

import json
from math import cos, fsum, tau

SITES, UP, EXCHANGE = 10, 4, 1.0


def reference():
    """Return the fixed even-sector particle-hole sums in momentum order."""
    modes = range(SITES)
    # An even number of fermions gives an antiperiodic boundary condition.
    energy = [-EXCHANGE * cos(tau * (ell + 0.5) / SITES) for ell in modes]
    occupied = {ell % SITES for ell in range(-UP // 2, UP // 2)}
    gap = min(energy[i] for i in modes if i not in occupied) - max(energy[i] for i in occupied)
    if gap <= 0:
        raise ValueError("Expected a closed shell")

    m0, m1, m2 = [], [], []
    for m in modes:
        gaps = []
        for ell in occupied:
            target = (ell - m) % SITES
            if target not in occupied:
                gaps.append(energy[target] - energy[ell])
        m0.append(len(gaps) / SITES)
        m1.append(fsum(gaps) / SITES)
        m2.append(fsum(delta * delta for delta in gaps) / SITES)

    return {
        "L": SITES,
        "N": UP,
        "J": EXCHANGE,
        "m": list(modes),
        "E0": fsum(energy[i] for i in occupied),
        "gap": gap,
        "elastic": (UP - SITES / 2) ** 2 / SITES,
        "M0": m0,
        "M1": m1,
        "M2": m2,
    }


if __name__ == "__main__":
    print(json.dumps(reference(), allow_nan=False))
