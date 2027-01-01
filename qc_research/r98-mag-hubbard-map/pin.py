"""Independent dense two-electron reference in the alpha-site, beta-site basis."""

import numpy as np

RATIOS = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 9.0, 16.0, 32.0, 64.0])


def spin_sectors(ratios):
    """Return the (1,1) Hamiltonians in order 00, 01, 10, 11 and the (2,0) energy."""
    h = np.array([[0.0, -1.0], [-1.0, 0.0]])
    eye = np.eye(2)
    kinetic = np.kron(h, eye) + np.kron(eye, h)
    interaction = np.diag([1.0, 0.0, 0.0, 1.0])
    return kinetic + ratios[:, None, None] * interaction, np.trace(h)


if __name__ == "__main__":
    matrices, triplet = spin_sectors(RATIOS)
    print("U/t   E0/t   E1/t   E2/t   E3/t   gap/t   fractional_error")
    for x, levels in zip(RATIOS, np.linalg.eigvalsh(matrices), strict=True):
        gap = triplet - levels[0]
        print(x, *levels, gap, 4 / x / gap - 1 if x else None)
