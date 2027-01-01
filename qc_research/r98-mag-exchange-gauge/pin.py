"""Exact Cartesian probes of a directed bond, using oriented areas for spin."""

from fractions import Fraction
from math import sumprod

Q_I = tuple(tuple(Fraction(x, 5) for x in row) for row in ((3, -4, 0), (4, 3, 0), (0, 0, 5)))
Q_J = tuple(tuple(Fraction(x, 13) for x in row) for row in ((13, 0, 0), (0, 5, -12), (0, 12, 5)))
REFLECTED_I = tuple((-x, y, z) for x, y, z in Q_I)
LOCAL = ((2, -1, 3), (4, 1, -2), (-3, 5, 6))
S_I = tuple(Fraction(x, 3) for x in (1, 2, -2))
S_J = tuple(Fraction(x, 3) for x in (2, -2, 1))
BASIS = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def areas(frame):
    """Cross consecutive spatial axes to get the three cyclic area vectors."""
    a, b, c = zip(*frame, strict=True)
    return tuple((y * w - z * v, z * u - x * w, x * v - y * u) for (x, y, z), (u, v, w) in ((b, c), (c, a), (a, b)))


def probe(q_i, q_j, local):
    """Return nine basis energies and the off-axis energy in meV."""
    left, right = areas(q_i), areas(q_j)

    def energy(first, second):
        s = tuple(sumprod(first, axis) for axis in left)
        t = tuple(sumprod(second, axis) for axis in right)
        return sum(s[i] * local[i][j] * t[j] for i in range(3) for j in range(3))

    return tuple(tuple(energy(a, b) for b in BASIS) for a in BASIS), energy(S_I, S_J)


if __name__ == "__main__":
    for label, frame in (("proper", Q_I), ("reflected", REFLECTED_I)):
        tensor, value = probe(frame, Q_J, LOCAL)
        print(label, "J_global (meV)")
        for row in tensor:
            print(*row)
        print("E (meV)", value)
