"""Independent thermal trace of the half-filled Hubbard atom, per spin."""

from math import exp

DECKS = ((4, 0), (4, 2), (8, 2))
FRACTIONS = (0, 0.0001, 0.013, 0.125, 0.25, 0.477, 0.5, 0.75, 0.875, 0.987, 0.9999, 1)


def thermal_trace(beta, u, tau):
    """Evaluate the two allowed transitions at 0+ through beta- (eV, inverse eV)."""
    a = u / 2
    partition = 2 * (1 + exp(-beta * a))
    return -(exp(-a * tau) + exp(-a * (beta - tau))) / partition


if __name__ == "__main__":
    for beta, u in DECKS:
        print(beta, u, [thermal_trace(beta, u, beta * x) for x in FRACTIONS])
