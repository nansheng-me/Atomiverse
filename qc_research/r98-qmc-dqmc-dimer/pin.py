"""Independent grand-canonical traces for the shifted Hubbard dimer."""

import numpy as np


def traces(t, u, beta, grid):
    """Return the exact trace, spectral formula and split traces by slice count."""
    t, u, beta = float(t), float(u), float(beta)
    # One spin in the order vacuum, left, right, both. Hopping preserves parity.
    hopping = np.zeros((4, 4))
    hopping[1, 2] = hopping[2, 1] = -t
    kinetic = np.kron(hopping, np.eye(4)) + np.kron(np.eye(4), hopping)
    shifted = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) - 0.5
    interaction = u * (shifted @ shifted.T).ravel()

    levels = np.linalg.eigvalsh(kinetic + np.diag(interaction))
    exact = np.exp(-beta * levels).sum()
    analytic = 6 * np.cosh(beta * u / 2) + 8 * np.cosh(beta * t) + 2 * np.cosh(beta * np.hypot(2 * t, u / 2))
    energies, modes = np.linalg.eigh(kinetic)
    split = {}
    for slices in grid:
        delta = beta / slices
        half = (modes * np.exp(-delta * energies / 2)) @ modes.T
        step = (half * np.exp(-delta * interaction)) @ half
        split[slices] = np.trace(np.linalg.matrix_power(step, slices))
    return exact, analytic, split


if __name__ == "__main__":
    for t, u, beta in [(1.0, 2.0, 1.0), (1.0, 0.0, 1.0), (0.0, 2.0, 1.0)]:
        exact, analytic, split = traces(t, u, beta, (1, 2, 4, 8))
        print(t, u, beta, "ED", exact, "analytic", analytic)
        np.testing.assert_allclose(exact, analytic, rtol=0, atol=1e-12)
        for slices, value in split.items():
            print(
                slices,
                4**slices,
                "trace",
                value,
                "abs bias",
                abs(value - exact),
                "rel bias",
                abs(value / exact - 1),
            )
