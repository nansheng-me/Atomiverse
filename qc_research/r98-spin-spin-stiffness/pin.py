"""Independent Jordan–Wigner energies and exact zero-twist stiffness for J = 1."""

import json
from math import cos, fsum, isclose, pi, sin


def fermion_ground_state(length, phi):
    """Return (total energy, up spins) on the central twist branch, |phi| < pi."""
    if length < 4 or length % 2 or not abs(phi) < pi:
        raise ValueError("Require even length >= 4 and |phi| < pi")

    # The closing hop crosses N - 1 fermions. Odd N is periodic, even N antiperiodic.
    levels = [sorted(cos((2 * pi * m + delta + phi) / length) for m in range(length)) for delta in (pi, 0.0)]
    scale = -cos(phi / length) / sin(pi / length)
    energies = [0.0]
    for n in range(1, length + 1):
        # The N-2 sector uses the same sorted spectrum. Add just the new levels.
        spectrum = levels[n % 2]
        energy = spectrum[0] if n == 1 else fsum((energies[n - 2], spectrum[n - 2], spectrum[n - 1]))
        if not isclose(energy, scale * sin(pi * n / length), rel_tol=0, abs_tol=1e-12):
            raise ArithmeticError(f"Geometric sum mismatch for {length=}, {n=}, {phi=}")
        energies.append(energy)
    winner = min(range(length + 1), key=energies.__getitem__)
    if winner != length // 2:
        raise ArithmeticError(f"Unexpected filling for {length=}, {phi=}, {winner=}")
    # Sum the full occupied prefix once to avoid rounding between partial sums.
    return fsum(levels[winner % 2][:winner]), winner


if __name__ == "__main__":
    for length in (4, 6, 8):
        rho = 1 / (length * sin(pi / length))
        for phi in (0.0, 0.2, -0.2, 0.1, -0.1, 0.05, -0.05):
            energy, n = fermion_ground_state(length, phi)
            print(
                json.dumps(
                    {
                        "L": length,
                        "N": n,
                        "parity": "odd" if n % 2 else "even",
                        "J": 1,
                        "phi": phi,
                        "energy": energy,
                        "rho": rho,
                    }
                )
            )
