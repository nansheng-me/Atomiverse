#!/usr/bin/env python3
"""Exact grand canonical trace and bosonic Fourier integral for the Hubbard atom."""

import json
import math
from itertools import product


def atomic_trace(u, betas, n_tau):
    """Yield the zero-field spin variance, occupation moment and χzz per β."""
    states = list(product((0, 1), repeat=2))
    energies = [u * (up - 0.5) * (down - 0.5) for up, down in states]
    ground = min(energies)
    spins = [(up - down) / 2 for up, down in states]
    moments = [up + down - 2 * up * down for up, down in states]

    for beta in betas:
        weights = [math.exp(-beta * (energy - ground)) for energy in energies]
        partition = math.fsum(weights)
        rho = [weight / partition for weight in weights]
        mean = math.fsum(p * s for p, s in zip(rho, spins, strict=True))
        second = math.fsum(p * s**2 for p, s in zip(rho, spins, strict=True))
        variance = second - mean**2
        # Conserved spin gives a constant connected correlator, even at U = 0.
        yield {
            "u": u,
            "beta": beta,
            "variance": variance,
            "moment2": math.fsum(p * m for p, m in zip(rho, moments, strict=True)),
            "chi_zz": [beta * variance] + [0.0] * (n_tau - 1),
        }


if __name__ == "__main__":
    grid = (0.125, 0.5, 1.0, 4.0, 16.0, 64.0)
    cases = [row for u in (0.0, 2.0) for row in atomic_trace(u, grid, 17)]
    print(json.dumps(cases, allow_nan=False))
