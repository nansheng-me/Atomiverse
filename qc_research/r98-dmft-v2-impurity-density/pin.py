#!/usr/bin/env python3
"""Independent Fock-space pins for the one-bath impurity at mu=0."""

import json
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import scipy
from scipy.special import expit, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qc_research.fixtures.dmft.dmft import anderson_ed


def _derivatives(h, number, interaction, beta, step):
    """Differentiate F with respect to lambda and U at fixed bath and beta."""
    directions = np.stack((number, interaction))
    shifts = step * np.array([-2, -1, 1, 2])
    perturbed = h + directions[:, None] * shifts[:, None, None]
    energies = np.linalg.eigvalsh(perturbed)
    free_energy = -logsumexp(-beta * energies, axis=-1) / beta
    n, du = (free_energy @ [1, -8, 8, -1]) / (12 * step)
    return n, du, du + n / 2 - 0.25


def reference(beta, u, epsilon_b, v):
    """Return spin-resolved Lehmann sums, fixture error and thermal derivatives."""
    # Mode order d up, d down, b up, b down. Count fermion swaps below each bit.
    operators = np.zeros((4, 16, 16))
    for j, op in enumerate(operators):
        bit = 1 << j
        for state in range(16):
            if state & bit:
                op[state ^ bit, state] = (-1) ** (state & (bit - 1)).bit_count()
    d, bath = operators[:2], operators[2:]
    occupations = d.transpose(0, 2, 1) @ d
    number = occupations.sum(axis=0)
    shifted = occupations - 0.5 * np.eye(16)
    interaction = shifted[0] @ shifted[1]
    h = u * interaction
    for impurity, b in zip(d, bath, strict=True):
        h += epsilon_b * (b.T @ b) + v * (impurity.T @ b + b.T @ impurity)

    levels, q = np.linalg.eigh(h)
    p = np.exp(-beta * (levels - levels[0]))
    p /= p.sum()
    delta = levels[None, :] - levels[:, None]
    thermal = p[:, None] + p
    occupied = thermal * expit(-beta * delta)
    a = q.T @ d @ q
    b_op = q.T @ (occupations[::-1] @ d) @ q
    n_spin = (occupied * a**2).sum(axis=(1, 2))
    pairs = (occupied * a * b_op).sum(axis=(1, 2))
    n = n_spin.sum()

    iw = 1j * np.pi * (2 * np.arange(3) + 1) / beta
    g = (thermal * a[0] ** 2 / (iw[:, None, None] - delta)).sum(axis=(1, 2))
    fixture = anderson_ed(iw, beta, u, [epsilon_b], [v])
    derivatives = []
    for step in (0.001, 0.0005):
        dn, du, pair = _derivatives(h, number, interaction, beta, step)
        derivatives.append(
            {
                "h": step,
                "n": dn,
                "dF_dU": du,
                "D": pair,
                "abs_error_n": abs(dn - n),
                "abs_error_D_by_spin": abs(pair - pairs).tolist(),
            }
        )
    return {
        "input": {"beta": beta, "U": u, "epsilon_b": epsilon_b, "V": v},
        "n_by_spin": n_spin.tolist(),
        "n": n,
        "D_by_spin": pairs.tolist(),
        "abs_error_G": abs(g - fixture).tolist(),
        "derivatives": derivatives,
    }


def cold_reference(beta, u, epsilon_b, v, precision):
    """Trace exp(−βH) by normalized squaring for the two cold regression inputs."""
    with localcontext(prec=precision):
        # Adjacent modes (d up, b up, d down, b down) hop with positive sign.
        h = np.full((16, 16), Decimal(0), dtype=object)
        half = Decimal("0.5")
        beta, u, bath, hopping = map(Decimal, (beta, u, epsilon_b, v))
        for state in range(16):
            up, down = state & 1, (state >> 2) & 1
            h[state, state] = u * (up - half) * (down - half) + bath * (state & 0b1010).bit_count()
            for mask in (0b0011, 0b1100):
                if (state & mask).bit_count() == 1:
                    h[state, state ^ mask] = hopping

        # For these pins ||x||_inf < 0.04. Each rescaling cancels in the trace.
        x = h * (-beta / 2**26)
        rho = term = np.eye(16, dtype=int).astype(object) * Decimal(1)
        for k in range(1, 41):
            term = (term @ x) / k
            rho = rho + term
        for _ in range(26):
            rho = rho @ rho
            rho /= rho.trace()
        n = sum(rho[s, s] * (s & 0b0101).bit_count() for s in range(16))
        pair = sum(rho[s, s] for s in range(16) if (s & 0b0101) == 0b0101)
        return float(n), float(pair)


if __name__ == "__main__":
    cases = [(3, 2, 0.7, 0.45), (3, 2, 0, 0.45), (3, 2, 0.7, 0), (3, 0, 0.7, 0.45)]
    print(
        json.dumps(
            {
                "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
                "units": {"beta": "1/eV", "U,epsilon_b,V,h": "eV", "G": "1/eV", "n,D,dF_dU": "1"},
                "spin_order": ["up", "down"],
                "cases": [reference(*args) for args in cases],
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
