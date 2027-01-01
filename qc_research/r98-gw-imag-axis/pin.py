"""Exact finite-spectrum pole sum using the original decimal tokens."""

import json
from fractions import Fraction
from math import sumprod
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).resolve().parents[1] / "gw-rpa" / "reference.json"
TAIL_HA = (8, 16, 32, 64)


def _pole_pair(d, u):
    # Rationalize 2/(iu-d) and -2/(iu+d). Their imaginary parts cancel.
    forward = 2 * (-d) / ((-d) ** 2 + u**2)
    backward = -2 * d / (d**2 + u**2)
    return forward + backward


def exact_pin():
    """Return complex matrices rounded only after each exact subtraction."""
    data = json.loads(REFERENCE.read_text(), parse_float=Fraction)
    energies = data["energies_Ha"]
    occupied = data["nocc"]
    real, imag = data["amplitudes_real"], data["amplitudes_imag"]
    nk, naux = len(energies), len(real[0])
    frequencies = (*data["frequencies_Ha"], *TAIL_HA)
    gaps, vectors = [], []
    for k, j in enumerate(data["destinations"]):
        for i in range(occupied):
            for a, energy in enumerate(energies[j][occupied:]):
                gaps.append(energy - energies[k][i])
                vectors.append([(real[k][p][i][a], imag[k][p][i][a]) for p in range(naux)])

    powers = [[4 * d**p for d in gaps] for p in (1, 3, 5, 7)]
    poles = [[_pole_pair(d, u) for d in gaps] for u in frequencies]
    moments = np.empty((4, naux, naux), complex)
    chi = np.empty((len(frequencies), naux, naux), complex)
    first, second, scaled = np.empty((3, len(TAIL_HA), naux, naux), complex)
    for p, q in np.ndindex(naux, naux):
        products = []
        for v in vectors:
            x, y = v[p]
            z, w = v[q]
            products.append((x * z + y * w, y * z - x * w))
        for part, entries in enumerate(zip(*products, strict=True)):
            m = [sumprod(row, entries) / nk for row in powers]
            values = [sumprod(row, entries) / nk for row in poles]
            r1 = [v + m[0] / u**2 for v, u in zip(values[-len(TAIL_HA) :], TAIL_HA, strict=True)]
            r2 = [v - m[1] / u**4 for v, u in zip(r1, TAIL_HA, strict=True)]
            tail = [v * u**6 for v, u in zip(r2, TAIL_HA, strict=True)]
            for target, source in ((moments, m), (chi, values), (first, r1), (second, r2), (scaled, tail)):
                component = target.imag if part else target.real
                component[:, p, q] = source

    pinned = np.asarray(data["chi0_real_per_Ha"], float) + 1j * np.asarray(data["chi0_imag_per_Ha"], float)
    np.testing.assert_allclose(chi[: -len(TAIL_HA)], pinned, atol=2e-14, rtol=0, equal_nan=False)
    return {"moments": moments, "chi0": chi, "R1": first, "R2": second, "scaled_R2": scaled}


if __name__ == "__main__":
    output = {name: {"real": a.real.tolist(), "imag": a.imag.tolist()} for name, a in exact_pin().items()}
    output["moment_orders"] = [1, 3, 5, 7]
    output["tail_Ha"] = TAIL_HA
    output["frequencies_Ha"] = json.loads(REFERENCE.read_text())["frequencies_Ha"] + list(TAIL_HA)
    print(json.dumps(output, allow_nan=False, separators=(",", ":")))
