#!/usr/bin/env python3
"""Independent dense projectors for small, normalized site-ordered states."""

import json
from itertools import combinations, product

import numpy as np

ATOL = 1e-12
# Only two singly occupied sites have an odd number of crossings.
_SWAP = np.array([[1, 1, 1, 1], [1, -1, -1, 1], [1, -1, -1, 1], [1, 1, 1, 1]])


def cases():
    """Return deterministic amplitudes, including all 36 determinants of the (2, 2) sector."""
    sector = [s for s in product(range(4), repeat=4) if sum(u in (1, 3) for u in s) == sum(u in (2, 3) for u in s) == 2]
    rng = np.random.default_rng(98)
    c = rng.standard_normal(len(sector)) + 1j * rng.standard_normal(len(sector))
    return {
        "product": {(3, 1, 0, 2): 1.0},
        "crossing": {(1, 2, 0, 0): 0.5, (1, 0, 0, 2): 0.5, (0, 2, 1, 0): 0.5, (0, 0, 1, 2): 0.5},
        "complex": dict(zip(sector, c / np.linalg.norm(c), strict=True)),
        "maximal": {(0, 3): 0.5, (1, 2): 0.5, (2, 1): 0.5, (3, 0): 0.5},
    }


def dense_trace(state):
    """Trace every single and pair from the full projector of a small reference input."""
    m = len(next(iter(state)))
    if not 1 <= m <= 5:
        raise ValueError("The full projector is restricted to one through five sites")
    psi = np.zeros((4,) * m, dtype=np.complex128)
    for occupation, amplitude in state.items():
        psi[occupation] = amplitude

    reduced = {}
    for size in (1, 2):
        for sites in combinations(range(m), size):
            wave = psi
            # Earlier retained sites start to the left, so each next source axis is unchanged.
            for target, source in enumerate(sites):
                for k in range(source, target, -1):
                    phase = _SWAP.reshape((1,) * (k - 1) + (4, 4) + (1,) * (m - k - 1))
                    wave = (wave * phase).swapaxes(k - 1, k)
            d, env = 4**size, 4 ** (m - size)
            projector = np.outer(wave, wave.conj()).reshape(d, env, d, env)
            rho = np.trace(projector, axis1=1, axis2=3)
            np.testing.assert_allclose(rho, rho.conj().T, atol=ATOL, rtol=0, equal_nan=False)
            np.testing.assert_allclose(rho.trace(), 1, atol=ATOL, rtol=0, equal_nan=False)
            spectrum = np.linalg.eigvalsh(rho)
            if not np.isfinite(spectrum).all() or spectrum.min() < -ATOL:
                raise ValueError("Invalid density spectrum")
            entropy = -sum(float(p) * np.log(p) for p in spectrum if p > 0)
            reduced[sites] = (rho, spectrum, entropy)
    return reduced


def record(state):
    """Serialize amplitudes as real and imaginary parts and reduced spectra in ascending order."""
    reduced = dense_trace(state)
    singles = [reduced[i,][2] for i in range(len(next(iter(state))))]
    information = np.zeros((len(singles), len(singles)))
    for i, j in combinations(range(len(singles)), 2):
        information[i, j] = information[j, i] = singles[i] + singles[j] - reduced[i, j][2]
    return {
        "coefficients": [[s, c.real, c.imag] for s, c in state.items()],
        "reductions": [
            {"sites": sites, "spectrum": spectrum.tolist(), "entropy": entropy}
            for sites, (_, spectrum, entropy) in reduced.items()
        ],
        "single_entropies": singles,
        "mutual_information": information.tolist(),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "basis": ["empty", "alpha", "beta", "alpha beta"],
                "units": "nats",
                "cases": {key: record(state) for key, state in cases().items()},
            },
            allow_nan=False,
        )
    )
