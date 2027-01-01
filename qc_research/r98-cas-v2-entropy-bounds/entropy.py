"""CPU orbital entropies for a pure state in one fixed spin population sector."""

from collections.abc import Mapping
from itertools import combinations
from typing import NamedTuple

import numpy as np
from scipy.special import entr

_ATOL = 1e-12


class OrbitalEntropies(NamedTuple):
    """Densities and entropies in nats, with pair keys (i, j) for i < j."""

    singles: np.ndarray
    pairs: dict[tuple[int, int], np.ndarray]
    single_entropies: np.ndarray
    pair_entropies: dict[tuple[int, int], float]
    mutual_information: np.ndarray


def orbital_entropies(state: Mapping[tuple[int, ...], complex]) -> OrbitalEntropies:
    """Contract normalized site-major amplitudes in local order empty, alpha, beta, double."""
    # Check the original scalars before mixed signed and unsigned keys can promote to float.
    keys = list(state)
    if not keys or any(not isinstance(key, tuple) or not key for key in keys):
        raise ValueError("Expected nonempty tuples of integer site occupations")
    for key in keys:
        for value in key:
            if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.timedelta64)):
                raise ValueError("Expected integer site occupations")
            if not 0 <= value <= 3:
                raise ValueError("Each occupation must be in 0..3")
    sites = np.asarray(keys, dtype=np.intp).T
    amplitudes = np.asarray(list(state.values()), dtype=np.complex128)
    if amplitudes.ndim != 1 or not np.isfinite(amplitudes).all():
        raise ValueError("Expected finite scalar amplitudes")
    magnitudes = np.abs(amplitudes)
    if np.any(magnitudes > 1 + _ATOL):
        raise ValueError("Amplitude exceeds the unit norm")
    weights = magnitudes**2
    if abs(weights.sum() - 1) > _ATOL:
        raise ValueError("Squared norm must be one")

    alpha, beta = sites & 1, sites >> 1
    if np.ptp(alpha.sum(axis=0)) or np.ptp(beta.sum(axis=0)):
        raise ValueError("All determinants must have the same alpha and beta counts")
    parity = alpha ^ beta
    prefix = np.bitwise_xor.accumulate(parity) ^ parity
    # Sum contiguous selections pairwise so small weights survive a dominant determinant.
    probabilities = np.array([[weights[row == u].sum() for u in range(4)] for row in sites])
    singles = probabilities[:, :, None] * np.eye(4)
    single_entropies = entr(probabilities).sum(axis=1)

    m = len(sites)
    pairs = {}
    pair_entropies = {}
    information = np.zeros((m, m))
    for i, j in combinations(range(m), 2):
        # Moving j after i excludes i from the prefix crossed by j.
        odd = (parity[i] & prefix[i]) ^ (parity[j] & (prefix[j] ^ parity[i]))
        # Compress the occupied base-4 environment strings, omitting all-zero columns.
        environment = np.delete(sites, (i, j), axis=0).T
        columns, index = np.unique(environment, axis=0, return_inverse=True)
        c = np.zeros((16, len(columns)), dtype=np.complex128)
        c[4 * sites[i] + sites[j], index] = (1 - 2 * odd) * amplitudes
        rho = c @ c.conj().T
        pairs[i, j] = rho
        if not np.allclose(rho, rho.conj().T, atol=_ATOL, rtol=0) or abs(rho.trace() - 1) > _ATOL:
            raise ArithmeticError("Pair density must be Hermitian with trace one")
        spectrum = np.linalg.eigvalsh(rho)
        if spectrum[0] < -_ATOL or not np.isfinite(spectrum).all():
            raise ArithmeticError("Invalid pair density spectrum")
        entropy = float(entr(spectrum.clip(min=0)).sum())
        pair_entropies[i, j] = entropy
        information[i, j] = information[j, i] = single_entropies[i] + single_entropies[j] - entropy
    return OrbitalEntropies(singles, pairs, single_entropies, pair_entropies, information)
