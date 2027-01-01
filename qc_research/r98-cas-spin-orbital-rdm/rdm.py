"""Reduced densities in an ordered spin-orbital determinant basis."""

from collections.abc import Mapping
from numbers import Integral, Number

import numpy as np


def _gram(residuals, columns, values, width):
    """Group occupied removals by residual mask and contract over reached rows."""
    masks, rows = np.unique(residuals.ravel(), return_inverse=True)
    removed = np.zeros((masks.size, width), dtype=np.complex128)
    # A residual and the removed orbitals uniquely determine the original mask.
    removed[rows, columns.ravel()] = values.ravel()
    return removed.conj().T @ removed


def rdm12(modes: int, amplitudes: Mapping[int, complex]) -> tuple[np.ndarray, np.ndarray]:
    """Return <a†p a_r> and <a†p a†q a_s a_r> for a normalized fixed-N state.

    Use ascending creation order and bit zero for orbital zero. The number
    of occupied bits must be the same for every mask and at least two.
    Raise ValueError unless the squared norm is finite and within 1e-12 of one.
    """
    if not isinstance(modes, Integral) or modes < 2:
        raise ValueError("expected at least two spin orbitals")
    modes = int(modes)
    if not isinstance(amplitudes, Mapping) or not amplitudes:
        raise ValueError("expected a nonempty mask-to-amplitude mapping")
    mask_ids, values = zip(*amplitudes.items(), strict=True)
    if any(not isinstance(mask, Integral) or not 0 <= mask < 1 << modes for mask in mask_ids):
        raise ValueError("expected integer masks within the orbital space")
    particles = int(mask_ids[0]).bit_count()
    if particles < 2 or any(int(mask).bit_count() != particles for mask in mask_ids):
        raise ValueError("expected a fixed particle count of at least two")
    if not all(isinstance(c, Number) for c in values):
        raise ValueError("expected scalar amplitudes")
    try:
        coeff = np.fromiter(values, dtype=np.complex128)
    except OverflowError as exc:
        raise ValueError("amplitude exceeds the complex128 range") from exc
    norm2 = np.vdot(coeff, coeff).real
    if not np.isfinite(norm2) or abs(norm2 - 1) > 1e-12:
        raise ValueError("expected finite normalized amplitudes")

    # Preserve arbitrary-width Python masks when a machine word is too short.
    dtype = np.uint64 if modes <= 64 else object
    masks = np.fromiter(map(int, mask_ids), dtype=dtype)
    bits = np.array([1 << p for p in range(modes)], dtype=dtype)
    occupied = np.nonzero(masks[:, None] & bits)[1].reshape(-1, particles)
    singles = masks[:, None] ^ bits[occupied]
    signs = 1 - 2 * (np.arange(particles) % 2)
    one = _gram(singles, occupied, coeff[:, None] * signs, modes)

    # Removing occupied position i first shifts position j > i down by one.
    i, j = np.triu_indices(particles, 1)
    p, q = np.triu_indices(modes, 1)
    pair_index = np.empty((modes, modes), dtype=np.intp)
    pair_index[p, q] = np.arange(p.size)
    columns = pair_index[occupied[:, i], occupied[:, j]]
    doubles = singles[:, i] ^ bits[occupied[:, j]]
    pairs = _gram(doubles, columns, coeff[:, None] * (-signs[i] * signs[j]), p.size)

    two = np.zeros((modes,) * 4, dtype=np.complex128)
    two[p[:, None], q[:, None], p, q] = pairs
    two[q[:, None], p[:, None], p, q] = -pairs
    two[p[:, None], q[:, None], q, p] = -pairs
    two[q[:, None], p[:, None], q, p] = pairs
    return one, two
