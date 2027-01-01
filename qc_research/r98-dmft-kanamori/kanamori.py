"""Two degenerate orbitals in the atomic limit, in eV and ascending mask order."""

import numpy as np

_MASKS = range(16)
_PARTICLES = np.array([mask.bit_count() for mask in _MASKS])
_SECTORS = tuple(np.ix_(n == _PARTICLES, n == _PARTICLES) for n in range(5))


def _interaction_terms():
    """Tabulate the coefficients of U and J once, including fermionic phases."""
    annihilation = np.zeros((4, 16, 16))
    for mode, operator in enumerate(annihilation):
        bit = 1 << mode
        for mask in _MASKS:
            if mask & bit:
                parity = (mask & (bit - 1)).bit_count()
                operator[mask ^ bit, mask] = (-1) ** parity

    a_up, a_down, b_up, b_down = annihilation
    # Apply S_a^+ S_b^- and P_a^dagger P_b from right to left.
    flip = a_up.T @ a_down @ b_down.T @ b_up
    transfer = a_up.T @ a_down.T @ b_down @ b_up
    off_diagonal = transfer - flip

    # Every pair contributes U. Only interorbital pairs have a J correction.
    pairs = _PARTICLES * (_PARTICLES - 1) / 2
    au, ad, bu, bd = (op.T @ op for op in annihilation)
    opposite = au @ bd + ad @ bu
    parallel = au @ bu + ad @ bd
    exchange = -2 * opposite - 3 * parallel + off_diagonal + off_diagonal.T
    return np.diag(pairs), exchange


_COULOMB, _EXCHANGE = _interaction_terms()


def hamiltonian(u: float, j: float) -> np.ndarray:
    """Return the 16×16 interaction for U and J in eV, low bit first (a↑, a↓, b↑, b↓)."""
    return u * _COULOMB + j * _EXCHANGE


def sector_energies(h: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return sorted energies for N=0 through 4 from a number-conserving Hamiltonian."""
    return tuple(np.linalg.eigvalsh(h[indices]) for indices in _SECTORS)
