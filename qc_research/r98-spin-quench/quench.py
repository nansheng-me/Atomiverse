"""Many-body Lanczos propagation of a Néel state in the open XX chain."""

from itertools import combinations

import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_array
from scipy.sparse.linalg import funm_multiply_krylov


class XXChain:
    """Open spin-1/2 chain at half filling, with J = 1 and bit i up at site i."""

    def __init__(self, length=12):
        if length < 2 or length % 2:
            raise ValueError("Half filling needs a positive even length")
        sites = np.arange(length)
        masks = np.fromiter(
            (sum(1 << i for i in up) for up in combinations(range(length), length // 2)), dtype=np.int64
        )
        masks.sort()
        bits = (masks[:, None] >> sites) & 1
        self._occupation = bits.astype(float)
        self._sign = (-1.0) ** sites
        self._initial = np.zeros(masks.size)
        self._initial[masks.searchsorted(sum(1 << i for i in range(0, length, 2)))] = 1

        # Each bond has the same number of spectator configurations at fixed filling.
        bonds, left = np.nonzero((bits[:, :-1] > bits[:, 1:]).T)
        right = masks.searchsorted(masks[left] ^ (3 << bonds))
        self._left = left.reshape(length - 1, -1)
        self._right = right.reshape(length - 1, -1)
        hop = csr_array((np.full(left.size, 0.5), (left, right)), shape=(masks.size, masks.size))
        self._h = hop + hop.T

    def trajectory(self, times, m=32):
        """Return time-major observables and raw conservation diagnostics at float64 times."""
        times = np.fromiter(times, dtype=np.float64)
        # A full-space projection needs no Lanczos basis. This also avoids
        # losing the final vector at exact breakdown in SciPy 1.18.1.
        if m >= self._initial.size:
            h = self._h.toarray()
            states = np.stack([expm(-1j * t * h) @ self._initial for t in times])
        else:
            states = np.stack(
                [
                    funm_multiply_krylov(
                        lambda x: expm(-1j * x),
                        self._h,
                        self._initial,
                        assume_a="hermitian",
                        t=t,
                        restart_every_m=m,
                        max_restarts=1,
                    )
                    for t in times
                ]
            )
        probability = np.abs(states) ** 2
        n = probability @ self._occupation
        h_states = (self._h @ states.T).T
        return {
            "occupation": n,
            "imbalance": (2 * n - 1) @ self._sign / self._sign.size,
            "current": np.array([np.sum(psi[self._left] * psi[self._right].conj(), axis=1).imag for psi in states]),
            "norm_squared": probability.sum(axis=1),
            "energy": np.sum(states.conj() * h_states, axis=1),
            "energy_squared": np.sum(np.abs(h_states) ** 2, axis=1),
        }
