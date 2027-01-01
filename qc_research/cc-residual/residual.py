"""Small-space closed-shell CCSD projections in a fixed (nocc, nocc) sector."""

from itertools import combinations, product
from math import comb, isqrt
from operator import index
from typing import NamedTuple

import numpy as np
from scipy.linalg import issymmetric
from scipy.sparse import csr_matrix


class Residual(NamedTuple):
    """Signed energy tensors and two dimensionless maxima per scale, singles first."""

    singles: np.ndarray
    doubles: np.ndarray
    by_denominator: np.ndarray
    by_gap: np.ndarray


def _real(values):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError("expected real numeric data")
    return np.asarray_chkfinite(array, dtype=np.float64)


def _spin_moves(o, v):
    """List (ia, destination, phase) for each one-spin string in integer order."""
    strings = sorted(sum(1 << p for p in occ) for occ in combinations(range(o + v), o))
    address = {bits: k for k, bits in enumerate(strings)}
    moves = [[] for _ in strings]
    for src, bits in enumerate(strings):
        for i, a in product(range(o), range(v)):
            hole, particle = 1 << i, 1 << (o + a)
            if bits & hole and not bits & particle:
                between = particle - 2 * hole
                phase = (-1) ** (bits & between).bit_count()
                moves[src].append((i * v + a, address[bits ^ hole ^ particle], phase))
    return moves


class CCSDResidual:
    """Cache a real Hamiltonian, energy denominators and signed excitation structure on CPU."""

    def __init__(self, h, energies, nocc):
        """Use occupied-first energies and a symmetric H in the same energy unit and orbital gauge.

        The private copy of H uses the reference determinant as the energy zero.
        """
        eps = _real(energies)
        o = index(nocc)
        if eps.ndim != 1 or not 0 < o < eps.size:
            raise ValueError("need occupied and virtual orbital energies")
        v = eps.size - o
        n = comb(o + v, o)
        matrix = _real(h)
        if matrix.shape != (n * n, n * n) or not issymmetric(matrix):
            raise ValueError("expected symmetric H of the full determinant sector")
        self._h = matrix.copy()
        with np.errstate(over="raise"):
            # A scalar shift survives only in the reference projection.
            np.fill_diagonal(self._h, matrix.diagonal() - matrix[0, 0])
            self._d1 = eps[:o, None] - eps[o:]
            self._d2 = self._d1[:, None, :, None] + self._d1[None, :, None, :]
        self._gap = -self._d1.max()
        if self._gap <= 0:
            raise ValueError("all virtual-occupied gaps must be positive")

        moves = _spin_moves(o, v)
        self._bra = np.array([dst for _, dst, _ in moves[0]]).reshape(o, v)
        self._phase = np.array([sign for _, _, sign in moves[0]]).reshape(o, v)

        # Map [t1(ia), t2(ia,jb)] to the distinct CSR entries of T. Different
        # same-spin routes into one entry add with their fermionic signs.
        nov = o * v
        entries = []
        for alpha, beta in product(range(n), repeat=2):
            src = alpha * n + beta
            for spin, stride in ((alpha, n), (beta, 1)):
                for p, mid, sign in moves[spin]:
                    entries.append((src + (mid - spin) * stride, src, p, sign))
                    for q, dst, other in moves[mid]:
                        if p < q:  # commuting excitations, count each unordered pair once
                            entries.append((src + (dst - spin) * stride, src, nov + p * nov + q, sign * other))
            for (p, a, sa), (q, b, sb) in product(moves[alpha], moves[beta]):
                entries.append((a * n + b, src, nov + p * nov + q, sa * sb))
        rows, cols, amplitudes, signs = np.asarray(entries).T
        size = len(matrix)
        keys, positions = np.unique(rows * size + cols, return_inverse=True)
        self._indices = (keys % size).astype(np.int32)
        self._indptr = np.searchsorted(keys, np.arange(size + 1) * size).astype(np.int32)
        self._weights = csr_matrix((signs, (positions, amplitudes)), shape=(len(keys), nov + nov**2), dtype=float)

    @np.errstate(over="raise", invalid="raise", divide="raise")
    def evaluate(self, t1, t2):
        """Project t1[o,v], t2[o,o,v,v], optionally with one common leading batch axis."""
        t1, t2 = _real(t1), _real(t2)
        batch = t1.shape[:-2]
        if len(batch) > 1 or not t1.size or t1.shape != batch + self._d1.shape or t2.shape != batch + self._d2.shape:
            raise ValueError("incompatible singles or doubles shape")
        paired = t2.swapaxes(-3, -2).reshape(-1, self._d1.size, self._d1.size)
        if not np.array_equal(paired, paired.swapaxes(1, 2)):
            raise ValueError("doubles must be pair symmetric")
        count = len(paired)
        coefficients = np.concatenate((t1.reshape(count, -1), paired.reshape(count, -1)), axis=1)
        data = self._weights @ coefficients.T
        clusters = [csr_matrix((values, self._indices, self._indptr), shape=self._h.shape) for values in data.T]

        # Each T increases excitation rank. Only the reference column is needed.
        states = np.zeros((count, len(self._h)))
        states[:, 0] = 1
        for cluster, state in zip(clusters, states, strict=True):
            term = state.copy()
            for k in range(1, 2 * min(self._d1.shape) + 1):
                term = (cluster @ term) / k
                state[:] += term
        columns = (self._h @ states.T).T
        for cluster, y in zip(clusters, columns, strict=True):
            first = cluster @ y
            y[:] += 0.5 * (cluster @ first) - first
        np.asarray_chkfinite(columns)

        n = isqrt(len(self._h))
        projected = columns.reshape(*batch, n, n)
        r1 = projected[..., self._bra, 0] * self._phase
        alpha, beta = self._bra[:, None, :, None], self._bra[None, :, None, :]
        r2 = projected[..., alpha, beta] * self._phase[:, None, :, None] * self._phase[None, :, None, :]
        scaled = []
        raw = []
        for r, d in ((r1, self._d1), (r2, self._d2)):
            axes = tuple(range(-d.ndim, 0))
            scaled.append(np.max(abs(r / d), axis=axes))
            raw.append(np.max(abs(r), axis=axes))
        return Residual(r1, r2, np.stack(scaled, axis=-1), np.stack(raw, axis=-1) / self._gap)
