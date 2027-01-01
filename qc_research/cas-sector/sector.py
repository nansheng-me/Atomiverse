"""Real two-electron Hamiltonian and action-limited single-root Davidson iteration."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.linalg import eigh, norm


class OppositeSpin:
    """One alpha and one beta electron, chemist's integrals in Ha, beta index fastest."""

    def __init__(self, h, eri):
        if np.iscomplexobj(h) or np.iscomplexobj(eri):
            raise ValueError("Expected real integrals")
        self._h = np.asarray_chkfinite(h, dtype=float, order="C")
        self._eri = np.asarray_chkfinite(eri, dtype=float, order="C")
        if self._h.ndim != 2 or not self._h.size or self._h.shape[0] != self._h.shape[1]:
            raise ValueError("Expected a nonempty square h")
        if self._eri.shape != self._h.shape * 2:
            raise ValueError("Expected matching four-index eri")

    def diagonal(self):
        """Return the determinant diagonal in Ha without spending an action."""
        d = self._h.diagonal()
        return (d[:, None] + d[None, :] + np.einsum("iijj->ij", self._eri)).ravel()

    def apply(self, vector):
        """Apply H to a flat CI vector once, returning its full image in Ha."""
        c = vector.reshape(self._h.shape)
        return (self._h @ c + c @ self._h.T + np.einsum("ikjl,kl->ij", self._eri, c)).ravel()


@dataclass(frozen=True)
class RitzPair:
    """Lowest pair in the sampled subspace, with full residual norm in Ha."""

    energy: float
    vector: np.ndarray
    residual: float
    actions: int
    reseeded: bool
    stop: str


def solve(action, diagonal, allowed, seed, budget):
    """Use at most budget applications of a real symmetric operator in Ha.

    The action may overwrite its input and return it as the full image.
    The boolean mask defines the trial space. A residual stop certifies an
    eigenpair only. Check sector and target rank separately against a reference.
    """
    if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 1:
        raise ValueError("Expected a positive integer action budget")
    if np.iscomplexobj(diagonal) or np.iscomplexobj(seed):
        raise ValueError("Expected real diagonal and seed")
    d = np.asarray_chkfinite(diagonal, dtype=float)
    mask = np.asarray(allowed)
    trial = np.asarray_chkfinite(seed, dtype=float)
    if d.ndim != 1 or mask.dtype != bool or mask.shape != d.shape or not mask.any():
        raise ValueError("Expected a nonempty boolean sector matching the diagonal")
    if trial.shape != d.shape or not trial.any():
        raise ValueError("Expected a nonzero seed matching the diagonal")

    trial = np.where(mask, trial, 0.0)
    reseeded = not trial.any()
    if reseeded:
        trial[np.argmin(np.where(mask, d, np.inf))] = 1
    trial /= np.max(np.abs(trial))
    trial /= norm(trial)

    capacity = min(budget, np.count_nonzero(mask))
    basis = np.empty((d.size, capacity), order="F")
    images = np.empty_like(basis)
    reduced = np.empty((capacity, capacity), order="F")
    for j in range(capacity):
        basis[:, j] = trial
        image = action(trial)
        if np.iscomplexobj(image) or np.shape(image) != d.shape:
            raise ValueError("Expected a real full-space action vector")
        images[:, j] = np.asarray_chkfinite(image)
        count = j + 1
        v, w = basis[:, :count], images[:, :count]
        reduced[:count, j] = reduced[j, :count] = v.T @ images[:, j]
        values, coeff = eigh(reduced[:count, :count], subset_by_index=[0, 0])
        theta, y = values[0], coeff[:, 0]
        x = v @ y
        residual = w @ y - theta * x
        error = norm(residual)
        if error <= 1e-12:
            return RitzPair(theta, x, error, count, reseeded, "residual")
        if count == budget:
            return RitzPair(theta, x, error, count, reseeded, "budget")
        if count == capacity:
            break

        delta = theta - d
        denom = np.copysign(np.maximum(np.abs(delta), 1e-8), delta)
        trial = np.where(mask, residual / denom, 0.0)
        size = norm(trial)
        for _ in range(2):
            trial -= v @ (v.T @ trial)
        remaining = norm(trial)
        if remaining <= np.finfo(float).eps * d.size * size:
            break
        trial /= remaining

    return RitzPair(theta, x, error, count, reseeded, "dependent")
