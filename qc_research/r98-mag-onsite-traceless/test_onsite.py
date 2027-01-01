"""Fixed-axis single-ion anisotropy in descending magnetic quantum number."""

import unittest
from functools import partial

import numpy as np


def hamiltonians(spin, tensors):
    """Return raw complex Hamiltonians for a batch of symmetric xyz tensors."""
    m = np.arange(spin, -spin - 1, -1)
    raising = np.diag(np.sqrt(spin * (spin + 1) - m[1:] * (m[1:] + 1)), 1)
    lowering = raising.T
    operators = np.stack(((raising + lowering) / 2, (raising - lowering) / (2j), np.diag(m)))
    products = operators[:, None] @ operators[None, :]
    symmetric = (products + products.swapaxes(0, 1)) / 2
    return np.einsum("nij,ijab->nab", tensors, symmetric)


def center(raw):
    """Remove the arbitrary energy zero of each operator separately."""
    d = raw.shape[-1]
    means = raw.trace(axis1=-2, axis2=-1) / d
    return raw - means[:, None, None] * np.eye(d)


def columns(operators):
    """Pack each complex operator into one real Frobenius vector."""
    flat = operators.reshape(len(operators), -1)
    return np.ascontiguousarray(np.concatenate((flat.real.T, flat.imag.T)))


TOL = 1e-12
check_close = partial(np.testing.assert_allclose, atol=TOL, rtol=0, equal_nan=False)
PROBES = (
    np.array(
        [
            [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
            [[1, 0, 0], [0, 1, 0], [0, 0, -2]],
            [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
            [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
            [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
        ]
    )
    / np.sqrt([2, 6, 2, 2, 2])[:, None, None]
)
MIXED = np.array([[2, 1, -2], [1, -3, 3], [-2, 3, 1]])
TENSORS = np.stack([*PROBES, MIXED, MIXED + np.eye(3)])

# pin.py with PySCF 2.15.1 and NumPy 2.6.0, one.probes and one.mixed.
# Combine the real and imaginary arrays and round to the indicated radicals.
PIN_PROBES = np.array(
    [
        np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]]) / np.sqrt(2),
        np.diag([-1, 2, -1]) / np.sqrt(6),
        np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]]) / np.sqrt(2),
        np.array([[0, 1, 0], [1, 0, -1], [0, -1, 0]]) / 2,
        np.array([[0, -1j, 0], [1j, 0, 1j], [0, -1j, 0]]) / 2,
    ]
)
Z = (-2 - 3j) / np.sqrt(2)
PIN_MIXED = np.array([[0.5, Z, 2.5 - 1j], [Z.conjugate(), -1, -Z], [2.5 + 1j, -Z.conjugate(), 0.5]])


class OnsiteTests(unittest.TestCase):
    def test_centered_operators(self):
        response = center(hamiltonians(1, TENSORS))
        check_close(response[:5], PIN_PROBES)
        check_close(response[5], PIN_MIXED)
        check_close(center(hamiltonians(0.5, TENSORS)), 0)

    def test_design_spectrum(self):
        for spin, scale, rank in ((1, 1, 5), (0.5, 0, 0)):
            with self.subTest(spin=spin):
                design = columns(center(hamiltonians(spin, PROBES)))
                check_close(design.T @ design, scale**2 * np.eye(5))
                singular = np.linalg.svd(design, compute_uv=False)
                check_close(singular, np.full(5, scale))
                np.testing.assert_equal(np.count_nonzero(singular > TOL), rank)

    def test_recover_mixed_tensor_from_pinned_operator(self):
        design = columns(center(hamiltonians(1, PROBES)))
        target = np.r_[PIN_MIXED.real.ravel(), PIN_MIXED.imag.ravel()]
        fit, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        np.testing.assert_equal(rank, 5)
        check_close(design @ fit, target)
        check_close(design.T @ target, fit)
        check_close(np.einsum("k,kij->ij", fit, PROBES), MIXED)

    def test_hermiticity_and_isotropic_shift(self):
        for spin, shift in ((1, 2), (0.5, 0.75)):
            with self.subTest(spin=spin):
                raw = hamiltonians(spin, TENSORS)
                check_close(raw, raw.conj().swapaxes(-1, -2))
                check_close(raw[-1] - raw[-2], shift * np.eye(raw.shape[-1]))
                response = center(raw)
                check_close(raw[:-1], response[:-1])
                check_close(response.trace(axis1=1, axis2=2), 0)
                check_close(response[-1], response[-2])
