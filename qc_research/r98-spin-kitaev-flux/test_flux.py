"""Six-site flux regression against literal tensors and Pauli identities."""

import unittest
from functools import partial

import kitaev
import numpy as np
import pin

ATOL = 1e-12
BASIS = np.eye(64, dtype=complex)


class TestFlux(unittest.TestCase):
    def assert_close(self, actual, expected):
        actual = np.asarray_chkfinite(actual)
        expected = np.asarray_chkfinite(expected)
        np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0, equal_nan=False, strict=True)

    def assert_zero(self, residual):
        norm = np.linalg.norm(residual, ord="fro")
        self.assert_close(norm, 0.0)

    def assert_conserved(self, operator, reference):
        self.assert_close(operator(BASIS), reference)
        self.assert_zero(kitaev.commutator(operator, BASIS))
        self.assert_close(pin.commutator_norm(reference), 0.0)

    def test_bonds(self):
        for i, (bond, reference) in enumerate(zip(kitaev.BONDS, pin.BONDS, strict=True)):
            with self.subTest(bond=i):
                self.assert_conserved(bond, reference)

    def test_flux_and_ordered_product(self):
        flux = kitaev.flux(BASIS)
        self.assert_close(flux, pin.W)
        product = BASIS
        for bond in reversed(kitaev.BONDS):
            product = bond(product)
        self.assert_zero(product - flux)

    def test_flux_sectors(self):
        flux = kitaev.flux(BASIS)
        self.assert_zero(flux - flux.conj().T)
        self.assert_zero(kitaev.flux(flux) - BASIS)
        self.assert_close(flux.trace(), 0j)
        self.assert_close(np.linalg.eigvalsh(flux), np.repeat([-1.0, 1.0], 32))

    def test_hamiltonian_conserves_flux(self):
        self.assert_conserved(kitaev.hamiltonian, pin.H)

    def test_y_field_preserves_flux(self):
        self.assert_conserved(partial(kitaev.hamiltonian, field="Y"), pin.H_Y)

    def test_x_field_breaks_flux(self):
        action = partial(kitaev.hamiltonian, field="X")
        self.assert_close(action(BASIS), pin.H_X)
        residual = kitaev.commutator(action, BASIS)
        self.assert_close(residual, pin.H_X @ pin.W - pin.W @ pin.H_X)
        # X₀ anticommutes with W, so the norm is 2 * (1/8) * sqrt(64).
        self.assert_close(np.linalg.norm(residual, ord="fro"), 2.0)
        self.assert_close(pin.commutator_norm(pin.H_X), 2.0)
        with np.testing.assert_raises(AssertionError):
            self.assert_zero(residual)

    def test_complex_vector(self):
        state = np.arange(64) + 1j * np.arange(64)[::-1]
        self.assert_close(kitaev.flux(state), pin.W @ state)
        self.assert_close(kitaev.hamiltonian(state, field="Y"), pin.H_Y @ state)

    def test_invalid_state_shape(self):
        for shape in ((), (63,), (1, 64), (64, 1, 1)):
            with self.subTest(shape=shape), np.testing.assert_raises(ValueError):
                kitaev.flux(np.zeros(shape))
