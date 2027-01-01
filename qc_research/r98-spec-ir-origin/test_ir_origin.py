"""Signed dipole gradients with fixed and moving origins, in elementary charges."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf

STEP = 0.001  # bohr
SHIFT = np.array([1.0, -2.0, 0.5])  # bohr
GRAD_ATOL = 1e-10  # e


def stretch_gradients(charge):
    """Differentiate raw dipoles at each origin for a fixed-center-of-mass stretch."""
    axis = np.array([2.0, -1.0, 2.0]) / 3
    density = np.diag([2.0 - charge, 0.0])
    origins = {"zero": np.zeros(3), "constant": SHIFT, "frozen": -axis / 3}
    dipoles = {}
    for s in (-STEP, STEP):
        bond = (2 + s) * axis
        mol = gto.M(
            atom=[("H", -2 * bond / 3), ("H", bond / 3)],
            basis={"H": [[0, [1.0, 1.0]]]},
            unit="Bohr",
            charge=charge,
            spin=charge,
            verbose=0,
        )
        overlap = mol.intor_symmetric("int1e_ovlp")
        assert_allclose(np.trace(density @ overlap), mol.nelectron, rtol=0, atol=1e-12)
        origins["midpoint"] = mol.atom_coords().mean(axis=0)
        dipoles[s] = {
            name: scf.hf.dip_moment(mol, density, unit="AU", origin=origin, verbose=0)
            for name, origin in origins.items()
        }
        assert_allclose(
            dipoles[s]["constant"] - dipoles[s]["zero"],
            -charge * SHIFT,
            rtol=0,
            atol=1e-12,
            err_msg=f"constant shift at s={s} bohr",
        )

    return {name: (dipoles[STEP][name] - dipoles[-STEP][name]) / (2 * STEP) for name in origins}


class TestIrOrigin(unittest.TestCase):
    # Signed Cartesian components from pin.py, by_charge_e.
    def test_neutral(self):
        gradients = stretch_gradients(0)
        for origin in ("zero", "constant", "midpoint", "frozen"):
            with self.subTest(origin=origin):
                assert_allclose(gradients[origin], [2 / 3, -1 / 3, 2 / 3], rtol=0, atol=GRAD_ATOL)

        assert_allclose(gradients["midpoint"], gradients["zero"], rtol=0, atol=GRAD_ATOL)

    def test_ion(self):
        gradients = stretch_gradients(1)
        for origin in ("zero", "constant", "frozen"):
            with self.subTest(origin=origin):
                assert_allclose(gradients[origin], [2 / 9, -1 / 9, 2 / 9], rtol=0, atol=GRAD_ATOL)
        assert_allclose(gradients["constant"], gradients["zero"], rtol=0, atol=GRAD_ATOL)
        moving_pin = np.array([1 / 3, -1 / 6, 1 / 3])
        assert_allclose(gradients["midpoint"], moving_pin, rtol=0, atol=GRAD_ATOL)
        change = gradients["midpoint"] - gradients["zero"]
        assert_allclose(change, [1 / 9, -1 / 18, 1 / 9], rtol=0, atol=GRAD_ATOL)
        np.testing.assert_array_less(0.1, np.linalg.norm(change))
        np.testing.assert_array_less(0.1, np.linalg.norm(gradients["frozen"] - moving_pin))
