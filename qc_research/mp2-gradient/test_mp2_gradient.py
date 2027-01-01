"""Check every signed displacement and both gradient steps against independent pins."""

import json
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from gradient import _pair_energy, correlation_energy, correlation_gradient
from pyscf import gto
from pyscf.lib.parameters import BOHR

G4_TOL = 3e-7
STEPS = ("h", "h/2")
SIGNS = (-1, 1)


def check_components(actual, expected, case, step, tol):
    np.testing.assert_equal(actual.shape, (3, 3))
    np.testing.assert_equal(expected.shape, actual.shape)
    residual = np.abs(actual - expected)
    atom, axis = np.unravel_index(residual.argmax(), residual.shape)
    message = f"{case} atom={atom} axis={'xyz'[axis]} step={step} max residual={residual.max():.6g}"
    np.testing.assert_equal(np.isfinite(residual).all(), True, err_msg=message)
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0, equal_nan=False, err_msg=message)


class TestDenseEnergy(unittest.TestCase):
    def test_unique_spin_pairs(self):
        # Two distinct excitations with direct 3 and exchange 1, all denominators -4.
        # Opposite spins give 2*(9+1), equal spins give 2*(3-1)^2.
        ovov = np.zeros((2, 2, 2, 2))
        ovov[0, 0, 1, 1] = ovov[1, 1, 0, 0] = 3
        ovov[0, 1, 1, 0] = ovov[1, 0, 0, 1] = 1
        np.testing.assert_equal(_pair_energy(ovov, -np.ones(2), np.ones(2)), -7.0)

    def test_invalid_spaces_or_gaps(self):
        for virtual in ([], [-1.0], [-2.0], [np.nan], [np.inf]):
            with self.subTest(virtual=virtual), np.testing.assert_raises(ValueError):
                _pair_energy(np.zeros((1, len(virtual), 1, len(virtual))), np.array([-1.0]), np.array(virtual))

    def test_nonfinite_integral(self):
        with np.testing.assert_raises(ArithmeticError):
            _pair_energy(np.full((1, 1, 1, 1), np.nan), np.array([-1.0]), np.array([1.0]))

    def test_no_virtual_orbitals(self):
        mol = gto.M(atom="He 0 0 0", basis="sto-3g", verbose=0)
        with np.testing.assert_raises(ValueError):
            correlation_energy(mol)

    def test_unconverged_reference(self):
        mol = gto.M(atom="H 0 0 0; H 0 0 1", basis="sto-3g", verbose=0)
        with patch("gradient.scf.RHF") as rhf:
            rhf.return_value.run.return_value.converged = False
            with np.testing.assert_raises(RuntimeError):
                correlation_energy(mol)


class TestCorrelationGradient(unittest.TestCase):
    def test_step_and_extrapolation(self):
        # x^3 has a central difference bias of exactly s^2, cancelled by G4.
        mol = gto.M(atom="He 1 2 3", unit="Bohr", basis="sto-3g", verbose=0)
        result = correlation_gradient(mol, h=0.5, energy=lambda m: (m.atom_coords() ** 3).sum())
        exact = np.array([[3.0, 12.0, 27.0]])
        np.testing.assert_array_equal(result.coarse, exact + 0.25)
        np.testing.assert_array_equal(result.fine, exact + 0.0625)
        np.testing.assert_array_equal(result.extrapolated, exact)

    def test_invalid_step(self):
        mol = gto.M(atom="He 0 0 0", basis="sto-3g", verbose=0)
        for h in (0, -1, np.inf, np.nan):
            with self.subTest(h=h), np.testing.assert_raises(ValueError):
                correlation_gradient(mol, h=h)

    def test_invalid_displacements_before_energy(self):
        # At 2.5 Bohr one spacing moves both signs, but half rounds back to 2.5.
        # At 1.25 spacings the full and half steps round to the same neighbor.
        spacing = np.spacing(2.5)
        for z, h in (
            (2.5, 1e-17),
            (2.5, spacing),
            (2.5, 1.25 * spacing),
            # At a power of two only the half-step away from zero rounds back.
            (1.0, np.spacing(1.0)),
            (-1.0, np.spacing(1.0)),
            (1.1e308, 8e307),
        ):
            mol = gto.M(atom=[("He", (0, 0, z))], unit="Bohr", basis="sto-3g", verbose=0)
            with self.subTest(z=z, h=h), np.testing.assert_raises_regex(ValueError, "displacements"):
                correlation_gradient(mol, h=h, energy=self.fail)

    def test_water_regression(self):
        rows = [json.loads(line) for line in Path(__file__).with_name("oracle.jsonl").read_text().splitlines()]
        np.testing.assert_equal(sorted(row["case"] for row in rows), ["distorted", "water"])
        for row in rows:
            case = row["case"]
            with self.subTest(case=case):
                np.testing.assert_equal(row["pyscf"], "2.15.1")
                np.testing.assert_equal(
                    row["settings"],
                    {
                        "basis": "sto-3g",
                        "cart": True,
                        "charge": 0,
                        "spin": 0,
                        "symmetry": False,
                        "method": "RHF/RMP2",
                        "frozen": 0,
                        "density_fitting": False,
                        "spin_scaling": False,
                        "precision": "float64",
                        "conv_tol": 1e-13,
                        "conv_tol_grad": 1e-10,
                    },
                )
                np.testing.assert_equal(row["atoms"], ["O", "H", "H"])
                np.testing.assert_equal(row["steps"], {"h": 0.002, "h/2": 0.001})
                np.testing.assert_equal(
                    row["units"], {"coords": "Bohr", "steps": "Bohr", "e_corr": "Ha", "gradient": "Ha/Bohr"}
                )
                coords = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]]) / BOHR
                if case == "distorted":
                    coords[1] += (0.10, 0.04, -0.03)
                np.testing.assert_allclose(row["coords"], coords, rtol=0, atol=1e-14, equal_nan=False)
                mol = gto.M(
                    atom=list(zip(row["atoms"], coords, strict=True)),
                    basis="sto-3g",
                    cart=True,
                    symmetry=False,
                    unit="Bohr",
                    verbose=0,
                )
                total = np.array(row["mp2_gradient"])
                rhf = np.array(row["rhf_gradient"])
                target = np.array(row["correlation_gradient"])
                np.testing.assert_equal(total.shape, (3, 3))
                np.testing.assert_equal(rhf.shape, (3, 3))
                check_components(total - rhf, target, case, "analytic", 0)

                pins = sorted((p["step"], p["sign"], p["atom"], p["axis"], p["e_corr"]) for p in row["energies"])
                np.testing.assert_equal([p[:4] for p in pins], list(product(STEPS, SIGNS, range(3), range(3))))
                expected = np.array([p[-1] for p in pins]).reshape(2, 2, 3, 3)
                result = correlation_gradient(mol)
                np.testing.assert_equal(result.energies.shape, expected.shape)
                for k, step in enumerate(STEPS):
                    for side, sign in enumerate(SIGNS):
                        check_components(result.energies[k, side], expected[k, side], case, f"{sign:+d}*{step}", 1e-10)

                check_components(result.coarse, target, case, "h", 2e-6)
                check_components(result.fine, target, case, "h/2", 6e-7)
                check_components(result.coarse, result.fine, case, "h vs h/2", 2e-6)
                check_components(result.extrapolated, target, case, "G4", G4_TOL)
                if case == "distorted":
                    np.testing.assert_array_less(G4_TOL, np.max(np.abs(result.extrapolated - total)))
                    with np.testing.assert_raises(AssertionError):
                        check_components(result.extrapolated, total, case, "G4", G4_TOL)
