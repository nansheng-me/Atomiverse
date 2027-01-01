"""Complex action, independent scalar reference and phase regression."""

import tracemalloc
import unittest

import numpy as np
from bse_dense_pin import PAIR, complex_case, dense_h
from tda_action import tda_action

TOL = {"atol": 1e-12, "rtol": 0, "equal_nan": False}
SPINS = ("singlet", "triplet")


class TestTdaAction(unittest.TestCase):
    def test_columns_and_blocks(self):
        *model, x = complex_case()
        sites = len(model[0])
        for spin in SPINS:
            h = dense_h(*model, spin)
            expected = h @ x
            for block in (1, 3, sites, sites + 1):
                with self.subTest(spin=spin, block=block):
                    y = tda_action(*model, x, spin=spin, block=block)
                    assert y.shape == x.shape
                    assert y.dtype == np.complex128
                    np.testing.assert_allclose(y, expected, **TOL)
                    for probe, target in zip(x.T, expected.T, strict=True):
                        column = tda_action(*model, probe, spin=spin, block=block)
                        assert column.shape == probe.shape
                        np.testing.assert_allclose(column, target, **TOL)
                    columns = np.column_stack(
                        [tda_action(*model, unit, spin=spin, block=block) for unit in np.eye(len(x))]
                    )
                    np.testing.assert_allclose(columns, h, **TOL)
                    np.testing.assert_allclose(columns, columns.conj().T, **TOL)

    def test_strided_singlet_workspace(self):
        # Symmetric and antisymmetric states on two sites give direct and
        # exchange integrals of 1/2 Ha each for identity interactions.
        occupied, empty = np.zeros((2, 512, 1))
        occupied[:2, 0] = np.array([1, 1]) / np.sqrt(2)
        empty[:2, 0] = np.array([1, -1]) / np.sqrt(2)
        w = np.eye(len(occupied))
        x = np.array([[1, 2j]])
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self.addCleanup(tracemalloc.stop)
        tracemalloc.reset_peak()
        baseline = tracemalloc.get_traced_memory()[0]
        y = tda_action(occupied, empty, [[1.0]], w[::-1, ::-1], w, x, spin="singlet", block=4)
        peak = tracemalloc.get_traced_memory()[1] - baseline
        np.testing.assert_allclose(y, 1.5 * x, **TOL)
        assert peak < w.nbytes, f"peak {peak} bytes reached a full interaction ({w.nbytes} bytes)"

    def test_two_levels(self):
        # TestBSE.test_scalar in fixtures/bse/test_bse.py, in the site eigenbasis of PAIR.
        d, u = np.linalg.eigh(PAIR)
        bare = np.outer(d, d)
        for spin, energy in (("singlet", 0.5 - 0.06 / 1.08 + 0.02), ("triplet", 0.5 - 0.06 / 1.08)):
            y = tda_action(u.T[:, :1], u.T[:, 1:], [[0.5]], bare, bare / 1.08, [1], spin=spin)
            np.testing.assert_allclose(y, [energy], atol=1e-13, rtol=0, equal_nan=False)

    def test_gaps_only(self):
        occupied, empty, gaps, bare, _, x = complex_case()
        zero = np.zeros_like(bare)
        for spin in SPINS:
            y = tda_action(occupied, empty, gaps, zero, zero, x[:, :1], spin=spin)
            np.testing.assert_allclose(y, gaps.reshape(-1, 1) * x[:, :1], **TOL)

    def test_orbital_rephasing(self):
        occupied, empty, gaps, bare, screened, x = complex_case()
        occ_phase = np.exp(1j * np.array([0.4, -1.1]))
        vir_phase = np.exp(1j * np.array([1.2, -0.6, 0.1]))
        adjoint = np.outer(occ_phase, vir_phase.conj()).reshape(-1, 1)
        for spin in SPINS:
            y = tda_action(occupied, empty, gaps, bare, screened, x, spin=spin)
            phased = tda_action(
                occupied * occ_phase, empty * vir_phase, gaps, bare, screened, adjoint * x, spin=spin, block=3
            )
            np.testing.assert_allclose(phased, adjoint * y, **TOL)

    def test_conjugated_orbitals_fail(self):
        occupied, empty, gaps, bare, screened, x = complex_case()
        for spin in SPINS:
            target = dense_h(occupied, empty, gaps, bare, screened, spin) @ x
            wrong = tda_action(occupied.conj(), empty.conj(), gaps, bare, screened, x, spin=spin, block=3)
            error = abs(wrong - target).max()
            assert np.isfinite(error) and error > 1e-6
            with np.testing.assert_raises(AssertionError):
                np.testing.assert_allclose(wrong, target, **TOL)

    def test_invalid_inputs(self):
        occupied, empty, gaps, bare, screened, x = complex_case()
        args = [occupied, empty, gaps, bare, screened, x]
        bad = bare.copy()
        bad[0, 1] += 0.01
        for index, values in enumerate(
            (
                (occupied[:, 0], occupied[:, :0], occupied * np.nan),
                (empty[:-1], empty[:, :0], empty * np.nan),
                (gaps.T, 0 * gaps, -gaps, gaps * np.inf, gaps + 1j),
                (bare[:-1], bad, bare + 1j, bare * np.nan),
                (screened[:, :-1], bad, screened + 1j, screened * np.nan),
                (x.T, x[:, :0], x[:, :, None], x * np.nan),
            )
        ):
            for value in values:
                invalid = args.copy()
                invalid[index] = value
                with self.subTest(index=index, shape=value.shape), np.testing.assert_raises(ValueError):
                    tda_action(*invalid, spin="singlet")
        for block in (0, -1, 1.5, True, np.bool_(True)):
            with self.subTest(block=block), np.testing.assert_raises(ValueError):
                tda_action(*args, spin="triplet", block=block)
        with np.testing.assert_raises(ValueError):
            tda_action(*args, spin="doublet")
