"""Independent RCCSD pins and analytic false-convergence controls."""

import json
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from residual import CCSDResidual

LIMIT = 1e-8
PIN = json.loads(Path(__file__).with_name("pin.json").read_text())


def assert_converged(result):
    for rank, label in enumerate(("singles", "doubles")):
        np.testing.assert_array_less([result.by_denominator[rank], result.by_gap[rank]], LIMIT, err_msg=label)


class TestPair(unittest.TestCase):
    # Reference, beta single, alpha single, pair. The singles are uncoupled.
    delta = 2.0
    coupling = 0.2
    h = np.diag([0.0, delta / 2, delta / 2, delta])
    h[0, 3] = h[3, 0] = coupling
    model = CCSDResidual(h, [0.0, delta / 2], 1)

    def test_pair_polynomial_and_root(self):
        v, d = self.coupling, self.delta
        root = -2 * v / (d + np.sqrt(d**2 + 4 * v**2))
        for t in (0.31, root):
            result = self.model.evaluate([[0.0]], [[[[t]]]])
            assert_allclose(result.singles, 0.0, atol=1e-12, rtol=0, equal_nan=False)
            assert_allclose(result.doubles, v + d * t - v * t**2, atol=1e-12, rtol=0, equal_nan=False)
        assert_allclose(result.doubles, 0.0, atol=1e-12, rtol=0, equal_nan=False)
        assert_converged(result)

    def test_stalled_step_fails_on_doubles(self):
        accepted = np.array([0.0, 0.0])
        energies = self.coupling * accepted
        assert abs(energies[1] - energies[0]) < 1e-12 and abs(accepted[1] - accepted[0]) < LIMIT
        stalled = self.model.evaluate([[0.0]], [[[[accepted[1]]]]])
        assert_allclose(stalled.by_denominator, [0.0, 0.1], atol=1e-12, rtol=0, equal_nan=False)
        assert_allclose(stalled.by_gap, [0.0, 0.2], atol=1e-12, rtol=0, equal_nan=False)
        with np.testing.assert_raises_regex(AssertionError, "doubles"):
            assert_converged(stalled)

    def test_energy_shift_preserves_doubles_rejection(self):
        # All inputs and the analytic residual are exactly representable in float64.
        gap, v, t = 3 * 2.0**-22, 2.0**-20 + 2.0**-45, -0.5
        residual = v + 2 * gap * t - v * t**2
        for shift in (0.0, -1024.0):
            diagonal = [shift, shift + gap, shift + gap, shift + 2 * gap]
            h = np.diag(diagonal)
            h[0, 3] = h[3, 0] = v
            model = CCSDResidual(h, [shift / 2, shift / 2 + gap], 1)
            result = model.evaluate([[0.0]], [[[[t]]]])
            np.testing.assert_array_equal(h.diagonal(), diagonal)
            assert result.doubles.item() == residual
            np.testing.assert_array_equal(result.by_denominator, [0.0, residual / (2 * gap)])
            np.testing.assert_array_equal(result.by_gap, [0.0, residual / gap])
            with np.testing.assert_raises_regex(AssertionError, "doubles"):
                assert_converged(result)

    def test_large_denominator_masks_defect(self):
        # Three orbitals, one occupied. Couple the reference only to the
        # two singles at the higher virtual energy, with equal spin weights.
        h = np.diag(np.add.outer([0.0, 1.0, 1e4], [0.0, 1.0, 1e4]).ravel())
        h[0, [2, 6]] = h[[2, 6], 0] = 2e-6
        model = CCSDResidual(h, [0.0, 1.0, 1e4], 1)
        result = model.evaluate(np.zeros((1, 2)), np.zeros((1, 1, 2, 2)))
        assert_allclose(result.by_denominator, [2e-10, 0.0], atol=1e-15, rtol=0, equal_nan=False)
        assert_allclose(result.by_gap, [2e-6, 0.0], atol=1e-15, rtol=0, equal_nan=False)
        with np.testing.assert_raises_regex(AssertionError, "singles"):
            assert_converged(result)

    def test_nonzero_singles(self):
        # For T = s E, the reference coefficient of H exp(T)|0> is V s^2.
        s = -0.125
        result = self.model.evaluate([[s]], [[[[0.0]]]])
        assert_allclose(result.singles, self.delta * s / 2 - self.coupling * s**3, atol=1e-12, rtol=0, equal_nan=False)
        assert result.by_denominator[0] > 100 * LIMIT
        with np.testing.assert_raises_regex(AssertionError, "singles"):
            assert_converged(result)


class TestMolecular(unittest.TestCase):
    h = np.array(PIN["h"])
    eps = np.array(PIN["energies"])
    model = CCSDResidual(h, eps, PIN["nocc"])
    trial = PIN["states"]["trial"]
    solved = PIN["states"]["solved"]

    def test_signed_projections_and_norms(self):
        states = [self.trial, self.solved]
        batch = self.model.evaluate([s["t1"] for s in states], [s["t2"] for s in states])
        for k, state in enumerate(states):
            for reference in ("jacobi_projection", "dense_projection"):
                expected = (*state[reference], state["by_denominator"], state["by_gap"])
                for actual, target in zip(batch, expected, strict=True):
                    assert_allclose(actual[k], target, atol=1e-10, rtol=0, equal_nan=False, strict=True)
        assert_converged(self.model.evaluate(self.solved["t1"], self.solved["t2"]))

    def test_separate_perturbations(self):
        for rank in (0, 1):
            t1, t2 = np.array(self.solved["t1"]), np.array(self.solved["t2"])
            if rank == 0:
                t1[0, 1] += 0.001
            else:
                t2[0, 1, 1, 0] += 0.001
                t2[1, 0, 0, 1] += 0.001
            result = self.model.evaluate(t1, t2)
            assert min(result.by_denominator[rank], result.by_gap[rank]) > 100 * LIMIT

    def test_rescale_energy_unit(self):
        factor = 27.2114
        model = CCSDResidual(factor * self.h, factor * self.eps, PIN["nocc"])
        result = model.evaluate(self.trial["t1"], self.trial["t2"])
        for actual, target in zip(result[:2], self.trial["jacobi_projection"], strict=True):
            assert_allclose(actual, factor * np.array(target), atol=1e-10, rtol=0, equal_nan=False)
        assert_allclose(result.by_denominator, self.trial["by_denominator"], atol=1e-10, rtol=0, equal_nan=False)
        assert_allclose(result.by_gap, self.trial["by_gap"], atol=1e-10, rtol=0, equal_nan=False)

    def test_invalid_sector_and_gaps(self):
        for eps in ([0, 1, 1, 2], [0, 2, 1, 3], [0, 1, 2, np.inf]):
            with np.testing.assert_raises(ValueError):
                CCSDResidual(self.h, eps, 2)
        for h in (self.h[:-1], np.triu(self.h), self.h.astype(complex), np.full_like(self.h, np.nan)):
            with np.testing.assert_raises(ValueError):
                CCSDResidual(h, self.eps, 2)

    def test_invalid_amplitudes(self):
        t1, t2 = np.array(self.trial["t1"]), np.array(self.trial["t2"])
        for a, b in ((t1[1:], t2), (t1, t2[None]), (t1 * np.nan, t2), (t1, np.full_like(t2, np.inf))):
            with np.testing.assert_raises(ValueError):
                self.model.evaluate(a, b)
        t2[1, 0, 1, 0] += 0.01
        with np.testing.assert_raises_regex(ValueError, "pair symmetric"):
            self.model.evaluate(t1, t2)

    def test_overflow_cannot_report_convergence(self):
        with np.testing.assert_raises((FloatingPointError, ValueError)):
            self.model.evaluate(np.full_like(self.trial["t1"], 1e300), self.trial["t2"])
