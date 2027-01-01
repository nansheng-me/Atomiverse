"""Directional doublet regression against exact quadratic forms and dense Pauli spectra."""

import unittest

import numpy as np
from g_tensor import fit_g_tensor
from numpy.testing import assert_allclose, assert_raises, assert_raises_regex
from pin import DIRECTIONS, HELD_OUT, MODELS, ROTATION, dense_gaps

# Exact triaxial values from the model in pin.py, independent of the fit.
METRIC = np.array([[53, -26, 4], [-26, 44, -22], [4, -22, 29]]) / 9
Q = np.array([106, 88, 58, 45, 149, 90, 74, 29, 117]) / 18
G = np.diag([1, 2, 3]) @ ROTATION
SIX_DIRECTIONS = DIRECTIONS[[0, 1, 2, 3, 5, 7]]


class TestZeemanFit(unittest.TestCase):
    def test_triaxial_and_held_out(self):
        gaps = dense_gaps(G, DIRECTIONS)
        assert_allclose(gaps**2, Q, atol=1e-12, rtol=0)
        fit = fit_g_tensor(DIRECTIONS, gaps, 1)
        assert_allclose(fit.metric, METRIC, atol=1e-12, rtol=0)
        assert_allclose(fit.residual, np.zeros(9), atol=1e-12, rtol=0)
        assert fit.rank == 6
        assert_allclose(fit.singular_values**2, [3, 2, 2, 2, 1.5, 1.5], atol=1e-12, rtol=0)
        n = HELD_OUT / np.sqrt(14)
        q = n @ fit.metric @ n
        assert_allclose(q, 73 / 63, atol=1e-12, rtol=0)
        assert_allclose(np.sqrt(q), 1.0764432909959347, atol=1e-12, rtol=0)
        assert_allclose(dense_gaps(G, n[None, :]), np.sqrt(q), atol=1e-12, rtol=0)

    def test_principal_subspaces(self):
        groups = {
            "triaxial": (1, 1, 1),
            "axial": (2, 1),
            "nearly_axial": (2, 1),
            "isotropic": (3,),
            "singular": (1, 1, 1),
        }
        for name, sizes in groups.items():
            with self.subTest(model=name):
                principal = MODELS[name]
                g = np.diag(principal) @ ROTATION
                fit = fit_g_tensor(DIRECTIONS, dense_gaps(g, DIRECTIONS), 1)
                assert_allclose(fit.metric, g.T @ g, atol=1e-12, rtol=0)
                assert_allclose(fit.magnitudes, principal, atol=1e-12, rtol=0)
                start = 0
                for size, projector in zip(sizes, fit.projectors, strict=True):
                    rows = ROTATION[start : start + size]
                    assert_allclose(projector, rows.T @ rows, atol=1e-10, rtol=0)
                    start += size

    def test_zero_splitting_on_null_axis(self):
        g = np.diag(MODELS["singular"]) @ ROTATION
        directions = np.vstack((DIRECTIONS, ROTATION[0]))
        gaps = dense_gaps(g, directions)
        assert_allclose(gaps[-1], 0, atol=1e-12, rtol=0)
        gaps[-1] = 0
        fit = fit_g_tensor(directions, gaps, 1)
        assert fit.magnitudes[0] == 0
        assert_allclose(fit.metric @ ROTATION[0], 0, atol=1e-12, rtol=0)

    def test_isotropic_metric_is_independent_of_row_order(self):
        # The nearly repeated y sample is the only row that probes G_yz.
        directions = np.array([[0, 1, 0], [0, 1, 0.00154], [1, 0, 0], [1, 0, 1], [0, 0, 1], [1, 1, 0]])
        gaps = np.full(6, 2.0)  # For g = 2I and b = 1, every unit direction gives gap 2.
        for step in (1, -1):
            with self.subTest(step=step):
                fit = fit_g_tensor(directions[::step], gaps, 1)
                assert fit.rank == 6
                assert_allclose(fit.metric, 4 * np.eye(3), atol=1e-12, rtol=0)

    def test_null_axis_near_condition_limit_is_independent_of_row_order(self):
        directions = SIX_DIRECTIONS.astype(float)
        directions[-1, 2] = 0.00026  # Nearly repeated y sample, condition number about 4415.
        g = np.diag(MODELS["singular"]) @ ROTATION
        # Freeze the supplied float64 gaps from pin.dense_gaps (NumPy 2.6.0).
        # A last-bit change in the nearly repeated sample is amplified in G_yz.
        gaps = np.array(
            [
                2.4037008503093262,
                2.1081851067789197,
                1.6666666666666665,
                1.414213562373095,
                2.1213203435596424,
                2.1078287666831748,
            ]
        )
        assert_allclose(gaps, dense_gaps(g, directions), atol=1e-12, rtol=0)
        for order in ([0, 1, 2, 3, 4, 5], [0, 1, 5, 2, 3, 4]):
            with self.subTest(order=order):
                fit = fit_g_tensor(directions[order], gaps[order], 1)
                assert fit.magnitudes[0] == 0
                assert_allclose(fit.magnitudes, MODELS["singular"], atol=1e-12, rtol=0)
                assert_allclose(fit.metric, g.T @ g, atol=1e-12, rtol=0)
                assert_allclose(fit.projectors[0], np.outer(ROTATION[0], ROTATION[0]), atol=1e-10, rtol=0)

    def test_reflection_changes_determinant_sign_only_in_spin_frame(self):
        reflected = np.diag([-1, 1, 1]) @ G
        assert np.linalg.det(reflected) * np.linalg.det(G) < 0
        gaps = dense_gaps(reflected, DIRECTIONS)
        assert_allclose(gaps**2, Q, atol=1e-12, rtol=0)
        fit = fit_g_tensor(DIRECTIONS, gaps, 1)
        assert_allclose(fit.metric, METRIC, atol=1e-12, rtol=0)
        assert "determinant sign" in fit.sign_ambiguity

    def test_reversed_field_and_energy_scale(self):
        for sign, b in ((-1, 1), (1, 0.125), (-1, 7)):
            directions = sign * DIRECTIONS
            gaps = dense_gaps(G, directions, b)
            assert_allclose(gaps, b * np.sqrt(Q), atol=1e-12, rtol=0)
            assert_allclose(fit_g_tensor(directions, gaps, b).metric, METRIC, atol=1e-12, rtol=0)

    def test_isotropic_dense_gaps_preserve_degeneracy(self):
        identity = np.eye(3)
        for directions in (SIX_DIRECTIONS.astype(np.float32), SIX_DIRECTIONS * 1e200, SIX_DIRECTIONS * 1e-200):
            with self.subTest(dtype=directions.dtype, scale=directions[0, 0]):
                gaps = dense_gaps(identity, directions)
                assert_allclose(gaps, np.ones(6), atol=1e-12, rtol=0)
                fit = fit_g_tensor(directions, gaps, 1)
                assert_allclose(fit.magnitudes, np.ones(3), atol=1e-12, rtol=0)
                assert_allclose(fit.projectors, (identity,), atol=1e-10, rtol=0)

    def test_six_oblique_directions_independent_of_length(self):
        directions = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2], [1, -1, 2], [1, 2, -1], [-2, 1, 1]])
        gaps = dense_gaps(G, directions)
        scales = np.array([1e-280, 1e280, 3, 4, 5, 6])
        scaled = directions * scales[:, None]
        assert_allclose(dense_gaps(G, scaled), gaps, atol=1e-12, rtol=0)
        fit = fit_g_tensor(scaled, gaps, 1)
        assert_allclose(fit.metric, METRIC, atol=1e-12, rtol=0)

    def test_residual_is_in_squared_gap_ratios(self):
        # Opposite perturbations of duplicate observations leave the least squares solution unchanged.
        directions = np.vstack((DIRECTIONS, DIRECTIONS[0]))
        q = np.append(Q, Q[0])
        perturbation = np.zeros_like(q)
        perturbation[[0, -1]] = [0.25, -0.25]
        fit = fit_g_tensor(directions, 3 * np.sqrt(q + perturbation), 3)
        assert_allclose(fit.metric, METRIC, atol=1e-12, rtol=0)
        assert_allclose(fit.residual, -perturbation, atol=1e-12, rtol=0)

    def test_insufficient_coverage(self):
        directions = SIX_DIRECTIONS.astype(float)
        for epsilon in (0, 1e-14):
            directions[-1, 2] = epsilon
            with assert_raises_regex(ValueError, "rank 5"):
                fit_g_tensor(directions, np.ones(6), 1)
        with assert_raises_regex(ValueError, "rank"):
            fit_g_tensor(DIRECTIONS[:5], np.ones(5), 1)

        # Full rank, but the nearly repeated y row cannot resolve the yz coefficient.
        directions[-1, 2] = 1e-6
        for shift in range(6):
            with self.subTest(shift=shift), assert_raises_regex(ValueError, "ill-conditioned"):
                fit_g_tensor(np.roll(directions, shift, axis=0), np.ones(6), 1)

    def test_indefinite_metric_with_positive_samples(self):
        # Diagonal 1, all off-diagonals -0.9. The (1,1,1) eigenvalue is -0.8.
        q = [1, 1, 1, 0.1, 1.9, 0.1, 1.9, 0.1, 1.9]
        with assert_raises_regex(ValueError, "positive semidefinite"):
            fit_g_tensor(DIRECTIONS, np.sqrt(q), 1)

    def test_invalid_input(self):
        for directions in (
            DIRECTIONS.T,
            DIRECTIONS.ravel(),
            np.zeros((9, 3)),
            DIRECTIONS + 1j,
            DIRECTIONS + np.nan,
            np.full((9, 3), np.inf),
        ):
            with assert_raises(ValueError):
                fit_g_tensor(directions, np.ones(9), 1)
        for gaps in (Q[:-1], Q[:, None], -Q, Q + 1j, Q + np.nan, Q + np.inf):
            with assert_raises(ValueError):
                fit_g_tensor(DIRECTIONS, gaps, 1)
        for b in (0, -1, np.inf, np.nan, 1j, [1], "1"):
            with assert_raises(ValueError):
                fit_g_tensor(DIRECTIONS, np.ones(9), b)

    def test_float64_overflow(self):
        # The rank-one metric has eigenvalue 2.4e308 even though all sampled q are finite.
        q = np.array([1, 1, 1, 2, 0, 2, 0, 2, 0]) * 8e307
        for gaps in (np.sqrt(q), np.full(9, 1e200)):
            with assert_raises_regex(ValueError, "float64"):
                fit_g_tensor(DIRECTIONS, gaps, 1)

    def test_float64_underflow(self):
        for b in (1.0, 1e200):  # Loss during squaring or during division.
            gaps = np.full(9, b)
            gaps[0] = 1e-200
            with self.subTest(b=b), assert_raises_regex(ValueError, "float64"):
                fit_g_tensor(DIRECTIONS, gaps, b)

        for gap in (0, 2.0**-537):  # Zero and the square root of the least positive float64.
            fit = fit_g_tensor(DIRECTIONS, np.full(9, gap), 1)
            np.testing.assert_array_equal(fit.metric, np.eye(3) * gap**2)

    def test_unresolved_small_eigenvalues(self):
        # Eigenvalues are 1, 1 and delta along the body diagonal.
        cosine_squared = np.array([1, 1, 1, 2, 0, 2, 0, 2, 0]) / 3
        for delta in (-5e-13, 5e-13):
            gaps = np.sqrt(1 - (1 - delta) * cosine_squared)
            fit = fit_g_tensor(DIRECTIONS, gaps, 1)
            assert fit.magnitudes[0] == 0
            assert_allclose(fit.projectors[0], np.ones((3, 3)) / 3, atol=1e-10, rtol=0)

    def test_grouping_uses_minimum_not_adjacent_values(self):
        # Both adjacent differences fall within tolerance, but the full span does not.
        g = np.diag(np.sqrt([1, 1 + 8e-11, 1 + 1.6e-10]))
        fit = fit_g_tensor(DIRECTIONS, dense_gaps(g, DIRECTIONS), 1)
        assert len(fit.projectors) == 2
        assert_allclose([np.trace(p) for p in fit.projectors], [2, 1], atol=1e-10, rtol=0)

    def test_wrong_frame_fails_metric_assertion(self):
        with assert_raises(AssertionError):
            assert_allclose(G @ G.T, METRIC, atol=1e-12, rtol=0)
