"""Full real BSE modes in an orthonormal transition basis."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_equal, assert_raises_regex
from scipy.linalg import solve_triangular

METRIC = np.diag([1, 1, -1, -1])
ATOL = 1e-12
RESOLUTION = 64 * np.finfo(float).eps


def solve(a, b):
    """Return signed energies (Ha) and mode columns for stable real symmetric blocks."""
    m, n = a - b, a + b
    # Roundoff in the factorization or congruence can hide a zero eigenvalue.
    for name, block in (("A - B", m), ("A + B", n)):
        if np.linalg.eigvalsh(block)[0] <= RESOLUTION * np.linalg.norm(block, ord=np.inf):
            raise ValueError(f"unstable or marginal BSE: nonpositive or unresolved {name} eigenvalue")
    try:
        lower = np.linalg.cholesky(m)
    except np.linalg.LinAlgError as exc:
        raise ValueError("unstable or marginal BSE: A - B must be positive definite") from exc

    squared = lower.T @ n @ lower
    values, vectors = np.linalg.eigh(squared)
    if values[0] <= RESOLUTION * np.linalg.norm(squared, ord=np.inf):
        raise ValueError("unstable or marginal BSE: nonpositive or unresolved squared frequency")

    omega = np.sqrt(values)
    root = np.sqrt(omega)
    p = (lower @ vectors) / root
    # Solve M q = omega p without dividing a cancellation-prone (A + B) p by omega.
    q = solve_triangular(lower.T, vectors * root)
    x, y = (p + q) / 2, (p - q) / 2
    return np.concatenate((omega, -omega)), np.block([[x, y], [y, x]])


class TestBosonicNorm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = Path(__file__).with_name("pin.py")
        data = json.loads(subprocess.check_output([sys.executable, "-B", pin]))
        cls.stable, *cls.unstable = data["cases"]
        cls.singular_m = data["singular_m"]
        cls.singular_n = data["singular_n"]
        cls.soft = data["soft"]

    def check_modes(self, case):
        a = np.array(case["a"])
        b = np.array(case["b"])
        omega, z = solve(a, b)
        assert_equal(omega.shape, (4,))
        assert_equal(z.shape, (4, 4))
        assert_equal(np.count_nonzero(omega > 0), 2)
        assert_equal(np.count_nonzero(omega < 0), 2)
        assert_allclose(omega, case["omega"], rtol=0, atol=ATOL)
        h = np.block([[a, b], [-b, -a]])
        assert_allclose(h @ z, z * omega, rtol=0, atol=ATOL)
        assert_allclose(z.T @ METRIC @ z, METRIC, rtol=0, atol=ATOL)
        return z

    def test_signed_modes(self):
        z = self.check_modes(self.stable)
        # Each real eigenvector has an arbitrary overall sign.
        expected = np.array(self.stable["z"])
        for col in range(4):
            actual = np.outer(z[:, col], z[:, col])
            target = np.outer(expected[:, col], expected[:, col])
            assert_allclose(actual, target, rtol=0, atol=ATOL)

        assert_allclose(abs(z[:, 0] @ z[:, 1]), 3 / 8, rtol=0, atol=ATOL)

    def test_resolved_soft_mode(self):
        self.check_modes(self.soft)

    def test_reject_singular_a_minus_b(self):
        with assert_raises_regex(ValueError, "unstable or marginal BSE"):
            solve(np.array(self.singular_m["a"]), np.array(self.singular_m["b"]))

    def test_reject_singular_a_plus_b(self):
        with assert_raises_regex(ValueError, r"unstable or marginal BSE: .*A \+ B"):
            solve(np.array(self.singular_n["a"]), np.array(self.singular_n["b"]))

    def test_euclidean_normalization_breaks_metric(self):
        z = np.array(self.stable["z"])
        unit = z / np.linalg.norm(z, axis=0)
        gram = unit.T @ METRIC @ unit
        assert_allclose(gram.diagonal()[:2], [8 / 9, 8 / 21], rtol=0, atol=ATOL)
        assert not np.allclose(gram, METRIC, rtol=0, atol=ATOL)

    def test_reject_entire_unstable_problem(self):
        pairs = sorted((case["u"], case["v"]) for case in self.unstable)
        assert_equal(pairs, [(-1, -1), (-1, 1), (1, -1), (1, 0)])
        for case in self.unstable:
            with (
                self.subTest(u=case["u"], v=case["v"], reason=case["reject"]),
                assert_raises_regex(ValueError, "unstable or marginal BSE"),
            ):
                solve(np.array(case["a"]), np.array(case["b"]))
