"""Check invariant subspaces against PySCF and the closed-form symmetric limit."""

import unittest

import numpy as np
from natural_orbitals import solve
from numpy.linalg import norm
from numpy.testing import assert_allclose, assert_raises_regex
from pin import ROTATION, reference

TOL = 1e-12
PROJECTOR_TOL = 1e-10


class NaturalOrbitalsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = {delta: reference(delta) for delta in (0.0, 0.4)}
        cls.site = {delta: solve(delta, np.eye(3)) for delta in cls.pins}
        cls.rotated = {delta: solve(delta, ROTATION) for delta in cls.pins}

    def assert_spectrum(self, state, target):
        assert_allclose(state.occupations, target["occupations"], atol=TOL, rtol=0)
        for (rank, projector), block in zip(state.blocks(), target["blocks"], strict=True):
            assert rank == block["rank"]
            assert norm(projector - block["projector"]) <= PROJECTOR_TOL, f"rank-{rank} projector"

    def test_invalid_basis(self):
        identity = np.eye(3)
        for reason, basis in (
            ("repeated column", identity[:, [0, 1, 1]]),
            ("scaled columns", (1 + 1e-8) * identity),
            ("wrong shape", identity[:, :2]),
            ("complex", (1 + 1j) * identity),
            ("nonfinite", np.diag([1, 1, np.nan])),
        ):
            with self.subTest(reason=reason), assert_raises_regex(ValueError, "basis"):
                solve(0.0, basis)

    def test_pyscf_reference(self):
        for delta, pin in self.pins.items():
            for name, state in (("site", self.site[delta]), ("rotated", self.rotated[delta])):
                with self.subTest(delta=delta, basis=name):
                    assert_allclose(state.energies, pin["energies"], atol=TOL, rtol=0)
                    assert norm(state.density - pin[name]["density"]) <= TOL
                    self.assert_spectrum(state, pin[name])

    def test_physical_invariants(self):
        for delta, ranks in ((0.0, [1, 2]), (0.4, [1, 1, 1])):
            for name, state in (("site", self.site[delta]), ("rotated", self.rotated[delta])):
                with self.subTest(delta=delta, basis=name):
                    for array in state:
                        assert np.isfinite(array).all()
                    assert state.energies[1] - state.energies[0] > 1.0
                    assert_allclose(norm(state.ci), 1, atol=TOL, rtol=0)
                    assert norm(state.density - state.density.T) <= TOL
                    assert_allclose(np.trace(state.density), 2, atol=TOL, rtol=0)
                    assert np.all(np.diff(state.occupations) <= 0)
                    assert state.occupations.min() >= -TOL
                    assert state.occupations.max() <= 2 + TOL
                    blocks = state.blocks()
                    assert [rank for rank, _ in blocks] == ranks
                    total = np.zeros((3, 3))
                    for rank, p in blocks:
                        assert_allclose(np.trace(p), rank, atol=PROJECTOR_TOL, rtol=0)
                        assert norm(p @ p - p) <= PROJECTOR_TOL
                        total += p
                    assert norm(total - np.eye(3)) <= PROJECTOR_TOL

    def test_symmetric_triangle(self):
        state = self.site[0.0]
        j = np.ones((3, 3))
        ci = (2 * j - np.eye(3)) / np.sqrt(27)
        assert min(norm(state.ci - ci), norm(state.ci + ci)) <= TOL
        assert_allclose(state.energies[0], -3, atol=TOL, rtol=0)
        assert norm(state.density - 2 * ci @ ci) <= TOL
        assert_allclose(state.occupations, np.array([50, 2, 2]) / 27, atol=TOL, rtol=0)
        (_, p), (_, complement) = state.blocks()
        assert norm(p - j / 3) <= PROJECTOR_TOL
        assert norm(complement - (np.eye(3) - j / 3)) <= PROJECTOR_TOL

    def test_basis_covariance(self):
        q = ROTATION
        for delta, site in self.site.items():
            with self.subTest(delta=delta):
                rotated = self.rotated[delta]
                assert norm(rotated.density - q.T @ site.density @ q) <= TOL
                for (rank, p), (new_rank, new_p) in zip(site.blocks(), rotated.blocks(), strict=True):
                    assert new_rank == rank
                    assert norm(new_p - q.T @ p @ q) <= PROJECTOR_TOL

    def test_rotation_within_doublet(self):
        state = self.rotated[0.0]
        vectors = state.orbitals.copy()
        vectors[:, 1:] = vectors[:, 1:] @ np.array([[0.6, -0.8], [0.8, 0.6]])
        self.assert_spectrum(state._replace(orbitals=vectors), self.pins[0.0]["rotated"])

    def test_stale_doublet_fails_with_correct_occupations(self):
        state = self.rotated[0.0]
        target = self.pins[0.0]["rotated"]
        vectors = state.orbitals.copy()
        vectors[:, 1:] = self.site[0.0].orbitals[:, 1:]
        stale = state._replace(orbitals=vectors)
        assert norm(stale.blocks()[1][1] - target["blocks"][1]["projector"]) > 0.8
        with assert_raises_regex(AssertionError, "rank-2 projector"):
            self.assert_spectrum(stale, target)

    def test_block_tolerance_uses_first_member(self):
        # Adjacent spacings alone would chain the third vector into the first block.
        state = self.site[0.0]._replace(occupations=np.array([2e-10, 1e-10, 0.0]))
        assert [rank for rank, _ in state.blocks()] == [2, 1]
