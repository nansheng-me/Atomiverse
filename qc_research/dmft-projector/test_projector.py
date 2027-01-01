"""Si bond regression, projector contracts and archived gauge convention."""

import json
import unittest
from pathlib import Path

import numpy as np
from fixtures.dmft.dmft import wannier_h
from pin import BOHR_ANG, bond_basis, reference, silicon
from projector import SI_CENTERS, project, weakest_overlap

HERE = Path(__file__).resolve().parent


def check_close(actual, expected, atol=1e-10):
    assert np.shape(actual) == np.shape(expected)
    assert np.all(np.isfinite(actual))
    assert np.all(np.isfinite(expected))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, equal_nan=False)


class TestSiProjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings, *cls.rows = map(json.loads, (HERE / "pins.jsonl").read_text().splitlines())
        cls.points = list(silicon())

    def test_silicon_mesh(self):
        basis = bond_basis()
        assert len(self.rows) == 8
        projections = {}
        for (k, q, c), row in zip(self.points, self.rows, strict=True):
            with self.subTest(k=k):
                assert tuple(row["k"]) == k
                assert row["g"] == len(q)
                p = project(q, c, SI_CENTERS, k=k)
                projections[k] = p
                check_close(p.singular_values, row["s"])
                metric = np.array(row["B"])
                check_close(p.overlap.conj().T @ p.overlap, metric[..., 0] + 1j * metric[..., 1])
                _, _, orbitals, gauge = reference(basis, q, c)
                check_close(p.orbitals, orbitals)
                check_close(p.gauge, gauge)
                check_close(p.orbitals.conj().T @ p.orbitals, np.eye(4), atol=1e-11)
                check_close(p.gauge.conj().T @ p.gauge, np.eye(4), atol=1e-11)
        worst, minimum = weakest_overlap(projections.items())
        check_close(minimum, self.settings["s_min"])
        check_close(projections[worst].singular_values[-1], minimum)
        assert len(projections) == 8

    def test_occupied_basis_rotation(self):
        rotation = np.fft.fft(np.eye(4), norm="ortho")
        for k, q, c in self.points:
            with self.subTest(k=k):
                p = project(q, c, SI_CENTERS, k=k)
                rotated = project(q, c @ rotation, SI_CENTERS, k=k)
                check_close(rotated.singular_values, p.singular_values)
                check_close(rotated.orbitals, p.orbitals)
                check_close(rotated.gauge, rotation.conj().T @ p.gauge)

    def test_unitary_spectrum_cannot_replace_raw_spectrum(self):
        k, q, c = self.points[0]
        p = project(q, c, SI_CENTERS, k=k)
        expected = self.rows[0]["s"]
        check_close(p.singular_values, expected)
        wrong = np.linalg.svd(p.gauge, compute_uv=False)
        check_close(wrong, np.ones(4))
        with np.testing.assert_raises_regex(AssertionError, "Not equal to tolerance"):
            check_close(wrong, expected)

    def test_duplicate_center_rejected(self):
        _, q, c = self.points[0]
        centers = SI_CENTERS.copy()
        centers[1] = centers[0]
        with np.testing.assert_raises_regex(ValueError, r"k=Gamma: s_min=[0-9.e+-]+ must exceed 0\.01"):
            project(q, c, centers, k="Gamma")


class TestProjection(unittest.TestCase):
    def test_cutoff_is_strict(self):
        # The second Gaussian coefficient underflows, so the overlap equals c[0,0].
        q = [[0, 0, 0], [50, 0, 0]]
        center = [[0, 0, 0]]
        for s in (0.009, 0.01):
            c = [[s], [np.sqrt(1 - s**2)]]
            with np.testing.assert_raises_regex(ValueError, "k=3: s_min="):
                project(q, c, center, k=3)
        s = 0.011
        p = project(q, [[s], [np.sqrt(1 - s**2)]], center, k=3)
        check_close(p.singular_values, [s], atol=1e-14)

    def test_subnormal_gaussian_square_below_cutoff(self):
        # The first coefficient squares to a subnormal, the second vanishes.
        # The normalized trial is therefore (1, 0) and the raw overlap is s.
        s = 0.00995
        c = [[s], [np.sqrt(1 - s**2)]]
        with np.testing.assert_raises_regex(ValueError, "k=0: s_min=") as error:
            project([[20.39, 0, 0], [50, 0, 0]], c, [[0, 0, 0]], k=0)
        reported = str(error.exception).split("s_min=")[1].split()[0]
        check_close(float(reported), s, atol=1e-14)

    def test_subnormal_gaussian_ratio_across_cutoff(self):
        # The common exp(-740) cancels. The second row adds log(n) to the
        # exponent's magnitude, so the normalized trial is (n, 1) / hypot(n, 1).
        x = 2 * BOHR_ANG * np.sqrt(740)
        c = [[0], [1]]
        center = [[0, 0, 0]]
        q = [[x, 0, 0], [x, 2 * BOHR_ANG * np.sqrt(np.log(101)), 0]]
        with np.testing.assert_raises_regex(ValueError, "k=4: s_min=") as error:
            project(q, c, center, k=4)
        reported = str(error.exception).split("s_min=")[1].split()[0]
        check_close(float(reported), 1 / np.hypot(101, 1), atol=1e-14)

        q[1][1] = 2 * BOHR_ANG * np.sqrt(np.log(99))
        p = project(q, c, center, k=4)
        check_close(p.singular_values, [1 / np.hypot(99, 1)], atol=1e-14)

    def test_invalid_input(self):
        q = np.zeros((2, 3))
        c = np.eye(2)
        for vectors, columns, centers, reason in (
            (q[:1], c, q, "wave vectors"),
            (q, c, q[:1], "centers"),
            (q, c[:, :0], q, "occupied columns"),
            (q, c[:, 0], q, "occupied columns"),
            (q, c * 2, q, "orthonormal"),
            (q + 1j, c, q, "real"),
            (q, c, q + 1j, "real"),
            (q + np.inf, c, q, "infs or NaNs"),
            (q, c + np.nan, q, "infs or NaNs"),
            (q, c, q + np.nan, "infs or NaNs"),
            (q + 50, c, q, "nonzero Gaussian norms"),
        ):
            with self.subTest(reason=reason), np.testing.assert_raises_regex(ValueError, reason):
                project(vectors, columns, centers, k=0)


class TestArchivedGauge(unittest.TestCase):
    def test_band_to_bond_convention(self):
        with np.load(HERE.parent / "fixtures" / "projected.npz", allow_pickle=False) as archive:
            gauge = archive["gauge"]
            check_close(gauge.conj().swapaxes(1, 2) @ gauge, np.broadcast_to(np.eye(4), (8, 4, 4)))
            check_close(wannier_h(2 * archive["bands_ha"], gauge), archive["h"])
