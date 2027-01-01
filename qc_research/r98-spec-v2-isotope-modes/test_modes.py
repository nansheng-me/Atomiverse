"""Offline pins and invariance checks for the three bent-water vibrations."""

import csv
import unittest
from itertools import permutations
from pathlib import Path

import numpy as np
from modes import ANGLE_DEG, FIELD, OXYGEN, D, H, Modes, check_span, rigid_columns, solve, track, water
from numpy.testing import assert_allclose, assert_array_equal, assert_raises_regex
from pin import LABELS, analytic, pyscf_modes

H2O = (OXYGEN, H, H)
D2O = (OXYGEN, D, D)
HDO = (OXYGEN, H, D)
XYZ, B, K = water()

# pin.py, analytic output in LABELS order (bend, symmetric stretch, antisymmetric stretch).
H_CM = [1838.4269807870053, 3887.9591833296736, 3944.214838056004]
D_CM = [1339.624025469389, 2815.082150482745, 2889.9874448982505]
SHIFT = [498.80295531761635, 1072.8770328469286, 1054.2273931577533]
RATIO = [0.7286794849452842, 0.7240513641585842, 0.7327155247766997]


def check_eigenpairs(xyz, masses, k, modes):
    mass = np.repeat(masses, 3)[:, None]
    u = modes.vectors
    assert_allclose(u.T @ (mass * u), np.eye(3), rtol=0, atol=1e-11)
    rigid = np.sqrt(mass) * rigid_columns(xyz, masses)
    assert_allclose((rigid / np.linalg.norm(rigid, axis=0)).T @ (np.sqrt(mass) * u), 0, rtol=0, atol=1e-11)
    rhs = mass * u * modes.roots
    residual = np.linalg.norm(k @ u - rhs, axis=0) / np.linalg.norm(rhs, axis=0)
    assert_allclose(residual, 0, rtol=0, atol=1e-11)


def solve_permuted(xyz, masses, k, order):
    """Check the permuted problem and restore Cartesian rows to oxygen-first order."""
    atoms = np.array(order)
    rows = (3 * atoms[:, None] + np.arange(3)).ravel()
    positions, m, hessian = xyz[atoms], np.array(masses)[atoms], k[np.ix_(rows, rows)]
    result = solve(positions, m, hessian)
    check_eigenpairs(positions, m, hessian, result)
    return Modes(result.roots, result.vectors[np.argsort(rows)])


class WaterModes(unittest.TestCase):
    def test_isotope_shifts(self):
        h, d = solve(XYZ, H2O, K), solve(XYZ, D2O, K)
        # Independently scramble order and signs so sorting by column cannot pass.
        order = [2, 0, 1]
        d = Modes(d.roots[order], d.vectors[:, order] * [-1, 1, -1])
        groups = list(track(h, d, B))
        assert_array_equal([i for i, _ in groups], [[0], [1], [2]])
        d_cm = d.cm[np.concatenate([j for _, j in groups])]
        assert_allclose(h.cm, H_CM, rtol=0, atol=1e-7)
        assert_allclose(d_cm, D_CM, rtol=0, atol=1e-7)
        assert_allclose(h.cm - d_cm, SHIFT, rtol=0, atol=1e-7)
        assert_allclose(d_cm / h.cm, RATIO, rtol=0, atol=1e-10)

    def test_isolated_stretches_reverse_order_between_isotopes(self):
        # This force constant lies between the H2O and D2O crossing values.
        field = (FIELD[0], 0.53, FIELD[2])
        xyz, b, k = water(field)
        h, d = solve(xyz, H2O, k), solve(xyz, D2O, k)
        assert_allclose(h.roots, analytic(H, field)[[0, 2, 1]], rtol=0, atol=1e-12)
        assert_allclose(d.roots, analytic(D, field), rtol=0, atol=1e-12)
        assert_array_equal(list(track(h, d, b)), [[[0], [0]], [[1], [2]], [[2], [1]]])

    def test_fixture_conventions(self):
        with (Path(__file__).parents[1] / "fixtures" / "isotopes.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert_array_equal([r["mode"] for r in rows], LABELS)
        for row in rows:
            h, d = float(row["H_cm-1"]), float(row["D_cm-1"])
            assert_allclose(h - d, float(row["redshift_cm-1"]), rtol=0, atol=1e-7)
            assert_allclose(d / h, float(row["D_over_H"]), rtol=0, atol=1e-10)

    def test_permutations_against_pyscf(self):
        for masses in (H2O, D2O, HDO):
            cm, reference = pyscf_modes(XYZ, masses, K)
            weight = np.sqrt(np.repeat(masses, 3))[:, None]
            for order in permutations(range(3)):
                with self.subTest(masses=masses, order=order):
                    result = solve_permuted(XYZ, masses, K, order)
                    assert_allclose(result.cm, cm, rtol=0, atol=1e-7)
                    for actual, expected in zip((weight * result.vectors).T, (weight * reference).T, strict=True):
                        assert_allclose(np.outer(actual, actual), np.outer(expected, expected), rtol=0, atol=1e-11)

    def test_stretch_crossing(self):
        g22 = 1 / H + (1 - np.cos(np.deg2rad(ANGLE_DEG))) / OXYGEN
        critical = analytic(H)[1] / g22
        for offset in (-1e-7, 0, 1e-7):
            with self.subTest(offset=offset):
                field = (FIELD[0], critical * (1 + offset), FIELD[2])
                xyz, b, k = water(field)
                h, d = solve(xyz, H2O, k), solve(xyz, D2O, k)
                for result, masses in ((h, H2O), (d, D2O)):
                    check_eigenpairs(xyz, masses, k, result)
                    assert_allclose(result.roots, np.sort(analytic(masses[1], field)), rtol=0, atol=1e-12)
                assert h.roots[0] < 0.5 * h.roots[1]
                if offset:
                    # The antisymmetric stretch moves from the lower to the upper column.
                    assert np.argmax(abs(b[1] @ h.vectors)) == (1 if offset < 0 else 2)
                else:
                    assert_allclose(h.roots[1], h.roots[2], rtol=0, atol=1e-14)
                _, reference = pyscf_modes(xyz, H2O, k)
                check_span(h.vectors[:, 1:], reference[:, 1:], H2O)
                for order in permutations(range(3)):
                    permuted = solve_permuted(xyz, H2O, k, order)
                    assert_allclose(permuted.roots, h.roots, rtol=0, atol=1e-12)
                    check_span(reference[:, 1:], permuted.vectors[:, 1:], H2O)

                for candidate in (d, h):
                    groups = list(track(h, candidate, b))
                    assert len(groups) == 2
                    assert_array_equal(groups[0], [[0], [0]])
                    assert_array_equal(groups[1], [[1, 2], [1, 2]])

                for transform in (np.diag([-1, 1]), np.eye(2)[::-1], np.array([[1, -1], [1, 1]]) / np.sqrt(2)):
                    rotated = h.vectors.copy()
                    rotated[:, 1:] = h.vectors[:, 1:] @ transform
                    groups = list(track(h, Modes(h.roots, rotated), b))
                    assert_array_equal(groups[1], [[1, 2], [1, 2]])
                    check_span(h.vectors[:, groups[1][0]], rotated[:, groups[1][1]], H2O)

                # Rotate a stretch toward the bend while preserving the mass Gram matrix.
                mixed = h.vectors.copy()
                mixed[:, :2] = mixed[:, :2] @ np.array([[0.8, -0.6], [0.6, 0.8]])
                left, right = list(track(h, Modes(h.roots, mixed), b))[1]
                with assert_raises_regex(ValueError, "mode spans"):
                    check_span(h.vectors[:, left], mixed[:, right], H2O)

    def test_degenerate_stretches_across_isotopes(self):
        xyz, b, k = water((0.55, 0.5381394997431062, 0.19))
        h, hdo = solve(xyz, H2O, k), solve(xyz, HDO, k)
        assert_allclose(h.roots[1], h.roots[2], rtol=0, atol=1e-14)
        rotated = h.vectors.copy()
        rotated[:, 1:] = rotated[:, 1:] @ np.array([[1, -1], [1, 1]]) / np.sqrt(2)
        swapped = solve_permuted(xyz, H2O, k, (0, 2, 1))
        # PySCF modes and internal projectors independently select HDO index 0.
        for basis in (h, Modes(h.roots, rotated), swapped):
            check_span(h.vectors[:, 1:], basis.vectors[:, 1:], H2O)
            for left, right in ((basis, hdo), (hdo, basis)):
                groups = list(track(left, right, b))
                assert len(groups) == 2
                assert_array_equal(groups[0], [[0], [0]])
                assert_array_equal(groups[1], [[1, 2], [1, 2]])

    def test_tied_assignments_keep_only_the_unambiguous_label(self):
        # A 45° rotation in orthonormal internal coordinates gives two equal optima.
        roots = np.arange(1.0, 4.0)
        rotated = np.eye(3)
        rotated[:2, :2] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
        groups = list(track(Modes(roots, np.eye(3)), Modes(roots, rotated), np.eye(3)))
        assert len(groups) == 2
        assert_array_equal(groups[0], [[0, 1], [0, 1]])
        assert_array_equal(groups[1], [[2], [2]])

    def test_rigid_contamination(self):
        reference = solve(XYZ, HDO, K)
        mass = np.repeat(HDO, 3)[:, None]
        r = rigid_columns(XYZ, HDO)
        dr = mass * r
        alpha = 1e-3
        contaminated = K + alpha * dr @ np.linalg.solve(r.T @ dr, dr.T)
        projected = solve(XYZ, HDO, contaminated)
        assert_allclose(projected.roots, reference.roots, rtol=0, atol=1e-12)
        full = np.linalg.eigvalsh(contaminated / np.sqrt(mass * mass.T))
        assert_allclose(full[:3], alpha, rtol=0, atol=1e-12)
        assert full[2] < reference.roots[0]

    def test_invalid_inputs(self):
        h = solve(XYZ, H2O, K)
        with assert_raises_regex(ValueError, "dependent internal"):
            list(track(h, h, np.zeros_like(B)))
        for bad in (0, -1, np.nan, np.inf):
            with assert_raises_regex(ValueError, "masses"):
                solve(XYZ, (OXYGEN, H, bad), K)
        with assert_raises_regex(ValueError, "symmetric"):
            solve(XYZ, H2O, np.tril(K))
        with assert_raises_regex(ValueError, "six independent"):
            solve(np.zeros_like(XYZ), H2O, K)
        with assert_raises_regex(ValueError, "positive vibrational"):
            solve(XYZ, H2O, -K)
