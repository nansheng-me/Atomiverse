"""CPU block decomposition and regression checks for a complex response Jacobian."""

import json
import subprocess
import sys
import unittest
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.linalg import eig
from scipy.sparse.csgraph import connected_components


def require_rank(matrix, name):
    """Reject numerically deficient matrices and return the 2-norm condition number."""
    singular = np.linalg.svd(matrix, compute_uv=False)
    if not np.isfinite(singular).all() or singular[-1] <= 1e-10 * max(1, singular[0]):
        raise ValueError(f"rank-deficient {name}")
    return singular[0] / singular[-1]


def _check_pair_rank(action, overlap, tol):
    """Reject a nonscalar rank-one action after undoing projection scaling."""
    if np.linalg.matrix_rank(action, tol=tol) == 2:
        return

    # U† D V = diag(s) H. A small principal cosine can hide either a
    # resolved splitting or a Jordan coupling in the projected action D.
    u, singular, vh = np.linalg.svd(overlap)
    if singular[-1] == 0:
        raise ValueError("rank-deficient right eigenbasis")
    restored = (u.conj().T @ action @ vh.conj().T) / singular[:, None]
    if np.linalg.matrix_rank(restored, tol=tol) == 1:
        # An inexact centroid contributes a scalar multiple of the identity.
        offset = np.trace(restored) / 2
        if np.linalg.norm(restored - offset * np.eye(2)) > tol:
            raise ValueError("rank-deficient right eigenbasis")


def refine_basis(a, roots, basis, labels):
    """Cancel the first-order residual outside each projector block."""
    # Accumulate the small difference before rounding it for the dense solve.
    x = basis.astype(np.clongdouble)
    residual = np.linalg.solve(basis, (a @ x - x * roots).astype(complex))
    gaps = roots[None, :] - roots[:, None]
    separate = labels[:, None] != labels[None, :]
    correction = np.divide(residual, gaps, out=np.zeros_like(residual), where=separate)
    refined = x + basis @ correction
    return refined / np.linalg.norm(refined, axis=0)


def decompose(a):
    """Return paired eigenvectors and (right basis, dual rows, reduced matrix) blocks."""
    roots, left, right = eig(a, left=True, right=True)
    cond_right = require_rank(right, "right eigenbasis")
    cond_left = require_rank(left, "left eigenbasis")

    order = roots.argsort()
    gaps = np.abs(np.subtract.outer(roots[order], roots[order]))
    # A size-two Jordan block can split by O(sqrt(eps) * ||A||).
    scale = np.linalg.norm(a, ord=np.inf)
    roundoff = len(a) * np.finfo(roots.dtype).eps
    tol = roundoff * scale
    # Coupling to a distant root can amplify the split. Include overlapping
    # Bauer-Fike disks for the computed bases in the rank diagnostic.
    radius = max(np.sqrt(roundoff) * scale, tol * max(cond_left, cond_right))
    candidates = np.triu(gaps <= 2 * radius, k=1)
    for pair in order[np.argwhere(candidates)]:
        ql, _ = np.linalg.qr(left[:, pair])
        qr, _ = np.linalg.qr(right[:, pair])
        qr = qr.astype(np.clongdouble)
        image = a @ qr - roots[pair].mean() * qr
        action = (ql.conj().T @ image).astype(complex)
        overlap = (ql.conj().T @ qr).astype(complex)
        _check_pair_rank(action, overlap, tol)

    # A distant complex root can sort between two close roots.
    _, labels = connected_components(gaps <= 1e-6, directed=False)
    grouped = labels.argsort(kind="stable")
    order = order[grouped]
    boundaries = np.r_[0, np.cumsum(np.bincount(labels))]
    roots = roots[order]
    labels = labels[grouped]
    left = refine_basis(a.conj().T, roots.conj(), left[:, order], labels).astype(complex)
    refined = refine_basis(a, roots, right[:, order], labels)
    right = refined.astype(complex)
    require_rank(right, "right eigenbasis")
    require_rank(left, "left eigenbasis")

    rows = left.conj().T
    overlap = rows @ right
    groups = [slice(i, j) for i, j in pairwise(boundaries)]
    for c in groups:
        require_rank(overlap[c, c], "block overlap")

    # Include off-block overlaps, then square the residual I - B R in one step.
    dual = np.linalg.solve(overlap, rows)
    dual = dual + (np.eye(len(a)) - dual @ refined) @ dual
    blocks = []
    for c in groups:
        h = dual[c] @ a @ refined[:, c]
        blocks.append((right[:, c], dual[c].astype(complex), h.astype(complex)))
    return roots, left, right, blocks


def response(blocks, z):
    """Evaluate the resolvent and independently solve the adjoint block systems."""
    forward = []
    adjoint = []
    for r, dual, h in blocks:
        shifted = z * np.eye(len(h)) - h
        forward.append(np.linalg.solve(shifted, dual))
        adjoint.append(np.linalg.solve(shifted.conj().T, r.conj().T))
    # Contract each stack once instead of accumulating a full matrix per block.
    right = np.hstack([r for r, _, _ in blocks])
    rows = np.vstack([dual for _, dual, _ in blocks])
    return right @ np.vstack(forward), rows.conj().T @ np.vstack(adjoint)


def decode_complex(obj):
    if obj.keys() == {"real", "imag"}:
        return np.asarray(obj["real"]) + 1j * np.asarray(obj["imag"])
    return obj


def check_close(actual, expected):
    np.testing.assert_equal(np.shape(actual), np.shape(expected))
    np.testing.assert_equal(np.isfinite(actual).all(), True)
    np.testing.assert_equal(np.isfinite(expected).all(), True)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)


class TestBiorthogonal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = Path(__file__).with_name("pin.py")
        output = subprocess.check_output([sys.executable, "-B", str(pin)], text=True)
        cls.data = json.loads(output, object_hook=decode_complex)
        np.testing.assert_equal([case["delta"] for case in cls.data["cases"]], [2**-26, 0])
        np.testing.assert_equal(cls.data["z"], 2 + 0.5j)

    def test_eigenpairs_and_dual_rows(self):
        for case in self.data["cases"]:
            with self.subTest(delta=case["delta"]):
                a = case["matrix"]
                roots, left, right, blocks = decompose(a)
                check_close(roots, case["spectrum"])
                check_close(a @ right, right * roots)
                check_close(a.conj().T @ left, left * roots.conj())
                np.testing.assert_equal([r.shape[1] for r, _, _ in blocks], [2, 1])
                dual = np.vstack([b for _, b, _ in blocks])
                check_close(dual @ right, np.eye(len(a)))

    def test_distant_complex_root_does_not_separate_the_pair(self):
        case = self.data["cases"][0]
        distant = 1 + case["delta"] / 2 + 1j
        a = case["matrix"] + (distant - 3) * case["right"][1]
        roots, left, right, blocks = decompose(a)
        check_close(roots, [1, 1 + case["delta"], distant])
        check_close(a @ right, right * roots)
        check_close(a.conj().T @ left, left * roots.conj())
        check_close([r @ b for r, b, _ in blocks], case["right"])
        check_close(np.vstack([b for _, b, _ in blocks]) @ right, np.eye(3))

    def test_oblique_projectors(self):
        for case in self.data["cases"]:
            a = case["matrix"]
            _, _, _, blocks = decompose(a)
            right = [r @ b for r, b, _ in blocks]
            left = [b.conj().T @ r.conj().T for r, b, _ in blocks]
            for side, projectors, operator in (("right", right, a), ("left", left, a.conj().T)):
                with self.subTest(delta=case["delta"], side=side):
                    check_close(sum(projectors), np.eye(len(a)))
                    for i, p in enumerate(projectors):
                        check_close(p, case[side][i])
                        check_close(operator @ p, p @ operator)
                        for j, q in enumerate(projectors):
                            check_close(p @ q, p if i == j else np.zeros_like(p))

    def test_resolvent_and_adjoint(self):
        for case in self.data["cases"]:
            with self.subTest(delta=case["delta"]):
                _, _, _, blocks = decompose(case["matrix"])
                forward, adjoint = response(blocks, self.data["z"])
                check_close(forward, case["response"])
                check_close(adjoint, case["response"].conj().T)

    def test_scaled_similarity_preserves_cross_block_duality_and_response(self):
        # Scaling N preserves N² = 0, so the two factors are still inverses.
        identity = np.eye(3)
        n = 8 * np.outer([1, 1j, 1], [1, 0.5j, -0.5])
        s, t = identity + n, identity - n
        z = self.data["z"]
        # A coordinate swap exposes roundoff in the semisimple invariant subspace.
        for case, order in zip(self.data["cases"], ([0, 1, 2], [1, 0, 2]), strict=True):
            with self.subTest(delta=case["delta"]):
                spectrum = np.array(case["spectrum"])
                x, y = s[order], t[:, order]
                _, _, right, blocks = decompose((x * spectrum) @ y)
                check_close(np.vstack([b for _, b, _ in blocks]) @ right, identity)
                projectors = [r @ b for r, b, _ in blocks]
                check_close(sum(projectors), identity)
                check_close(projectors, [x[:, :2] @ y[:2], x[:, 2:] @ y[2:]])
                expected = (x / (z - spectrum)) @ y
                forward, adjoint = response(blocks, z)
                check_close(forward, expected)
                check_close(adjoint, expected.conj().T)

    def test_split_doublet_with_apparent_rank_one_projection(self):
        spectrum = np.array(self.data["cases"][0]["spectrum"])
        a = np.diag(spectrum.astype(complex))
        a[0, 2] = 6144
        roots, _, _, blocks = decompose(a)
        check_close(roots, spectrum)

        # The singleton at 3 has right vector (3072, 0, 1) and left row e3ᵀ.
        singleton = np.zeros_like(a)
        singleton[:, 2] = [3072, 0, 1]
        expected = np.array([np.eye(3) - singleton, singleton])
        projectors = [r @ b for r, b, _ in blocks]
        check_close(projectors, expected)
        left = [b.conj().T @ r.conj().T for r, b, _ in blocks]
        check_close(left, expected.conj().transpose(0, 2, 1))
        check_close(sum(projectors), np.eye(3))

        z = self.data["z"]
        inverse = np.diag(1 / (z - spectrum))
        inverse[0, 2] = 6144 / ((z - 1) * (z - 3))
        forward, adjoint = response(blocks, z)
        check_close(forward, inverse)
        check_close(adjoint, inverse.conj().T)

    def test_semisimple_doublet_with_inexact_centroid(self):
        identity = np.eye(3)
        m = np.outer([4, 4, 2], [5, -5, 1])
        # M² = 2M, so M/2 projects onto the singleton at 3.
        a = (identity + m).astype(complex)
        roots, _, _, blocks = decompose(a)
        check_close(roots, [1, 1, 3])
        projectors = [r @ b for r, b, _ in blocks]
        pair, singleton = identity - m / 2, m / 2
        check_close(projectors, [pair, singleton])
        check_close(sum(projectors), identity)
        z = self.data["z"]
        expected = pair / (z - 1) + singleton / (z - 3)
        forward, adjoint = response(blocks, z)
        check_close(forward, expected)
        check_close(adjoint, expected.conj().T)

    def test_jordan_defect_is_rejected_before_normalization(self):
        defect = self.data["defect"]
        np.testing.assert_equal(defect["reject"], True)
        jordan = defect["matrix"]
        rotated = np.array([[1.5, 0.5, 0], [-0.5, 0.5, 0], [0, 0, 3]], dtype=complex)
        scaled = jordan.copy()
        scaled[0, 1] = 1e-7
        amplified = np.array([[65, 64, 0], [-64, -63, 0], [0, 0, 3]], dtype=complex)
        # In the orthonormal basis (e1-e3)/√2, e2, (e1+e3)/√2 the diagonal
        # is (1, 1, 3) and both superdiagonal entries are 128√2.
        coupled = np.array([[2, 128, 1], [128, 1, 128], [1, -128, 2]], dtype=complex)
        # The last row still forces x3 = 0, but the left projection hides J12.
        oblique = scaled.copy()
        oblique[0, 2] = 32768
        # A second coupling makes the projected action look like a scalar offset.
        tilted = oblique.copy()
        tilted[1, 2] = 8
        for a in (jordan, rotated, scaled, amplified, coupled, oblique, tilted):
            with (
                self.subTest(matrix=a),
                patch.object(np.linalg, "solve", side_effect=AssertionError("solve before rejection")),
                np.testing.assert_raises_regex(ValueError, "^rank-deficient right eigenbasis$"),
            ):
                decompose(a)

    def test_rank_cutoff_includes_absolute_and_relative_boundary(self):
        for scale in (0.5, 2.0):
            cutoff = 1e-10 * max(1, scale)
            with self.subTest(scale=scale):
                with np.testing.assert_raises_regex(ValueError, "^rank-deficient block overlap$"):
                    require_rank(np.diag([scale, cutoff]), "block overlap")
                require_rank(np.diag([scale, 2 * cutoff]), "block overlap")

    def test_right_adjoint_fails_closure(self):
        split = self.data["cases"][0]
        _, _, right, _ = decompose(split["matrix"])
        error = np.max(np.abs(right @ right.conj().T - np.eye(len(right))))
        np.testing.assert_equal(np.isfinite(error), True)
        np.testing.assert_array_less(1e-3, error)
