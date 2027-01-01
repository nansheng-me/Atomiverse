"""Triplet exchange cancellation and spin multiplicities in a static Γ model."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pin import ATOL, STRENGTHS, reference

# iterative imports bse by its bare name. Resolve both from the same immutable directory.
with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "fixtures" / "bse"), *sys.path]):
    from bse import solve
    from iterative import screen


def spin_matrix(eps, eri, nocc):
    """Assemble the independent ordered-pair Dyson reference in αα, ββ, αβ, βα order."""
    w = screen(eps, nocc, eri)
    gaps = (eps[None, nocc:] - eps[:nocc, None]).ravel()
    shape = (gaps.size, gaps.size)
    direct = w[:nocc, :nocc, nocc:, nocc:].transpose(0, 2, 1, 3).reshape(shape)
    exchange = eri[:nocc, nocc:, :nocc, nocc:].reshape(shape)
    spatial = np.diag(gaps) - direct
    blocks = np.eye(4)[:, :, None, None] * spatial
    # Only αα and ββ conserve spin, so exchange couples just these two sectors.
    blocks[:2, :2] += exchange
    return blocks.transpose(0, 2, 1, 3).reshape(4 * gaps.size, 4 * gaps.size)


def check_close(actual, expected, label):
    """Compare finite arrays without broadcasting or a relative allowance."""
    np.testing.assert_equal(np.shape(actual), np.shape(expected), err_msg=label)
    np.testing.assert_equal(np.isfinite(actual).all(), True, err_msg=label)
    np.testing.assert_equal(np.isfinite(expected).all(), True, err_msg=label)
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0, equal_nan=False, err_msg=label)


def check_triplet(matrix, energies, pin):
    low, high = pin["triplet"][:2]
    parallel, perpendicular = np.asarray(pin["projectors"])
    check_close(matrix, low * parallel + high * perpendicular, "triplet exchange cancellation")
    check_close(energies, pin["triplet"], "triplet spatial spectrum")


def check_clusters(energies, vectors, levels, ranks, projectors):
    """Compare entire eigenspaces so the basis can rotate within a degenerate level."""
    for energy, rank, projector in zip(levels, ranks, projectors, strict=True):
        cluster = vectors[:, abs(energies - energy) <= ATOL]
        np.testing.assert_equal(cluster.shape[1], rank, err_msg="triplet multiplicity")
        check_close(cluster @ cluster.T, projector, "triplet cluster projector")


def check_sectors(full, result, pin):
    # Columns are the symmetric and antisymmetric spin combinations and the two flips.
    rotation = np.eye(4)
    rotation[:2, :2] = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    size = len(pin["triplet"])
    np.testing.assert_equal(full.shape, (4 * size, 4 * size))
    transform = np.kron(rotation, np.eye(size))
    projected = transform.T @ full @ transform
    blocks = projected.reshape(4, size, 4, size).transpose(0, 2, 1, 3)
    cross = blocks[~np.eye(4, dtype=bool)]
    check_close(cross, np.zeros_like(cross), "intersector coupling")
    for index, name in enumerate(("singlet", "triplet M=0", "triplet αβ", "triplet βα")):
        channel = "triplet" if index else "singlet"
        block = blocks[index, index]
        check_close(block, result["h_" + channel], name + " block")
        check_close(np.linalg.eigvalsh(block), pin[channel], name + " spectrum")

    energies, vectors = np.linalg.eigh(full)
    check_close(energies, sorted(pin["singlet"] + 3 * pin["triplet"]), "full spin spectrum")
    spin_projector = rotation[:, 1:] @ rotation[:, 1:].T
    projectors = [np.kron(spin_projector, p) for p in pin["projectors"]]
    check_clusters(energies, vectors, pin["triplet"][:2], pin["spin_ranks"], projectors)


class TestTriplet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for strength in STRENGTHS:
            pin = reference(strength)
            eps = np.asarray(pin["eps"])
            factors = np.asarray(pin["factors"])
            pairs = factors.reshape(len(factors), -1)
            eri = (pairs.T @ pairs).reshape((eps.size,) * 4)
            result = solve(eps, eri, pin["nocc"])
            full = spin_matrix(eps, eri, pin["nocc"])
            cls.cases.append((pin, result, full, eri[0, 1:, 0, 1:]))

    def test_spatial_eigenpairs(self):
        for pin, result, _, exchange in self.cases:
            with self.subTest(strength=pin["lambda"]):
                check_triplet(result["h_triplet"], result["triplet"], pin)
                check_close(result["h_singlet"] - result["h_triplet"], 2 * exchange, "singlet exchange")
                check_close(result["singlet"], pin["singlet"], "singlet spectrum")
                for channel in ("triplet", "singlet"):
                    vectors = result[channel + "_vectors"]
                    np.testing.assert_equal(vectors.shape, (3, 3))
                    check_close(vectors.T @ vectors, np.eye(3), channel + " orthogonality")
                    residual = result["h_" + channel] @ vectors - vectors * result[channel]
                    check_close(np.linalg.norm(residual, axis=0), np.zeros(3), channel + " residual norms")
                check_clusters(
                    result["triplet"],
                    result["triplet_vectors"],
                    pin["triplet"][:2],
                    pin["spatial_ranks"],
                    pin["projectors"],
                )

    def test_spin_multiplets(self):
        for pin, result, full, _ in self.cases:
            with self.subTest(strength=pin["lambda"]):
                check_sectors(full, result, pin)

    def test_exchange_response(self):
        first, second = (case[1] for case in self.cases)
        check_close(second["h_triplet"], first["h_triplet"], "fixed screened attraction")
        check_close(second["triplet"], first["triplet"], "triplet invariance")
        # The s singlet moves by 2 ||s||² (0.07² - 0.05²) Ha and remains highest.
        shift = 0.0096
        check_close(second["singlet"] - first["singlet"], [0.0, 0.0, shift], "singlet response")

    def test_reject_exchange_leak(self):
        pin, result, _, exchange = self.cases[0]
        check_triplet(result["h_triplet"], result["triplet"], pin)
        faulty = result["h_triplet"] + exchange
        roots = np.linalg.eigvalsh(faulty)
        with np.testing.assert_raises_regex(AssertionError, "triplet exchange cancellation"):
            check_triplet(faulty, roots, pin)

    def test_reject_spin_flip_splitting(self):
        pin, result, full, _ = self.cases[0]
        check_sectors(full, result, pin)
        faulty = full.copy()
        size = len(pin["triplet"])
        flip = slice(2 * size, 3 * size)
        faulty[flip, flip] += 1e-5 * np.eye(size)
        with np.testing.assert_raises_regex(AssertionError, "triplet αβ block"):
            check_sectors(faulty, result, pin)
