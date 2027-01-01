"""Check the silicon TDA spectra against ordered-pair screening and explicit spins."""

import hashlib
import sys
import unittest
from itertools import product
from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
sys.path.insert(0, str(FIXTURES / "bse"))
try:
    from bse import solve
    from iterative import screen
finally:
    sys.path.pop(0)


def spin_blocks(eps, eri, nocc, start):
    """Project the spin-conserving matrix in empty-major transition order."""
    w = screen(eps, nocc, eri)
    pairs = [(i, a) for a in range(nocc, len(eps)) for i in range(nocc)]
    count = len(pairs)
    direct = np.empty((count, count))
    exchange = np.empty_like(direct)
    for p, (i, a) in enumerate(pairs):
        for q, (j, b) in enumerate(pairs):
            direct[p, q] = -w[i, j, a, b]
            exchange[p, q] = eri[i, a, j, b]
        direct[p, p] += eps[a] - eps[i]

    same_spin = direct + exchange
    h = np.block([[same_spin, exchange], [exchange, same_spin]])
    eye = np.eye(count)
    rotation = np.block([[eye, eye], [eye, -eye]]) / np.sqrt(2)
    labels = [(i + start, a + start) for i, a in pairs]
    return labels, w, exchange, rotation.T @ h @ rotation


# PySCF 2.15.1, python -B qc_research/r98-bse-v2-silicon-window/pin.py
# (start, stop) -> transition count and endpoints of roots_Ha.{singlet,triplet}.
PINS = {
    (0, 12): (32, (0.09685750203357443, 0.8855469545999999), (0.0549720559054739, 0.8389735819636015)),
    (0, 8): (16, (0.09423618058367854, 0.6778219995722675), (0.05560750690815337, 0.5784470331899453)),
    (1, 8): (12, (0.0942361805836755, 0.1894661194395807), (0.05560750690815062, 0.1327300976468061)),
    (1, 7): (9, (0.0942361805836744, 0.18392467593205905), (0.05560750690814954, 0.08763477440346609)),
}
ATOL_HA = 1e-11


def check_close(actual, expected, atol=ATOL_HA):
    np.testing.assert_allclose(np.asarray_chkfinite(actual), np.asarray_chkfinite(expected), rtol=0, atol=atol)


class TestSiliconWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = FIXTURES / "si.npz"
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == "501aa735ec2a85d148f26f700265ae2c242e7cb6c22a0290bf6eb68685704bec"
        )
        with np.load(path, allow_pickle=False) as data:
            cls.eps, cls.eri, cls.nocc = data["eps"], data["eri"], int(data["nocc"])
        assert (len(cls.eps), cls.nocc) == (12, 4)
        cls.results = {}
        for start, stop in PINS:
            bands = slice(start, stop)
            cls.results[start, stop] = solve(cls.eps[bands], cls.eri[(bands,) * 4], cls.nocc - start)

    def test_rank_one_screening_and_projection(self):
        # For V = y y^T, the scalar dielectric factor is 1 + 4 y_01^2 / gap.
        y = np.array([[0.2, 0.1], [0.1, 0.3]])
        eri = np.multiply.outer(y, y)
        labels, w, _, projected = spin_blocks(np.array([-0.3, 0.2]), eri, 1, 0)
        assert labels == [(0, 1)]
        check_close(w, eri / 1.08)
        triplet = 0.5 - 0.06 / 1.08
        check_close(projected, np.diag([triplet + 0.02, triplet]))

    def test_rescreened_spectra(self):
        for (start, stop), (count, singlet, triplet) in PINS.items():
            with self.subTest(window=(start, stop)):
                result = self.results[start, stop]
                retained = np.arange(start, stop)
                labels, w, exchange, projected = spin_blocks(
                    self.eps[retained], self.eri[np.ix_(*(retained,) * 4)], self.nocc - start, start
                )
                expected = list(product(range(start, self.nocc), range(self.nocc, stop)))
                pairs = list(zip(result["i"] + start, result["a"] + start, strict=True))
                assert pairs == expected
                assert len(labels) == len(set(labels)) == len(expected) == count
                assert set(labels) == set(expected)
                index = {pair: p for p, pair in enumerate(labels)}
                order = [index[pair] for pair in pairs]
                mapped = np.ix_(order, order)
                check_close(result["w"], w)
                check_close(projected[:count, count:], 0)
                check_close(projected[count:, :count], 0)
                check_close(result["h_singlet"] - result["h_triplet"], 2 * exchange[mapped])

                for spin, block, endpoints in (
                    ("singlet", projected[:count, :count], singlet),
                    ("triplet", projected[count:, count:], triplet),
                ):
                    with self.subTest(spin=spin):
                        roots = result[spin]
                        vectors = result[spin + "_vectors"]
                        assert roots.shape == (count,)
                        assert vectors.shape == (count, count)
                        assert np.all(np.diff(roots) >= 0)
                        kernel = block[mapped]
                        check_close(result["h_" + spin], kernel)
                        check_close(roots, np.linalg.eigvalsh(block))
                        check_close(roots[[0, -1]], endpoints)
                        check_close(kernel @ vectors, vectors * roots)
                        check_close(vectors.T @ vectors, np.eye(count), atol=1e-12)

                if (start, stop) == (1, 7):
                    one_exchange = np.linalg.eigvalsh(projected[count:, count:] + exchange)
                    assert np.max(abs(one_exchange - result["singlet"])) > 1e-4

    def test_fixed_screening_interlacing(self):
        full = self.results[0, len(self.eps)]
        for (start, stop), screened in self.results.items():
            with self.subTest(window=(start, stop)):
                keep = np.flatnonzero((full["i"] >= start) & (full["a"] < stop))
                size = len(keep)
                assert size == PINS[start, stop][0]
                window = np.ix_(keep, keep)
                for spin in ("singlet", "triplet"):
                    principal = full["h_" + spin][window]
                    fixed = np.linalg.eigvalsh(principal)
                    assert np.all(full[spin][:size] - ATOL_HA <= fixed)
                    assert np.all(fixed <= full[spin][-size:] + ATOL_HA)
                    if (start, stop) == (1, 7) and spin == "singlet":
                        assert np.max(abs(fixed - screened[spin])) > 1e-4
