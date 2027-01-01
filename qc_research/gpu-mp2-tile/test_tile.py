"""Independent dense UMP2 and exhaustive occupied-interval checks."""

import json
import unittest
from dataclasses import replace
from itertools import combinations, product
from math import fsum
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyscf import gto
from tile import plan, simulate


def dense(eri, coefficients, energies, occupied):
    """AO pair transform and unique unordered same-spin pairs."""
    n = len(eri)
    pairs = [np.kron(c[:, :o], c[:, o:]) for c, o in zip(coefficients, occupied, strict=True)]
    values = []
    for s, t in ((0, 0), (0, 1), (1, 1)):
        p, q = occupied[s], occupied[t]
        g = (pairs[s].T @ eri.reshape(n * n, n * n) @ pairs[t]).reshape(p, n - p, q, n - q)
        es, et = energies[s], energies[t]
        if s == t:
            value = fsum(
                (g[i, a, j, b] - g[i, b, j, a]) ** 2 / (es[i] + es[j] - es[p + a] - es[p + b])
                for i, j in combinations(range(p), 2)
                for a, b in combinations(range(n - p), 2)
            )
        else:
            value = fsum(
                g[i, a, j, b] ** 2 / (es[i] + et[j] - es[p + a] - et[q + b])
                for i, a, j, b in product(*map(range, g.shape))
            )
        values.append(value)
    aa, ab, bb = values
    return aa, ab, bb, ab, aa + bb, fsum(values)


# Derive ABI sizes independently from the fields in src/cuda/scf/mp2.cu.
CHANNELS = np.dtype([("os", "f8"), ("ss", "f8"), ("invalid", "u4")], align=True)
PACKET = np.dtype([("channels", CHANNELS), ("scalars", "f8", 4)], align=True)
FIXED = PACKET.itemsize + CHANNELS.itemsize + np.dtype("u4").itemsize


def reserve(terms):
    return 32 * ((terms + 31) // 32)


def exhaustive(n, occupied, reduction):
    """Enumerate feasible int32 shapes and actual intervals, without planner helpers."""
    a, b = occupied
    active = {}
    if 2 <= a <= n - 2:
        active["aa"] = (a, a)
    if 0 < a < n and 0 < b < n:
        active["ab"] = (a, b)
    if 2 <= b <= n - 2:
        active["bb"] = (b, b)
    if not active:
        return {0: (FIXED, 0, 0, 0, {})}
    choices = {}
    for width in range(1, max(p for p, _ in active.values()) + 1):
        if width * n**3 >= 2**31:
            continue
        first = 8 * width * n**3
        second = max(8 * width * (n - p) * n**2 for p, _ in active.values())
        intervals = {}
        scratch = 0
        for block, (p, q) in active.items():
            for start in range(0, p, width):
                stop = min(p, start + width)
                w = stop - start
                terms = w * (n - p) * q * (n - q)
                scratch = max(scratch, reduction(terms))
                slab = 8 * w * (n - p) * q * n
                intervals[block, start, stop] = (
                    (0, 8 * w * n**3),
                    (0, 8 * w * (n - p) * n**2),
                    (0, slab),
                    (slab, slab + 8 * terms),
                )
        choices[width] = (FIXED + first + second + scratch, first, second, scratch, intervals)
    return choices


def check_plan(actual, choices, budget, free):
    limit = min(budget, (4 * free + 4) // 5)
    width = max(w for w, row in choices.items() if row[0] <= limit)
    peak, first, second, scratch, intervals = choices[width]
    assert actual.width == width, "wrong feasible width"
    assert actual.peak_bytes == peak, "wrong scratch peak"
    assert (actual.first_bytes, actual.second_bytes, actual.reduction_bytes) == (first, second, scratch)
    assert actual.blocks == tuple(sorted({block for block, _, _ in intervals}))
    return intervals


def check_trace(result, intervals):
    keys = [(t.block, t.start, t.stop) for t in result.tiles]
    assert sorted(keys) == sorted(intervals), "occupied coverage mismatch"
    for key, t in zip(keys, result.tiles, strict=True):
        assert (t.first, t.second, t.slab, t.transformed) == intervals[key]
        assert t.slab[1] <= t.transformed[0]
        assert max(t.first[1], t.transformed[1]) <= result.plan.first_bytes
        assert t.second[1] <= result.plan.second_bytes
    assert result.live_ends == (
        max((one[1] for one, _, _, _ in intervals.values()), default=0),
        max((two[1] for _, two, _, _ in intervals.values()), default=0),
    )


class TestPlan(unittest.TestCase):
    def test_exact_budget_and_free_cap(self):
        assert (CHANNELS.itemsize, PACKET.itemsize, FIXED) == (24, 56, 84)
        for n, occ in ((7, (5, 4)), (7, (4, 5)), (32, (3, 2)), (9, (7, 2)), (3, (3, 1))):
            choices = exhaustive(n, occ, reserve)
            minimum = min(row[0] for row in choices.values())
            for peak, *_ in choices.values():
                free = (peak - 1) * 5 // 4 + 1
                limits = ((peak, 2 * peak), (peak - 1, 2 * peak), (2 * peak, free), (2 * peak, free - 1))
                for budget, available in limits:
                    with self.subTest(n=n, occ=occ, budget=budget, free=available):
                        if min(budget, (4 * available + 4) // 5) < minimum:
                            with np.testing.assert_raises_regex(MemoryError, "Insufficient"):
                                plan(n, occ, budget, available, reserve)
                        else:
                            actual = plan(n, occ, budget, available, reserve)
                            check_plan(actual, choices, budget, available)

    def test_tail_only_reserve(self):
        # At width 3 only the two-column ab tail has 48 terms.
        def tail(terms):
            return 1024 if terms == 48 else 8

        choices = exhaustive(7, (5, 4), tail)
        peak = choices[3][0]
        for budget in (peak, peak - 1):
            good = plan(7, (5, 4), budget, 2 * peak, tail)
            check_plan(good, choices, budget, 2 * peak)
            # Simulate missing the tail query, both at and just below the fit.
            bad = plan(7, (5, 4), budget, 2 * peak, lambda _: 8)
            reason = "wrong scratch peak" if budget == peak else "wrong feasible width"
            with np.testing.assert_raises_regex(AssertionError, reason):
                check_plan(bad, choices, budget, 2 * peak)

    def test_index_limits_without_allocation(self):
        for n in (1000, 1290):
            choices = exhaustive(n, (5, 4), reserve)
            check_plan(plan(n, (5, 4), 10**12, 10**12, reserve), choices, 10**12, 10**12)
        with np.testing.assert_raises_regex(OverflowError, "int32"):
            plan(1291, (3, 2), 10**12, 10**12, reserve)
        assert plan(1291, (0, 0), FIXED, 1000, reserve).peak_bytes == FIXED

    def test_invalid_counts_and_storage(self):
        for occ in ((-1, 2), (8, 1)):
            with np.testing.assert_raises_regex(ValueError, "counts"):
                plan(7, occ, 20000, 50000, reserve)
        with np.testing.assert_raises_regex(ValueError, "Negative reduction"):
            plan(7, (5, 4), 20000, 50000, lambda _: -1)


class TestSimulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pin = json.loads(Path(__file__).with_name("oracle.jsonl").read_text())
        mol = gto.M(**cls.pin["molecule"], verbose=0)
        cls.eri = mol.intor("int2e", aosym="s1")
        cls.c = np.array(cls.pin["coefficients"])
        cls.e = np.array(cls.pin["energies_ha"])
        cls.occ = tuple(cls.pin["occupied"])
        cls.choices = exhaustive(len(cls.eri), cls.occ, reserve)

    def test_single_opposite_spin_term(self):
        # Identity MOs, one (01|01) = 1/2, gaps -1 and -3 Ha.
        pair = np.array([[0.0, 1.0], [1.0, 0.0]])
        eri = 0.5 * np.multiply.outer(pair, pair)
        c = np.stack([np.eye(2)] * 2)
        energies = np.array([[-0.5, 0.5], [-1.0, 2.0]])
        result = simulate(eri, c, energies, (1, 1), 512, 1024, reserve)
        assert result.energies == (0, -0.0625, 0, -0.0625, 0, -0.0625)

    def test_water_cation_regression(self):
        assert (len(self.eri), *self.occ) == (7, 5, 4)
        reference = dense(self.eri, self.c, self.e, self.occ)
        pins = [self.pin[k] for k in ("os_ha", "ss_ha", "correlation_ha")]
        for width, (budget, *_) in self.choices.items():
            with self.subTest(width=width):
                result = simulate(self.eri, self.c, self.e, self.occ, budget, 50000, reserve)
                check_trace(result, check_plan(result.plan, self.choices, budget, 50000))
                np.testing.assert_allclose(result.energies, reference, atol=1e-11, rtol=0, equal_nan=False)
                np.testing.assert_allclose(result.energies[3:], pins, atol=1e-10, rtol=0, equal_nan=False)

    def test_dropped_rectangular_tail(self):
        budget = self.choices[3][0]
        good = simulate(self.eri, self.c, self.e, self.occ, budget, 50000, reserve)
        intervals = check_plan(good.plan, self.choices, budget, 50000)
        check_trace(good, intervals)
        for block, widths in (("aa", [3, 2]), ("ab", [3, 2]), ("bb", [3, 1])):
            assert [t.stop - t.start for t in good.tiles if t.block == block] == widths
        tail = next(t for t in good.tiles if t.block == "ab" and t.start == 3)
        assert abs(tail.energy) > 1e-10
        bad = replace(good, tiles=tuple(t for t in good.tiles if t is not tail))
        with np.testing.assert_raises_regex(AssertionError, "occupied coverage mismatch"):
            check_trace(bad, intervals)
        np.testing.assert_allclose(good.energies[3], self.pin["os_ha"], atol=1e-10, rtol=0)
        with np.testing.assert_raises_regex(AssertionError, "Not equal to tolerance"):
            np.testing.assert_allclose(bad.energies[3], self.pin["os_ha"], atol=1e-10, rtol=0)

    def test_spin_swap_and_inactive_blocks(self):
        for occ in ((4, 5), (4, 0), (0, 5), (1, 5), (6, 1), (1, 0), (7, 7), (5, 2)):
            with self.subTest(occupied=occ):
                choices = exhaustive(7, occ, reserve)
                budget = choices[min(max(choices), 3)][0]
                args = np.asfortranarray(self.eri), self.c[::-1], self.e[::-1], occ
                result = simulate(*args, budget, 50000, reserve)
                check_trace(result, check_plan(result.plan, choices, budget, 50000))
                np.testing.assert_allclose(result.energies, dense(*args), atol=1e-11, rtol=0, equal_nan=False)
                if not result.tiles:
                    assert result.energies == (0.0,) * 6

    def test_rejection_before_allocation(self):
        budget = self.choices[1][0] - 1
        with (
            patch("tile.np.empty", side_effect=AssertionError("allocated")),
            np.testing.assert_raises_regex(MemoryError, "Insufficient"),
        ):
            simulate(self.eri, self.c, self.e, self.occ, budget, 50000, reserve)

    def test_invalid_physics(self):
        for invalid, message in ((np.nan, "finite"), (np.inf, "finite"), (0.0, "negative")):
            with np.testing.assert_raises_regex(ValueError, message):
                simulate(self.eri, self.c, np.full_like(self.e, invalid), self.occ, 20000, 50000, reserve)
        with np.testing.assert_raises(FloatingPointError):
            simulate(self.eri * 1e200, self.c, self.e, self.occ, 20000, 50000, reserve)
