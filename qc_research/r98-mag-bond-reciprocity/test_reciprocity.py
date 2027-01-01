"""Checks against endpoint alignment and independent Cartesian energy probes."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pin
from numpy.testing import assert_allclose, assert_equal, assert_raises, assert_raises_regex
from reciprocity import ExchangeBonds


class TestExchangeBonds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = Path(__file__).with_name("pin.py")
        cls.pin = json.loads(subprocess.check_output([sys.executable, "-B", str(script)]))
        cls.forward = np.array(cls.pin["forward"])
        cls.reverse = np.array(cls.pin["reverse"])
        cls.first, cls.swapped = cls.pin["pairs"]["swapped"]

    def test_geometry_in_both_orders(self):
        assert_equal(
            self.pin["relations"],
            {
                "translated": "same",
                "swapped": "reverse",
                "swapped_labels": "distinct",
                "other_image": "distinct",
                "same_site": "reverse",
            },
        )
        for name, (a, b) in self.pin["pairs"].items():
            relation = self.pin["relations"][name]
            second = self.forward if relation == "same" else self.reverse
            records = [(*a, self.forward), (*b, second)]
            for order in (records, records[::-1]):
                with self.subTest(name=name, first=order[0][:2]):
                    if relation != "distinct":
                        direction = "same-direction" if relation == "same" else "reverse"
                        with assert_raises_regex(ValueError, f"^{direction} duplicate at records 0 and 1$"):
                            ExchangeBonds(order)
                    bonds = ExchangeBonds(order if relation == "distinct" else order[:1])
                    assert_allclose(bonds.tensor(*a), self.forward, atol=1e-12, rtol=0)
                    assert_allclose(bonds.tensor(*b), second, atol=1e-12, rtol=0)

    def test_mixed_integer_cell_shifts_do_not_wrap(self):
        first = ((1, (0, 0, 0)), (2, (np.uint8(1), 0, 0)))
        # Site 2 needs a shift of -1. Site 1 needs either -1 or 255.
        for x, expected in ((1, "reverse"), (-255, "distinct")):
            second = ((2, (2, 0, 0)), (1, (x, 0, 0)))
            with self.subTest(x=x):
                assert_equal(pin.relation(first, second), expected)
                records = [(*first, self.forward), (*second, self.reverse)]
                if expected == "reverse":
                    with assert_raises_regex(ValueError, "^reverse duplicate at records 0 and 1$"):
                        ExchangeBonds(records)
                else:
                    assert_equal(ExchangeBonds(records).tensor(*second), self.reverse)

    def test_exchanged_spin_energy_and_dm_sign(self):
        dm = np.array(self.pin["dm"])
        u = np.array([2, -1, 2]) / 3
        v = np.array([0, 3, 4]) / 5
        reference = u @ self.pin["symmetric"] @ v + dm @ np.cross(u, v)
        assert_equal(self.pin["residual"], 0)
        assert_equal(self.pin["wrong_sign_residual"], 2.5)
        for record in ((*self.first, self.forward), (*self.swapped, self.reverse)):
            bonds = ExchangeBonds([record])
            assert_allclose(bonds.dm(*self.first), dm, atol=1e-12, rtol=0)
            assert_allclose(bonds.dm(*self.swapped), -dm, atol=1e-12, rtol=0)
            assert_allclose(u @ bonds.tensor(*self.first) @ v, reference, atol=1e-12, rtol=0)
            assert_allclose(v @ bonds.tensor(*self.swapped) @ u, reference, atol=1e-12, rtol=0)

    def test_reverse_with_unchanged_dm_fails_in_both_orders(self):
        records = [(*self.first, self.forward), (*self.swapped, self.forward)]
        for order in (records, records[::-1]):
            with assert_raises_regex(ValueError, "^reverse reciprocity failure at records 0 and 1$"):
                ExchangeBonds(order)

    def test_unit_exchange_difference_above_float64_precision(self):
        # The ordered xy and yx spin energies differ by one, so Dz is exactly 1/2.
        n = 2**53
        tensor = [[0, n + 1, 0], [n, 0, 0], [0, 0, 0]]
        for block in (tensor, [[0.0, n + 1, 0], *tensor[1:]], np.array(tensor, dtype=np.uint64)):
            with self.subTest(block=block):
                forward = (*self.first, block)
                if np.finfo(np.longdouble).nmant < 53:
                    with assert_raises_regex(ValueError, "loses precision"):
                        ExchangeBonds([forward])
                    continue
                bonds = ExchangeBonds([forward])
                assert_equal(int(bonds.tensor(*self.first)[0, 1]), n + 1)
                assert_equal(bonds.dm(*self.first), [0, 0, 0.5])
                assert_equal(bonds.dm(*self.swapped), [0, 0, -0.5])
                with assert_raises_regex(ValueError, "^reverse reciprocity failure at records 0 and 1$"):
                    ExchangeBonds([forward, (*self.swapped, block)])

    def test_each_entry_uses_absolute_tolerance_before_duplicate_check(self):
        for entry in np.ndindex(3, 3):
            for delta, problem in ((5e-13, "duplicate"), (2e-12, "reciprocity failure")):
                with self.subTest(entry=entry, delta=delta):
                    reverse = self.reverse.copy()
                    reverse[entry] += delta
                    records = [(*self.first, self.forward), (*self.swapped, reverse)]
                    with assert_raises_regex(ValueError, f"^reverse {problem} at records 0 and 1$"):
                        ExchangeBonds(records)

    def test_reverse_residual_at_longdouble_boundary(self):
        forward = np.zeros((3, 3), dtype=np.longdouble)
        reverse = forward.copy()
        limit = np.longdouble("1e-12")
        for delta, problem in (
            (np.nextafter(limit, 0), "duplicate"),
            (limit, "duplicate"),
            (np.nextafter(limit, np.inf), "reciprocity failure"),
        ):
            reverse[0, 1] = delta
            message = f"^reverse {problem} at records 0 and 1$"
            with self.subTest(delta=delta), assert_raises_regex(ValueError, message):
                ExchangeBonds([(*self.first, forward), (*self.swapped, reverse)])

    def test_same_direction_mismatch_reports_original_indices(self):
        _, translated = self.pin["pairs"]["translated"]
        _, distinct = self.pin["pairs"]["other_image"]
        with assert_raises_regex(ValueError, "^same-direction tensor mismatch at records 0 and 2$"):
            ExchangeBonds([(*self.first, self.forward), (*distinct, self.forward), (*translated, self.reverse)])

    def test_cell_difference_exceeds_signed_int64(self):
        lo, hi = np.int64(-(2**63)), np.int64(2**63 - 1)
        bonds = ExchangeBonds([((1, (lo, 0, 0)), (1, (hi, 0, 0)), self.forward)])
        origin = (1, (0, 0, 0))
        assert_allclose(bonds.tensor(origin, (1, (2**64 - 1, 0, 0))), self.forward, atol=1e-12, rtol=0)
        with assert_raises(KeyError):
            bonds.tensor(origin, (1, (-1, 0, 0)))

    def test_input_and_query_do_not_alias_storage(self):
        block = self.forward.copy()
        bonds = ExchangeBonds([(*self.first, block)])
        block.fill(0)
        bonds.tensor(*self.swapped).fill(0)
        assert_allclose(bonds.tensor(*self.first), self.forward, atol=1e-12, rtol=0)

    def test_invalid_cells_and_onsite(self):
        start, end = self.first
        for cell in [(0, 0), (0, 0, 0, 0), (0, 1.0, 2), (0, False, 2), None]:
            with self.subTest(cell=cell), assert_raises_regex(ValueError, "integer cell"):
                ExchangeBonds([(start, (7, cell), self.forward)])
        with assert_raises_regex(ValueError, "onsite"):
            ExchangeBonds([(end, end, self.forward)])

    def test_masked_endpoint_rejected_before_indexing(self):
        (site, cell), end = self.first
        record = (*self.first, self.forward)
        bonds = ExchangeBonds([record])
        present = (np.ma.array(site, mask=False), np.ma.array(cell, mask=False))
        assert_equal(bonds.tensor(present, end), self.forward)
        for i in range(4):
            values = [site, *cell]
            values[i] = np.ma.array(values[i], mask=True)
            missing = (values[0], values[1:])
            with self.subTest(index=i):
                with assert_raises_regex(ValueError, "masked"):
                    ExchangeBonds([(missing, end, self.forward)])
                with assert_raises_regex(ValueError, "masked"):
                    ExchangeBonds([record, (end, missing, self.reverse)])
                with assert_raises_regex(ValueError, "masked"):
                    bonds.tensor(missing, end)
                with assert_raises_regex(ValueError, "masked"):
                    bonds.dm(end, missing)

    def test_masked_exchange_rejected_before_storage_or_comparison(self):
        block = np.ma.array(self.forward, mask=False, copy=True)
        assert_equal(ExchangeBonds([(*self.first, block)]).tensor(*self.first), self.forward)
        for hidden in (self.forward[0, 1], 12):
            block[0, 1] = hidden
            block[0, 1] = np.ma.masked
            for tensor in (block, list(block)):
                record = (*self.first, tensor)
                with self.subTest(hidden=hidden, container=type(tensor)):
                    with assert_raises_regex(ValueError, "masked"):
                        ExchangeBonds([record])
                    with assert_raises_regex(ValueError, "masked"):
                        ExchangeBonds([(*self.swapped, self.reverse), record])

    def test_nested_masked_scalar_rejected_before_storage_or_comparison(self):
        for hidden in (0, 12):
            tensor = np.zeros((3, 3)).tolist()
            tensor[0][1] = np.ma.array(hidden, mask=True)
            record = (*self.first, tensor)
            for prior in ([], [(*self.swapped, np.zeros((3, 3)))]):
                with self.subTest(hidden=hidden, paired=bool(prior)), assert_raises_regex(ValueError, "masked"):
                    ExchangeBonds([*prior, record])

    def test_invalid_tensors_rejected_before_comparison(self):
        for block in (
            np.eye(2),
            np.zeros(9),
            self.reverse + 1j,
            self.reverse.astype(str),
            np.full((3, 3), np.inf),
            np.full((3, 3), np.nan),
        ):
            with self.subTest(block=block), assert_raises_regex(ValueError, "real 3x3|finite"):
                ExchangeBonds([(*self.first, self.forward), (*self.swapped, block)])
