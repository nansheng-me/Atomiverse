"""Regression against the independent plane-wave pin and time reversal."""

import json
import subprocess
import sys
import unittest
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from itertools import product
from math import pi, sin
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_equal, assert_raises_regex
from sampler import twist_average

ATOL = 1e-12
SEEDS = ((1 / 8, 1 / 4), (3 / 8, 3 / 8))


def check_occupations(sample, labels, *, shape=(4, 3), electrons=8):
    expected = np.zeros(shape)
    for i, j in labels:
        expected[i, j] = 2
    assert_equal(np.argwhere(sample.occupations > 1), sorted(labels))
    assert_allclose(sample.occupations, expected, rtol=0, atol=ATOL)
    assert_allclose(sample.occupations.sum(), electrons, rtol=0, atol=ATOL)


class TwistAverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = Path(__file__).with_name("pin.py")
        cls.reference = json.loads(subprocess.check_output([sys.executable, "-B", str(pin)]))
        cls.samples, cls.mean = twist_average()

    def test_closed_shell_against_pin(self):
        twists = [(1 / 8, 1 / 4), (-1 / 8, -1 / 4), (3 / 8, 3 / 8), (-3 / 8, -3 / 8)]
        assert_equal([s.twist for s in self.samples], twists)
        for sample, row in zip(self.samples, self.reference["samples"], strict=True):
            with self.subTest(twist=sample.twist):
                assert_equal(sample.twist, tuple(row["twist"]))
                assert_equal(sample.weight, 0.25)
                assert_equal(sample.weight, row["weight"])
                assert_allclose(sample.energy, row["energy"], rtol=0, atol=ATOL)
                assert_allclose(sample.gap, row["gap"], rtol=0, atol=ATOL)
                check_occupations(sample, row["occupied"])
        assert_allclose(self.mean, self.reference["mean"], rtol=0, atol=ATOL)
        assert_allclose(self.mean, 13.468843769235585, rtol=0, atol=ATOL)

    def test_time_reversal(self):
        by_twist = {s.twist: s for s in self.samples}
        for x, y in SEEDS:
            positive = by_twist[x, y]
            negative = by_twist[-x, -y]
            assert_allclose(negative.energy, positive.energy, rtol=0, atol=ATOL)
            for i, j in np.ndindex(4, 3):
                assert_allclose(negative.occupations[-i % 4, -j % 3], positive.occupations[i, j], rtol=0, atol=ATOL)

    def test_copied_occupations_fail_even_with_equal_energy(self):
        positive, negative = self.samples[:2]
        copied = negative._replace(occupations=positive.occupations.copy())
        assert_allclose(copied.energy, positive.energy, rtol=0, atol=ATOL)
        with np.testing.assert_raises(AssertionError):
            check_occupations(copied, self.reference["samples"][1]["occupied"])

    def test_open_shell_rejected_even_after_a_gapped_seed(self):
        with assert_raises_regex(ValueError, "unresolved shell gap"):
            twist_average(seeds=(SEEDS[0], (0, 0)))

    def test_invalid_particle_counts(self):
        for count in (-2, 0, 7, 24, 26):
            with self.subTest(count=count), assert_raises_regex(ValueError, "electron count"):
                twist_average(electrons=count)

    def test_invalid_grid_and_seeds(self):
        with assert_raises_regex(ValueError, "dimensions"):
            twist_average(shape=(0, 3))
        for seeds in ([], [(0,)], [b"ab"], [(0, np.nan)], [(1j, 0)]):
            with self.subTest(seeds=seeds), assert_raises_regex(ValueError, "seed|finite real"):
                twist_average(seeds=seeds)

    def test_temporal_twists_are_not_integer_turns(self):
        for value in (np.datetime64("2027-01-01", "ns"), np.timedelta64(1, "ns")):
            array = np.array([[value, value]])
            for seeds in ([(value, 0)], array, [array[0]]):
                with self.subTest(seeds=seeds), assert_raises_regex(ValueError, "finite real"):
                    twist_average((4, 3), 2, seeds)

    def test_twist_scalar_types(self):
        for value in (True, np.bool_(False), Fraction(1, 8)):
            with self.subTest(value=value), assert_raises_regex(ValueError, "finite real"):
                twist_average(seeds=[(value, 0.25)])
        samples, _ = twist_average(seeds=[(np.float32(0.125), 0.25)])
        assert_equal([s.twist for s in samples], [s.twist for s in self.samples[:2]])

    def test_masked_twist_component_rejected(self):
        seeds = np.ma.array([SEEDS[0]], mask=[[True, False]])
        for missing in (seeds, [seeds[0]], [tuple(seeds[0])]):
            with (
                self.subTest(seeds=missing),
                assert_raises_regex(ValueError, "^twist components must be finite real numbers$"),
            ):
                twist_average(seeds=missing)

    def test_indexed_rows_preserve_masks(self):
        # The indexing protocol works without registering with collections.abc.Sequence.
        class Rows:
            def __init__(self, rows):
                self.rows = rows

            def __len__(self):
                return len(self.rows)

            def __getitem__(self, i):
                return self.rows[i]

        seeds = np.ma.array(SEEDS, mask=False)
        samples, mean = twist_average(seeds=Rows(seeds))
        assert_equal([s.twist for s in samples], [s.twist for s in self.samples])
        assert_allclose(mean, self.reference["mean"], rtol=0, atol=ATOL)

        seeds.mask[1, 0] = True
        for hidden in (1 / 8, 3 / 8):
            seeds.data[1, 0] = hidden
            with (
                self.subTest(hidden=hidden),
                assert_raises_regex(ValueError, "^twist components must be finite real numbers$"),
            ):
                twist_average(seeds=Rows(seeds))

    def test_whole_link_turns_preserve_mode_labels(self):
        shifted = (4 * 2**40 + 1 / 8, 1 / 4)
        samples, _ = twist_average(seeds=[shifted])
        assert_equal(samples[0].twist, shifted)
        for sample, row in zip(samples, self.reference["samples"][:2], strict=True):
            assert_allclose(sample.energy, row["energy"], rtol=0, atol=ATOL)
            check_occupations(sample, row["occupied"])

    def test_integer_turns_survive_mixed_seed_types_and_signs(self):
        x = 2**53 + 1
        for seeds in ([(x, 0)], [(x, 0.0)], [(np.uint64(x), 0)], np.ma.array([[x, 0]], mask=False)):
            with self.subTest(seeds=seeds):
                samples, _ = twist_average((4, 3), 2, seeds)
                # The minimum has n_x + alpha_x divisible by four.
                for sample, signed, mode in zip(samples, (x, -x), (3, 1), strict=True):
                    assert sample.twist == (signed, 0)
                    check_occupations(sample, [(mode, 0)], electrons=2)

    def test_resolved_shell_near_half_turn(self):
        a = 0.5 - 5e-11
        # Difference of the two lowest cosine levels, evaluated without cancellation.
        gap = 4 * np.sin(np.pi / 6) * np.sin(np.pi * (0.5 - a) / 3)
        assert gap > 1e-10
        samples, _ = twist_average((6, 3), 2, [(a, 0)])
        for sample in samples:
            assert sample.gap > 1e-10
            assert_allclose(sample.gap, gap, rtol=0, atol=ATOL)
            check_occupations(sample, [(0, 0)], shape=(6, 3), electrons=2)

    def test_equivalent_twists_straddle_shell_cutoff(self):
        # Reflection exchanges the two lowest x modes, 0 and L-1.
        for length, a in ((14, 0.499999999749667), (14, 0.4999999997496679), (2, 0.5000000000079579)):
            shape = (length, 3)
            gap = 4 * sin(pi / length) * sin(2 * pi * abs(0.5 - a) / length)
            for x in (a, 1 - a):
                with self.subTest(length=length, x=x):
                    if gap <= 1e-10:
                        with assert_raises_regex(ValueError, "unresolved shell gap"):
                            twist_average(shape, 2, [(x, 0)])
                    else:
                        samples, _ = twist_average(shape, 2, [(x, 0)])
                        for sample in samples:
                            assert_allclose(sample.gap, gap, rtol=0, atol=1e-24)
                            mode = -round(sample.twist[0]) % length
                            check_occupations(sample, [(mode, 0)], shape=shape, electrons=2)

    def test_cross_axis_cancellation_at_shell_cutoff(self):
        # On 2×2 the middle levels differ by 4(cos(πa) - cos(πb)).
        # Factor that difference so the analytic check retains the small gap.
        for a, b in ((0, 2.2507907901723754e-06), (0.1841740500381713, 0.18417405005272322)):
            gap = 8 * sin(pi * (b + a) / 2) * sin(pi * (b - a) / 2)
            with self.subTest(a=a, b=b):
                if gap <= 1e-10:
                    with assert_raises_regex(ValueError, "unresolved shell gap"):
                        twist_average((2, 2), 4, [(a, b)])
                else:
                    samples, _ = twist_average((2, 2), 4, [(a, b)])
                    assert_equal([s.twist for s in samples], [(a, b), (-a, -b)])
                    for sample in samples:
                        assert_allclose(sample.gap, gap, rtol=0, atol=1e-24)
                        check_occupations(sample, [(0, 0), (0, 1)], shape=(2, 2), electrons=4)

    def test_shell_decision_precedes_rounding_to_float(self):
        # In the factored gap above both sine arguments are below 4e-6.
        # Using x - x³/6 bounds the gap to within 1e-33. These gaps differ
        # from 1e-10 by +1.66e-27 and -3.74e-28, yet both round to 1e-10.
        b = 2.250790790397455e-06
        samples, _ = twist_average((2, 2), 4, [(5.1e-14, b)])
        assert_equal([s.gap for s in samples], [1e-10, 1e-10])
        with assert_raises_regex(ValueError, "unresolved shell gap"):
            twist_average((2, 2), 4, [(5.2e-14, b)])

    def test_binary64_twists_straddle_cutoff_beyond_forty_digits(self):
        # For these 2×2 middle levels both sine arguments are below 4e-6.
        # The degree-five sine remainder is at most |x|**7 / 7!, giving
        # less than 3e-46 absolute error in the factored gap.
        for a, b in ((5.181750777237698e-14, 2.250790790397455e-6), (8.06104337253867e-14, 2.2507907903974558e-6)):
            with self.subTest(a=a, b=b), localcontext(Context(prec=60)):
                half_pi = Decimal("1.57079632679489661923132169163975144209858469968755")
                gap = Decimal(8)
                for delta in (Decimal(b) + Decimal(a), Decimal(b) - Decimal(a)):
                    x = half_pi * delta
                    gap *= x - x**3 / 6 + x**5 / 120
                margin = gap - Decimal("1e-10")
                assert Decimal("1e-41") < abs(margin) < Decimal("2e-41")
                if margin > 0:
                    samples, _ = twist_average((2, 2), 4, [(a, b)])
                    assert_equal([s.gap for s in samples], [1e-10, 1e-10])
                else:
                    with assert_raises_regex(ValueError, "unresolved shell gap"):
                        twist_average((2, 2), 4, [(a, b)])

    def test_nearly_tied_frontier_modes_under_axis_swap(self):
        # Exciting x, y or both costs dx, dy or dx + dy. The first and
        # third gaps are both min(dx, dy), even if the FFT ties dx and dy.
        a = 0.4999999998446482
        for b in (0.49999999984464855, 0.4999999998446481):
            gap = min(4 * sin(pi / 11) * sin(2 * pi * (0.5 - x) / 11) for x in (a, b))
            for seed, electrons in product(((a, b), (b, a)), (2, 6)):
                with self.subTest(seed=seed, electrons=electrons):
                    if gap <= 1e-10:
                        with assert_raises_regex(ValueError, "unresolved shell gap"):
                            twist_average((11, 11), electrons, [seed])
                    else:
                        samples, _ = twist_average((11, 11), electrons, [seed])
                        for sample in samples:
                            assert_allclose(sample.gap, gap, rtol=0, atol=1e-24)

    def test_two_site_axis_counts_both_links(self):
        # At k=(π/4,0), the next mode has k=(5π/4,0), below either y excitation.
        samples, mean = twist_average((2, 3), 2, [(1 / 4, 0)])
        assert_equal(len(samples), 2)
        for sample in samples:
            assert_equal(sample.weight, 0.5)
            assert_allclose(sample.gap, 2 * np.sqrt(2), rtol=0, atol=ATOL)
        assert_allclose(mean, 4 - 2 * np.sqrt(2), rtol=0, atol=ATOL)
