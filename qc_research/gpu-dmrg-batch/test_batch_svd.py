"""Check packing, sector ownership and untruncated direct-sum reconstruction."""

import json
import unittest
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
from batch_svd import pack
from pin import reference
from scipy.linalg import block_diag

PIN = json.loads(Path(__file__).with_name("pin.json").read_text())
BLOCKS = PIN["blocks"]


def check_close(actual, expected, message):
    assert actual.shape == np.shape(expected), message
    assert np.isfinite(actual).all(), message
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, err_msg=message)


def check_layout(batch):
    assert batch.ids == tuple(PIN["ids"])
    assert batch.shapes == tuple(map(tuple, PIN["shapes"]))
    assert np.asarray(batch.shapes).dtype.kind in "iu"
    for key in ("order", "inverse", "offsets", "rows", "columns", "bonds"):
        indices = getattr(batch, key)
        assert np.asarray(indices).dtype.kind in "iu", key
        assert indices == tuple(PIN[key]), f"{key} boundary or index mismatch"
    assert batch.values.dtype == np.float64
    assert batch.values.flags.c_contiguous
    np.testing.assert_array_equal(batch.values, PIN["values"])
    assert batch.offsets[0] == 0
    assert batch.offsets[-1] == batch.values.size
    for p, i in enumerate(batch.order):
        assert batch.inverse[i] == p
        m, n = batch.shapes[i]
        assert batch.offsets[p + 1] - batch.offsets[p] == m * n


def check_factors(batch, factors):
    """Place each thin factor at the actual logical offsets, including null slots."""
    u_all = np.zeros((batch.rows[-1], batch.bonds[-1]))
    s_all = np.zeros(batch.bonds[-1])
    vh_all = np.zeros((batch.bonds[-1], batch.columns[-1]))
    for i, (label, (u, s, vh)) in enumerate(zip(batch.ids, factors, strict=True)):
        block = np.asarray(BLOCKS[label])
        m, n = block.shape
        k = min(m, n)
        assert (u.shape, s.shape, vh.shape) == ((m, k), (k,), (k, n))
        assert all(np.isfinite(a).all() for a in (u, s, vh))
        check_close((u * s) @ vh, block, f"sector {label} reconstruction")
        check_close(s, PIN["spectra"][label], f"sector {label} singular values")
        assert np.all(s >= 0) and np.all(np.diff(s) <= 0)
        check_close(u.T @ u, np.eye(k), f"sector {label} left basis")
        check_close(vh @ vh.T, np.eye(k), f"sector {label} right basis")
        bond = slice(batch.bonds[i], batch.bonds[i + 1])
        u_all[batch.rows[i] : batch.rows[i + 1], bond] = u
        s_all[bond] = s
        vh_all[bond, batch.columns[i] : batch.columns[i + 1]] = vh
    expected = block_diag(*(BLOCKS[label] for label in batch.ids))
    check_close((u_all * s_all) @ vh_all, expected, "direct sum")


class TestBatchSVD(unittest.TestCase):
    def test_independent_pin(self):
        live = reference()
        assert PIN["atol"] == 1e-12 and PIN["rtol"] == 0
        for key in PIN.keys() - {"versions", "spectra"}:
            assert live[key] == PIN[key], key
        for label in PIN["ids"]:
            check_close(np.asarray(live["spectra"][label]), PIN["spectra"][label], label)

    def test_packed_views_survive_input_changes(self):
        matrices = {key: np.asarray(block, dtype=float).T.copy().T for key, block in BLOCKS.items()}
        assert not matrices["left"].flags.c_contiguous
        batch = pack(matrices.items())
        for a in matrices.values():
            a.fill(0)
        check_layout(batch)
        calls = []

        def inspect_stack(stack, *, full_matrices):
            assert not full_matrices
            assert np.shares_memory(stack, batch.values)
            assert memoryview(stack).readonly
            calls.append(stack.shape)
            return np.linalg.svd(stack, full_matrices=full_matrices)

        check_factors(batch, batch.svd(solver=inspect_stack))
        assert calls == [(2, 3, 2), (1, 2, 3), (1, 1, 1), (1, 2, 2)]

    def test_generator_reuses_storage(self):
        def sectors():
            buf = np.empty((2, 2))
            for label, width in ((1, 1), (2, 2), (3, 1)):
                buf.fill(label)
                yield label, buf[:, :width]

        batch = pack(sectors())
        assert batch.ids == (1, 2, 3)
        assert batch.order == (0, 2, 1)
        assert batch.offsets == (0, 2, 4, 8)
        np.testing.assert_array_equal(batch.values, [1, 1, 3, 3, 2, 2, 2, 2])
        expected = ([[1], [1]], [[2, 2], [2, 2]], [[3], [3]])
        for (u, s, vh), block in zip(batch.svd(), expected, strict=True):
            check_close((u * s) @ vh, block, "reused sector storage")

    def test_solver_reuses_workspace(self):
        left, spectrum, right = np.empty(2), np.empty((1, 1)), np.empty(2)

        def reuse(stack, *, full_matrices):
            u, s, vh = np.linalg.svd(stack, full_matrices=full_matrices)
            left[: u.size] = u.ravel()
            spectrum[:] = s
            right[: vh.size] = vh.ravel()
            return left[: u.size].reshape(u.shape), spectrum, right[: vh.size].reshape(vh.shape)

        sectors = [("tall", [[3], [4]]), ("wide", [[0, 2]])]
        factors = pack(sectors).svd(solver=reuse)
        # The only singular value of a row or column is its Euclidean norm.
        for (label, matrix), (u, s, vh), norm in zip(sectors, factors, (5, 2), strict=True):
            check_close(s, [norm], f"{label} spectrum")
            check_close((u * s) @ vh, matrix, f"{label} reconstruction")

    def test_finite_row_overflows_spectrum(self):
        batch = pack([("small", [[3, 4]]), ("tall", [[1], [0]]), ("large", [[1.4e308, 1.4e308]])])
        with np.testing.assert_raises_regex(ValueError, "nonfinite s for sector 'large'"):
            batch.svd()

    def test_masked_overflow_in_solver_spectrum(self):
        def mask_overflow(stack, *, full_matrices):
            u, s, vh = np.linalg.svd(stack, full_matrices=full_matrices)
            return u, np.ma.masked_invalid(s), vh

        batch = pack([("large", [[1.4e308, 1.4e308]]), ("small", [[3, 4]])])
        with np.testing.assert_raises_regex(ValueError, "nonfinite s for sector 'large'"):
            batch.svd(solver=mask_overflow)

    def test_nonfinite_solver_basis(self):
        def invalid_basis(stack, *, full_matrices):
            u, s, vh = np.linalg.svd(stack, full_matrices=full_matrices)
            u[-1, 0, 0] = np.nan
            return u, s, vh

        with np.testing.assert_raises_regex(ValueError, "nonfinite U for sector 'right'"):
            pack(BLOCKS.items()).svd(solver=invalid_basis)

    def test_direct_sum_regression(self):
        batch = pack(BLOCKS.items())
        check_layout(batch)
        check_factors(batch, batch.svd())

    def test_input_permutation(self):
        ids = ("wide", "right", "pair", "scalar", "left")
        batch = pack((label, BLOCKS[label]) for label in ids)
        assert batch.ids == ids
        assert batch.order == (0, 1, 4, 2, 3)
        assert batch.inverse == (0, 1, 3, 4, 2)
        check_factors(batch, batch.svd())

    def test_single_sector(self):
        batch = pack([("wide", BLOCKS["wide"])])
        assert batch.offsets == (0, 6) and batch.bonds == (0, 2)
        check_factors(batch, batch.svd())

    def test_sector_mask(self):
        for masked in (True, False):
            matrix = np.ma.array([[5, 12]], mask=[[False, masked]])
            scalar = np.ma.array(12, mask=masked)
            for block in (matrix, [matrix[0]], deque([matrix[0]]), [[5, scalar]]):
                with self.subTest(masked=masked, block=block):
                    if masked:
                        with np.testing.assert_raises_regex(ValueError, "sector 'q'.*masked"):
                            pack([("q", block)])
                    else:
                        batch = pack([("q", block)])
                        np.testing.assert_array_equal(batch.values, [5, 12])
                        check_close(batch.svd()[0][1], [13], "unmasked row norm")

    def test_indexable_sector_mask(self):
        # Python's indexing protocol does not require registration with Sequence.
        class Indexed:
            def __init__(self, items):
                self.items = items

            def __len__(self):
                return len(self.items)

            def __getitem__(self, index):
                return self.items[index]

        for hidden, norm in ((0, 5), (12, 13)):
            for masked in (True, False):
                row = np.ma.array([5, hidden], mask=[False, masked])
                scalar = np.ma.array(hidden, mask=masked)
                for block in (Indexed([row]), [Indexed([5, scalar])]):
                    with self.subTest(hidden=hidden, masked=masked, block=block):
                        if masked:
                            with np.testing.assert_raises_regex(ValueError, "sector 'q'.*masked"):
                                pack([("q", block)])
                        else:
                            batch = pack([("q", block)])
                            np.testing.assert_array_equal(batch.values, [5, hidden])
                            check_close(batch.svd()[0][1], [norm], "indexed row norm")

    def test_reused_row_storage(self):
        class ArrayRow:
            def __init__(self, buffer):
                self.buffer = buffer

            def __setitem__(self, index, value):
                self.buffer[index] = value

            def __array__(self, dtype=None, copy=None):
                return np.asanyarray(self.buffer, dtype=dtype, copy=copy)

        class Rows:
            def __init__(self, matrix, row):
                self.matrix = matrix
                self.row = row

            def __len__(self):
                return len(self.matrix)

            def __getitem__(self, index):
                self.row[:] = self.matrix[index]
                return self.row

        matrix = np.diag([3.0, 4.0])
        for row in (np.empty(2), memoryview(np.empty(2)), np.ma.empty(2), ArrayRow(np.empty(2))):
            with self.subTest(storage=type(row)):
                batch = pack([("q", Rows(matrix, row))])
                np.testing.assert_array_equal(batch.values, [3, 0, 0, 4])
                check_close(batch.svd()[0][1], [4, 3], "diagonal spectrum")

        masked = np.ma.array(matrix, mask=[[True, False], [False, False]])
        for row in (np.ma.empty(2), ArrayRow(np.ma.empty(2))):
            with self.subTest(storage=type(row)), np.testing.assert_raises_regex(ValueError, "sector 'q'.*masked"):
                pack([("q", Rows(masked, row))])

    def test_invalid_inputs(self):
        with np.testing.assert_raises_regex(ValueError, "at least one"):
            pack([])
        with np.testing.assert_raises_regex(ValueError, "duplicate"):
            pack([(7, [[1]]), (7, [[2]])])
        for bad in ([], [[]], np.empty((0, 2)), [1], 3, [[[2]]], [[1j]], [["1"]], [[np.nan]], [[np.inf]]):
            with self.subTest(matrix=bad), np.testing.assert_raises_regex(ValueError, "real numeric|finite"):
                pack([(1, bad)])

    def test_incomplete_stack(self):
        def drop_last(stack, *, full_matrices):
            return np.linalg.svd(stack[:-1], full_matrices=full_matrices)

        with np.testing.assert_raises_regex(ValueError, "one factorization per sector"):
            pack(BLOCKS.items()).svd(solver=drop_last)

    def test_full_basis_solver(self):
        def full_basis(stack, *, full_matrices):
            assert not full_matrices
            return np.linalg.svd(stack, full_matrices=True)

        for shape, factor in [((2, 1), "U"), ((1, 2), "Vh")]:
            with self.subTest(shape=shape), np.testing.assert_raises_regex(ValueError, rf"{factor} shape \(1, 2, 2\)"):
                pack([(1, np.ones(shape))]).svd(solver=full_basis)

    def test_wrong_spectrum_width(self):
        def short_spectrum(stack, *, full_matrices):
            u, s, vh = np.linalg.svd(stack, full_matrices=full_matrices)
            return u, s[:, :-1], vh

        with np.testing.assert_raises_regex(ValueError, r"s shape \(1, 1\)"):
            pack([(1, np.eye(2))]).svd(solver=short_spectrum)

    def test_swapped_sector_control(self):
        batch = pack(BLOCKS.items())
        factors = batch.svd()
        check_factors(batch, factors)
        swapped = list(factors)
        swapped[0], swapped[2] = swapped[2], swapped[0]
        with np.testing.assert_raises_regex(AssertionError, "sector left reconstruction"):
            check_factors(batch, swapped)

    def test_shifted_boundary_control(self):
        batch = pack(BLOCKS.items())
        check_layout(batch)
        bonds = list(batch.bonds)
        bonds[2] += 1
        with np.testing.assert_raises_regex(AssertionError, "bonds boundary"):
            check_layout(replace(batch, bonds=tuple(bonds)))
