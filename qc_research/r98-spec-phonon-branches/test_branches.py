"""Independent harmonic model and CPU branch transport checks."""

import unittest

import numpy as np
from branches import track
from numpy.testing import assert_allclose, assert_raises_regex
from pin import reference
from scipy.linalg import eigh, orthogonal_procrustes

MASSES = np.array([1, 4, 9])
S = np.sqrt(MASSES)[:, None]
K0 = np.array([[56, -40, 30], [-40, 224, -60], [30, -60, 369]])
K1 = np.array([[-7, -4, 3], [-4, 44, 48], [3, 48, -36]])
ROTATION = np.array([[0.6, -0.8], [0.8, 0.6]])
GRIDS = (np.linspace(-1, 1, 5), np.linspace(-1, 1, 9))
TOL = 1e-12


def matrices(grid):
    return (K0 + grid[:, None, None] * K1) / 9


def solve(grid):
    values, modes = np.linalg.eigh(matrices(grid) / S / S.T)
    return values, modes / S


def check_eigenpairs(grid, values, columns):
    weighted = S * columns
    gram = weighted.conj().transpose(0, 2, 1) @ weighted
    assert_allclose(gram, np.broadcast_to(np.eye(3), gram.shape), atol=TOL, rtol=0)
    residual = matrices(grid) @ columns - MASSES[:, None] * columns * values[:, None, :]
    assert_allclose(residual, 0, atol=1e-11, rtol=0)


def check_projectors(t, modes, expected):
    spaces = (modes[:, :2], modes[:, 2:]) if t == 0 else np.hsplit(modes, 3)
    for space, target in zip(spaces, expected, strict=True):
        assert_allclose(np.linalg.norm(space @ space.conj().T - target, "fro"), 0, atol=TOL, rtol=0)


def check_transport(grid, values, columns):
    # Fix phases once at the anchor. Rephasing each point would hide sign jumps.
    modes = S * columns
    anchor = reference(grid[0])[1]
    overlap = (anchor * modes[0]).sum(axis=0)
    phases = overlap.conj() / np.abs(overlap)
    for t, spectrum, frame in zip(grid, values, modes, strict=True):
        expected, target, projectors = reference(t)
        assert_allclose(np.sqrt(spectrum), np.sqrt(expected), atol=TOL, rtol=0)
        assert_allclose(spectrum, expected, atol=TOL, rtol=0)
        check_projectors(t, frame, projectors)
        assert_allclose(frame * phases, target, atol=TOL, rtol=0)
    check_eigenpairs(grid, values, columns)
    return modes * phases


class Crossing(unittest.TestCase):
    def test_dense_generalized_reference(self):
        for grid in GRIDS:
            values, columns = eigh(matrices(grid), np.diag(MASSES), driver="gvd")
            check_eigenpairs(grid, values, columns)
            analytic, modes, spaces = zip(*(reference(t) for t in grid), strict=True)
            check_eigenpairs(grid, np.stack(analytic), np.stack(modes) / S)
            for t, spectrum, frame, expected, projectors in zip(
                grid, values, S * columns, analytic, spaces, strict=True
            ):
                order = np.argsort(expected)
                assert_allclose(spectrum, expected[order], atol=TOL, rtol=0)
                assert_allclose(np.sqrt(spectrum), np.sqrt(expected[order]), atol=TOL, rtol=0)
                check_projectors(t, frame, projectors if t == 0 else projectors[order])

    def test_crossing_and_grid_refinement(self):
        results = []
        for grid in GRIDS:
            values, columns = track(MASSES, *solve(grid))
            modes = check_transport(grid, values, columns)
            results.append((values, np.sqrt(values), modes))
        for coarse, fine in zip(*results, strict=True):
            assert_allclose(coarse, fine[::2], atol=TOL, rtol=0)

    def test_unsorted_anchor_sets_order_and_phases(self):
        grid = GRIDS[0]
        values, columns = solve(grid)
        analytic, modes, _ = zip(*(reference(t) for t in grid), strict=True)
        order = [2, 0, 1]
        phases = [-1, 1, -1]
        columns[0] = modes[0][:, order] * phases / S
        values[0] = values[0, order]
        tracked, transported = track(MASSES, values, columns)
        assert_allclose(S * transported, np.stack(modes)[:, :, order] * phases, atol=TOL, rtol=0)
        assert_allclose(tracked, np.stack(analytic)[:, order], atol=TOL, rtol=0)

    def test_input_basis_changes(self):
        for grid in GRIDS:
            values, columns = solve(grid)
            baseline = track(MASSES, values, columns)
            for rotation in (ROTATION, ROTATION.T, np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)):
                with self.subTest(points=len(grid), rotation=rotation):
                    changed = columns.astype(rotation.dtype)
                    mid = len(grid) // 2
                    changed[mid, :, :2] = changed[mid, :, :2] @ rotation
                    changed[1:] = changed[1:, :, [2, 0, 1]] * [-1, 1, -1]
                    if np.iscomplexobj(changed):
                        changed[1:] *= [1j, -1j, 1]
                    shuffled = values.copy()
                    shuffled[1:] = values[1:, [2, 0, 1]]
                    result = track(MASSES, shuffled, changed)
                    check_transport(grid, *result)
                    for actual, original in zip(result, baseline, strict=True):
                        assert_allclose(actual, original, atol=TOL, rtol=0)

    def test_frequency_sorting_loses_outgoing_labels(self):
        grid = GRIDS[0]
        values, columns = solve(grid)
        error = np.max(np.abs(np.sqrt(values[-1]) - np.sqrt(reference(1)[0])))
        assert error > 0.45
        # Use just the endpoints so the doublet basis cannot be the cause.
        with assert_raises_regex(AssertionError, "Not equal to tolerance"):
            check_transport(grid[::4], values[::4], columns[::4])

    def test_cartesian_alignment_passes_projector_but_fails_transport(self):
        grid = GRIDS[0][1:3]
        values, modes, projectors = zip(*(reference(t) for t in grid), strict=True)
        columns = np.stack(modes) / S
        doublet = columns[1, :, :2] @ ROTATION
        rotation, _ = orthogonal_procrustes(doublet, columns[0, :, :2])
        columns[1, :, :2] = doublet @ rotation
        check_projectors(0, S * columns[1], projectors[1])
        assert np.max(np.abs(S * columns[1] - modes[1])) > 0.029
        with assert_raises_regex(AssertionError, "Not equal to tolerance"):
            check_transport(grid, np.stack(values), columns)


class Tracking(unittest.TestCase):
    def test_block_capacity_beats_individual_column_assignment(self):
        # Householder reflection. The spectator projects most onto label 1
        # (squared overlaps 36,49,36 divided by 121). Individual matches
        # instead give it to label 2 for this orientation of the doublet.
        v = np.array([6, 7, 5])
        frame = np.eye(3) - np.outer(v, v) / 55
        values, _ = track(np.ones(3), [[1, 2, 3], [2, 2, 4]], [np.eye(3), frame])
        assert_allclose(values[1], [2, 4, 2], atol=TOL, rtol=0)

    def test_block_spread_limits_mixing(self):
        frame = np.eye(3)
        frame[1:, 1:] = ROTATION.T
        _, columns = track(np.ones(3), [[1, 2, 3], [0, 8e-13, 1.6e-12]], [np.eye(3), frame])
        # The last column must stay resolved despite the small adjacent gap.
        assert_allclose(columns[1, :, 1], frame[:, 2], atol=TOL, rtol=0)

    def test_invalid_inputs(self):
        with assert_raises_regex(ValueError, "positive masses"):
            track([0, 1], [[1, 2]], [np.eye(2)])
        with assert_raises_regex(ValueError, "M-orthonormal"):
            track([1, 4], [[1, 2]], [np.eye(2)])
        with assert_raises_regex(ValueError, "resolved"):
            track([1, 1], [[2, 2]], [np.eye(2)])
        with assert_raises_regex(ValueError, "one displacement"):
            track([1, 1], [[1, 2]], [np.eye(3)])

    def test_singular_overlap(self):
        anchor = np.eye(3)[:, :2]
        lost = np.eye(3)[:, [0, 2]]
        for spectrum in ([1, 2], [2, 2]):
            with assert_raises_regex(ValueError, "singular"):
                track(np.ones(3), [[1, 2], spectrum], [anchor, lost])
