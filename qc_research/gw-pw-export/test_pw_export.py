"""CPU regression for the serialized cosine_problem Ritz pairs and their failure modes."""

import unittest
from io import StringIO

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_raises_regex
from pin import defects, dense
from pw_export import FrozenPW, read_bands, write_bands
from scipy.linalg import eigh

# pin.py stdout, Python 3.12.3, NumPy 2.6.0, SciPy 1.18.1 (eigh, complex Hermitian).
ENERGIES = [-0.38548795664515695, 0.19513383899933812]
NORMS = [3.3306690738754696e-16, 0.0]
OVERLAP = 1.6718495935431597e-16
RESIDUALS = [4.505228219326598e-16, 5.880408232874754e-16]
ATOL = 1e-12
VOLUME = 2 * np.pi
LENGTHS = (VOLUME, 1, 1)
KPOINT = (0.17, 0, 0)
POTENTIAL = {(0, 0, 0): -0.2, (1, 0, 0): 0.15 - 0.2j, (-1, 0, 0): 0.15 + 0.2j}
MODES = [(h, 0, 0) for h in range(-8, 8)]


def record(energies, columns, modes=MODES):
    stream = StringIO()
    write_bands(stream, VOLUME, modes, energies, columns)
    stream.seek(0)
    return stream


class TestPlaneWaveExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = FrozenPW(MODES, LENGTHS, KPOINT, POTENTIAL)
        cls.matrix = dense()
        energies, columns = eigh(cls.matrix)
        cls.energies = energies[:2]
        cls.columns = columns[:, :2]

    def test_export_regression(self):
        stream = record(self.energies, self.columns)
        volume, rows, energies, columns = read_bands(stream)
        assert volume == VOLUME
        assert rows == MODES
        assert_array_equal(energies, self.energies)
        assert_array_equal(columns, self.columns)
        assert_allclose(self.model.apply(columns), self.matrix @ columns, rtol=0, atol=ATOL)
        stream.seek(0)
        result = self.model.certify(stream)
        assert_allclose(result.energies_ha, ENERGIES, rtol=0, atol=ATOL)
        assert_allclose(result.norm_defects, NORMS, rtol=0, atol=ATOL)
        assert_allclose(result.max_overlap, OVERLAP, rtol=0, atol=ATOL)
        assert_allclose(result.residuals_ha, RESIDUALS, rtol=0, atol=ATOL)

    def test_probe_wire_order(self):
        columns = [[0.5 + 0.25j, 0.75 - 0.5j], [1, -1 + 0.5j]]
        stream = record([0.25, 0.75], columns, [(0, -1, 0), (2, 0, 1)])
        assert stream.getvalue().splitlines() == [
            "6.2831853071795862 2 2",
            "0.25 0.75",
            "0 -1 0 0.5 0.25 0.75 -0.5",
            "2 0 1 1 0 -1 0.5",
        ]

    def test_independent_two_mode_record(self):
        # Rows h=0,1. The vector (conj(z), e-a) solves both rows of the 2x2 block.
        a, d, z = 0.5 * 0.17**2 - 0.2, 0.5 * 1.17**2 - 0.2, 0.15 - 0.2j
        radius = np.sqrt(((a - d) / 2) ** 2 + abs(z) ** 2)
        energies = (a + d) / 2 + np.array([-radius, radius])
        columns = np.array([[z.conjugate()] * 2, energies - a])
        columns /= np.linalg.norm(columns, axis=0)
        stream = StringIO()
        print(VOLUME, 2, 2, file=stream)
        print(*energies, file=stream)
        for h, (u, v) in enumerate(columns):
            print(h, 0, 0, u.real, u.imag, v.real, v.imag, file=stream)
        stream.seek(0)
        model = FrozenPW([(0, 0, 0), (1, 0, 0)], LENGTHS, KPOINT, POTENTIAL)
        result = model.certify(stream)
        assert_allclose(result.energies_ha, energies, rtol=0, atol=ATOL)
        assert_allclose(result.residuals_ha, 0, rtol=0, atol=ATOL)

    def test_complex_probes_include_truncation_edges(self):
        rng = np.random.default_rng(93)
        probes = rng.normal(size=(16, 5)) + 1j * rng.normal(size=(16, 5))
        assert_allclose(self.model.apply(probes), self.matrix @ probes, rtol=0, atol=ATOL)

    def test_sparse_transverse_coupling(self):
        modes = [(0, 1, -1), (0, 0, 0), (0, 2, 0)]
        potential = {(0, 1, -1): 1j, (0, -1, 1): -1j}
        model = FrozenPW(modes, (2 * np.pi, np.pi, 2 * np.pi), (0, 0.5, 0), potential)
        expected = [[3.625, 1j, 0], [-1j, 0.125, 0], [0, 0, 10.125]]
        assert_allclose(model.apply(np.eye(3)), expected, rtol=0, atol=ATOL)

    def test_row_order_band_order_and_phase(self):
        columns = self.columns[::-1, ::-1] * np.exp(1j * np.array([0.51, -0.07]))
        result = self.model.certify(record(self.energies[::-1], columns, MODES[::-1]))
        assert_allclose(result.energies_ha, ENERGIES[::-1], rtol=0, atol=ATOL)
        assert_allclose(result.residuals_ha, RESIDUALS[::-1], rtol=0, atol=ATOL)

    def test_shifted_energy_preserves_gram_but_fails_residual(self):
        shifted = np.add(self.energies, [1e-3, 0])
        check = defects(self.matrix, shifted, self.columns)
        assert_allclose(check["norm_defects"], NORMS, rtol=0, atol=ATOL)
        assert_allclose(check["overlap"], OVERLAP, rtol=0, atol=ATOL)
        assert_allclose(check["residuals_Ha"], [1e-3, 0], rtol=0, atol=ATOL)
        with assert_raises_regex(ValueError, "residuals"):
            self.model.certify(record(shifted, self.columns))

    def test_scaled_column_preserves_eigen_equation_but_fails_norm(self):
        scaled = self.columns * [2, 1]
        check = defects(self.matrix, self.energies, scaled)
        assert_allclose(check["norm_defects"], [3, 0], rtol=0, atol=ATOL)
        assert_allclose(check["residuals_Ha"], 0, rtol=0, atol=ATOL)
        with assert_raises_regex(ValueError, "squared-norm"):
            self.model.certify(record(self.energies, scaled))

    def test_repeated_normalized_eigenpair_fails_overlap(self):
        with assert_raises_regex(ValueError, "maximum overlap"):
            self.model.certify(record(self.energies[[0, 0]], self.columns[:, [0, 0]]))

    def test_broken_associations(self):
        for columns in (self.columns[::-1], self.columns[:, ::-1], self.columns.conj()):
            with assert_raises_regex(ValueError, "residuals"):
                self.model.certify(record(self.energies, columns))

    def test_one_mode_strict_residual_cutoff(self):
        model = FrozenPW([(0, 0, 0)], LENGTHS, (0, 0, 0), {})
        result = model.certify(record([9.9e-8], [[1j]], [(0, 0, 0)]))
        assert result.max_overlap == 0
        assert_allclose(result.residuals_ha, [9.9e-8], rtol=0, atol=ATOL)
        with assert_raises_regex(ValueError, "residuals"):
            model.certify(record([1e-7], [[1j]], [(0, 0, 0)]))

    def test_residual_retains_potential_when_energy_equals_kinetic(self):
        # For Lx = 2π and k = 0, T = h²/2. The residual is exactly |V(0)|.
        for h, potential in ((4, 1.000000001e-7), (100_000, 3e-7)):
            modes = [(h, 0, 0)]
            model = FrozenPW(modes, LENGTHS, (0, 0, 0), {(0, 0, 0): potential})
            with self.subTest(h=h), assert_raises_regex(ValueError, "residuals"):
                model.certify(record([h**2 / 2], [[1]], modes))

    def test_residual_retains_energy_when_potential_cancels_kinetic(self):
        # H = h²/2 + V(0) = 0, so a unit column has residual |ε| in Ha.
        for h, energy in ((5, 1.000000001e-7), (100_000, 3e-7), (100_000, 1e-7)):
            modes = [(h, 0, 0)]
            model = FrozenPW(modes, LENGTHS, (0, 0, 0), {(0, 0, 0): -(h**2) / 2})
            with self.subTest(h=h), assert_raises_regex(ValueError, "residuals"):
                model.certify(record([energy], [[1]], modes))
            result = model.certify(record([9.9e-8], [[1j]], modes))
            assert_allclose(result.residuals_ha, [9.9e-8], rtol=0, atol=ATOL)

    def test_residual_retains_kinetic_when_energy_equals_potential(self):
        # At h = 0 the only remaining term is kx²/2 = 1.25e-7 Ha.
        modes = [(0, 0, 0)]
        model = FrozenPW(modes, LENGTHS, (5e-4, 0, 0), {(0, 0, 0): 5e9})
        with assert_raises_regex(ValueError, "residuals"):
            model.certify(record([5e9], [[1]], modes))

    def test_residual_when_fourier_shifts_cancel_kinetic(self):
        # The equal superposition on (±h, ±h) has T = h². Each x shift cancels T
        # on one half of the square. The y shifts contribute a small eigenvalue.
        h = 100_000
        lengths = (2 * np.pi, 2 * np.pi, 1 / (2 * np.pi))
        modes = [(x, y, 0) for x in (-h, h) for y in (-h, h)]
        columns = np.full((4, 1), 0.5j)
        for shift, energy in ((0, 3e-7), (3e-7, 0), (3e-7, 3e-7)):
            potential = {
                (0, 2 * h, 0): shift,
                (0, -2 * h, 0): shift,
                (2 * h, 0, 0): -(h**2),
                (-2 * h, 0, 0): -(h**2),
            }
            for terms in (potential, dict(reversed(potential.items()))):
                model = FrozenPW(modes, lengths, (0, 0, 0), terms)
                stream = record([energy], columns, modes)
                with self.subTest(shift=shift, energy=energy, terms=terms):
                    if energy == shift:
                        assert_allclose(model.certify(stream).residuals_ha, 0, rtol=0, atol=ATOL)
                    else:
                        with assert_raises_regex(ValueError, "residuals"):
                            model.certify(stream)

    def test_real_object_energy_preserves_subthreshold_residual(self):
        h = 100_000
        modes = [(h, 0, 0)]
        model = FrozenPW(modes, LENGTHS, (0, 0, 0), {(0, 0, 0): 9.9e-8})
        result = model.certify(record(np.array([h**2 / 2], dtype=object), [[1]], modes))
        assert_allclose(result.residuals_ha, [9.9e-8], rtol=0, atol=ATOL)

    def test_numeric_flat_iterators_preserve_complex_coefficients(self):
        modes = [(1, 0, 0)]
        model = FrozenPW(modes, LENGTHS, (0, 0, 0), {})
        energies = np.array([0.5], dtype=object).flat
        columns = [np.array([1j]).flat]
        _, _, exported_energies, exported_columns = read_bands(record(energies, columns, modes))
        assert_array_equal(exported_energies, [0.5])
        assert_array_equal(exported_columns, [[1j]])
        assert_array_equal(model.apply(columns), [[0.5j]])

    def test_small_gram_errors_are_reported_without_repair(self):
        modes = [(1, 0, 0), (-1, 0, 0)]
        model = FrozenPW(modes, LENGTHS, (0, 0, 0), {})
        columns = np.array([[np.sqrt(1 + 9e-9), 9e-9j], [0, 1]])
        result = model.certify(record([0.5, 0.5], columns, modes))
        assert_allclose(result.norm_defects, [9e-9, 0], rtol=0, atol=ATOL)
        assert_allclose(result.max_overlap, 9e-9, rtol=0, atol=ATOL)
        columns[0, 1] = 1.1e-8j
        with assert_raises_regex(ValueError, "maximum overlap"):
            model.certify(record([0.5, 0.5], columns, modes))
        columns[0] = [np.sqrt(1 + 1.1e-8), 0]
        with assert_raises_regex(ValueError, "squared-norm"):
            model.certify(record([0.5, 0.5], columns, modes))

    def test_corrupt_text(self):
        lines = record(self.energies, self.columns).getvalue().splitlines()
        for bad in (
            lines[:-1],
            [*lines, lines[-1]],
            [*lines[:2], lines[3], *lines[3:]],
            [*lines[:2], lines[2].replace("-8 ", "-8.5 "), *lines[3:]],
            [*lines[:2], lines[2].replace("-8 ", "-9 "), *lines[3:]],
            ["0 2 16", *lines[1:]],
            ["1 2 16", *lines[1:]],
            ["inf 2 16", *lines[1:]],
            [f"{VOLUME} 0 16", "", *lines[2:]],
            [f"{VOLUME} 2 1", *lines[1:]],
            [lines[0], "0", *lines[2:]],
            [lines[0], "nan 0", *lines[2:]],
            [*lines[:-1], "7 0 0 1 0 0 inf"],
            [*lines[:-1], "7 0 0 1 0 0 1e308"],
            [*lines[:-1], "7 0 0 1 0 0"],
        ):
            with self.subTest(header=bad[:3], last=bad[-1]), np.testing.assert_raises(ValueError):
                self.model.certify(StringIO("\n".join(bad)))

    def test_writer_rejects_invalid_input_before_output(self):
        for modes, energies, columns in (
            (MODES, self.energies, self.columns.T),
            (MODES, self.energies + 1j, self.columns),
            (MODES, np.array([0, np.complex128(1j)], dtype=object), self.columns),
            ([(0, 0, 0)], np.array([np.complex128(1j)], dtype=object).flat, [[1]]),
            ([(0, 0, 0)], [np.array(np.complex128(1j), dtype=object)], [[1]]),
            ([(0, 0, 0)], np.array([np.timedelta64(1, "ns")]), [[1]]),
            ([(0, 0, 0)], [np.longdouble("1e500")], [[1]]),
            ([(0, 0, 0)], [0], [[10**400]]),
            ([(0, 0, 0)], np.array([(1j,)], dtype=[("energy", complex)]), [[1]]),
            ([(0, 0, 0)], np.ma.array([0.0], mask=True), [[1]]),
            ([(0, 0, 0)], [0], np.ma.array([[1.0]], mask=True)),
            ([(0, 0, 0), (1, 0, 0)], [0], [[1j], [np.ma.masked]]),
            (np.ma.array([[0, 0, 0]], mask=[[True, False, False]]), [0], [[1]]),
            ([(0, 0, 0)], [0], [np.ma.array([1.0], mask=True)]),
            ([(0, 0, 0)], [0], np.array([[np.ma.masked]], dtype=object)),
            (MODES, self.energies, self.columns * np.nan),
            (MODES, [], self.columns[:, :0]),
            ([*MODES[:-1], MODES[0]], self.energies, self.columns),
            ([(0.5, 0, 0)], [0], [[1]]),
        ):
            with self.subTest(energies=energies, columns=columns):
                stream = StringIO()
                with np.testing.assert_raises(ValueError):
                    write_bands(stream, VOLUME, modes, energies, columns)
                assert not stream.getvalue()

    def test_writer_checks_volume_at_file_precision(self):
        for volume in (np.longdouble("1e500"), np.longdouble("1e-500"), 10**400, np.array(1j, dtype=object)):
            with self.subTest(volume=volume):
                stream = StringIO()
                with np.testing.assert_raises(ValueError):
                    write_bands(stream, volume, [(0, 0, 0)], [0], [[1]])
                assert not stream.getvalue()

        for volume in (np.finfo(float).smallest_subnormal, np.finfo(float).max):
            stream = StringIO()
            write_bands(stream, np.longdouble(volume), [(0, 0, 0)], [0], [[1]])
            stream.seek(0)
            assert read_bands(stream)[0] == volume

    def test_temporal_coefficients_rejected_before_export_and_application(self):
        modes = [(0, 0, 0)]
        model = FrozenPW(modes, LENGTHS, (0, 0, 0), {})
        for columns in (
            np.array([[np.datetime64("NaT", "ns")]]),
            [np.array([np.datetime64("NaT", "ns")]).flat],
            np.array([[np.timedelta64("NaT", "ns")]]),
            [[np.array(np.datetime64("2026-01-01"), dtype=object)]],
            [[np.timedelta64(1, "ns")]],
        ):
            with self.subTest(columns=columns, operation="write"):
                stream = StringIO()
                with np.testing.assert_raises(ValueError):
                    write_bands(stream, VOLUME, modes, [0], columns)
                assert not stream.getvalue()
            with self.subTest(columns=columns, operation="apply"), np.testing.assert_raises(ValueError):
                model.apply(columns)

    def test_masked_structured_coefficients_raise_value_error(self):
        columns = np.ma.zeros(self.columns.shape, dtype=[("real", float), ("imag", float)])
        columns["imag"][0, 0] = np.ma.masked
        stream = StringIO()
        with np.testing.assert_raises(ValueError):
            write_bands(stream, VOLUME, MODES, self.energies, columns)
        assert not stream.getvalue()
        with np.testing.assert_raises(ValueError):
            self.model.apply(columns)

    def test_apply_rejects_missing_coefficients(self):
        columns = np.ma.array(self.columns, mask=False)
        columns[0, 0] = np.ma.masked
        with np.testing.assert_raises(ValueError):
            self.model.apply(columns)

    def test_apply_checks_every_probe_column(self):
        model = FrozenPW([(0, 0, 0), (1, 0, 0)], LENGTHS, (0, 0, 0), {})
        # Free waves at h = 0, 1 have kinetic energies 0 and 1/2 Ha.
        assert_array_equal(model.apply([[1j, 2, 3], [2, 4j, 6]]), [[0, 0, 0], [1, 2j, 3]])
        for missing in (np.ma.masked, None, np.nan, complex(0, np.inf)):
            with self.subTest(missing=missing), np.testing.assert_raises(ValueError):
                model.apply([[1j], [missing]])

    def test_model_requires_complete_mode_cell_and_wave_vectors(self):
        for modes, lengths, kpoint in (
            (np.ma.array(MODES, mask=True), LENGTHS, KPOINT),
            (MODES, np.ma.array(LENGTHS, mask=[False, True, False]), KPOINT),
            (MODES, LENGTHS, np.ma.array(KPOINT, mask=[False, False, True])),
        ):
            with self.subTest(modes=modes, lengths=lengths, kpoint=kpoint), np.testing.assert_raises(ValueError):
                FrozenPW(modes, lengths, kpoint, POTENTIAL)

    def test_nonhermitian_input(self):
        with assert_raises_regex(ValueError, "Hermitian"):
            FrozenPW(MODES, LENGTHS, KPOINT, {(1, 0, 0): 1j})

    def test_unrepresentable_diagonal(self):
        with assert_raises_regex(ValueError, "Hamiltonian diagonal"):
            FrozenPW([(0, 0, 0)], LENGTHS, (1e154, 0, 0), {(0, 0, 0): 1.5e308})
