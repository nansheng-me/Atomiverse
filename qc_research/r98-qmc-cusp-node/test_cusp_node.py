"""Cartesian electron-pair cusp and exchange-node checks in atomic units."""

import math
import unittest


def pair(d: tuple[float, float, float], slope: float, *, same_spin: bool) -> tuple[float, float | None, float | None]:
    """Return signed ψ, K and E. Both energies are undefined at r = 0 or ψ = 0."""
    radius = math.hypot(*d)
    polynomial = d[0] if same_spin else 1.0
    psi = polynomial * (1.0 + slope * radius)
    if radius == 0.0 or psi == 0.0:
        return psi, None, None

    inverse_radius = 1.0 / radius
    # The product rule adds 2 ∂x F only for the linear polynomial.
    prefactor = polynomial * slope * inverse_radius
    trace = math.fsum(prefactor * (1.0 - (component * inverse_radius) ** 2) for component in d)
    if same_spin:
        trace += 2.0 * slope * d[0] * inverse_radius
    kinetic = -trace / psi
    return psi, kinetic, kinetic + inverse_radius


class PairCuspTest(unittest.TestCase):
    # Exact (rK, rE) rows from pin.py at the same four radii in each channel.
    # Dividing rE by a power of two recovers E without further rounding.
    def check_channel(self, *, same_spin, slope, residue, rows):
        radii = (2**-4, 2**-10, 2**-16, 2**-20)
        for radius, (expected_rk, expected_re) in zip(radii, rows, strict=True):
            amplitude = (2 * radius / 7 if same_spin else 1) * (1 + slope * radius)
            for sign in (1, -1):
                with self.subTest(radius=radius, sign=sign):
                    d = tuple(sign * radius * x / 7 for x in (2, 3, 6))
                    psi, kinetic, energy = pair(d, slope, same_spin=same_spin)
                    assert psi == (sign * amplitude if same_spin else amplitude)
                    assert abs(radius * kinetic - expected_rk) <= 5e-14, kinetic
                    scaled_energy = radius * energy
                    assert abs(scaled_energy - expected_re) <= 5e-14, energy
                    if residue == 0:
                        assert abs(energy - expected_re / radius) <= 5e-9, energy
                        if radius == radii[-1]:
                            assert abs(energy - slope) < 3e-7, energy
                    elif radius == radii[-1]:
                        assert abs(scaled_energy - residue) <= 1e-6, scaled_energy
                        assert abs(scaled_energy) > 0.4, scaled_energy

    def test_opposite_spin_cusp(self):
        self.check_channel(
            same_spin=False,
            slope=1 / 2,
            residue=0,
            rows=(
                (-32 / 33, 1 / 33),
                (-2048 / 2049, 1 / 2049),
                (-131072 / 131073, 1 / 131073),
                (-2097152 / 2097153, 1 / 2097153),
            ),
        )

    def test_same_spin_cusp(self):
        self.check_channel(
            same_spin=True,
            slope=1 / 4,
            residue=0,
            rows=(
                (-64 / 65, 1 / 65),
                (-4096 / 4097, 1 / 4097),
                (-262144 / 262145, 1 / 262145),
                (-4194304 / 4194305, 1 / 4194305),
            ),
        )

    def test_opposite_spin_with_quarter_slope_has_positive_pole(self):
        self.check_channel(
            same_spin=False,
            slope=1 / 4,
            residue=1 / 2,
            rows=(
                (-32 / 65, 33 / 65),
                (-2048 / 4097, 2049 / 4097),
                (-131072 / 262145, 131073 / 262145),
                (-2097152 / 4194305, 2097153 / 4194305),
            ),
        )

    def test_same_spin_with_half_slope_has_negative_pole(self):
        self.check_channel(
            same_spin=True,
            slope=1 / 2,
            residue=-1,
            rows=(
                (-64 / 33, -31 / 33),
                (-4096 / 2049, -2047 / 2049),
                (-262144 / 131073, -131071 / 131073),
                (-4194304 / 2097153, -2097151 / 2097153),
            ),
        )

    def test_same_spin_node(self):
        d = (0.0, 3 / 80, 4 / 80)
        assert pair(d, 0.25, same_spin=True) == (0.0, None, None)
        assert pair(d, 0.5, same_spin=False)[0] == 33 / 32

    def test_coincidence_has_no_local_energy(self):
        origin = (0.0, 0.0, 0.0)
        assert pair(origin, 0.5, same_spin=False) == (1.0, None, None)
        assert pair(origin, 0.25, same_spin=True) == (0.0, None, None)
