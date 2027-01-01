"""CPU relative-coordinate calculation and periodic exciton radius checks."""

import unittest

import numpy as np
import pin


def exciton_radius(coefficients, conduction, valence, spacing):
    """Return raw mass, relative probability, moment (bohr²) and RMS (bohr).

    The last two axes are the uniform k mesh. Leading axes enumerate states.
    Unit-modulus orbital phases must broadcast to the coefficient shape.
    Spacings in bohr are converted to float64 before scaling the grid.
    A zero or nonfinite raw mass in any state raises ValueError.
    """
    axes = (-2, -1)
    a = np.asarray(coefficients, dtype=np.complex128, order="C")
    c = np.broadcast_to(np.asarray(conduction, dtype=np.complex128), a.shape)
    v_conj = np.broadcast_to(np.asarray(valence, dtype=np.complex128).conj(), a.shape)
    with np.errstate(invalid="ignore", over="ignore"):
        amplitude = np.abs(np.fft.ifftn(a * c * v_conj, axes=axes, norm="ortho"))
        # Scale each state before squaring so small bins survive a subnormal norm.
        _, exponent = np.frexp(amplitude.max(axis=axes))
        probability = np.ldexp(amplitude, -exponent[..., None, None]) ** 2
        mass = probability.sum(axis=axes)
        norm = np.ldexp(mass, 2 * exponent)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Each state needs a finite, positive norm")
    probability /= mass[..., None, None]

    nx, ny = a.shape[-2:]
    ax, ay = map(np.float64, spacing)
    x, y = np.ogrid[:nx, :ny]
    distance2 = (ax * np.minimum(x, nx - x)) ** 2 + (ay * np.minimum(y, ny - y)) ** 2
    moment = (probability * distance2).sum(axis=axes)
    return norm, probability, moment, np.sqrt(moment)


class TestExcitonRadius(unittest.TestCase):
    def test_full_pair_and_phase_controls(self):
        for name, inputs in pin.states().items():
            with self.subTest(state=name):
                reference = pin.checked_reference(name, inputs)
                norm, probability, moment, rms = exciton_radius(*inputs, pin.SPACING)
                np.testing.assert_allclose(probability, reference[1], rtol=0, atol=pin.ATOL)
                np.testing.assert_allclose(
                    [norm, probability.sum(), moment, rms],
                    [reference[0], 1, reference[2], reference[3]],
                    rtol=0,
                    atol=pin.ATOL,
                )
                np.testing.assert_allclose(norm, np.sum(np.abs(inputs[0]) ** 2), rtol=0, atol=pin.ATOL)

    def test_translation_changes_radius(self):
        states = pin.states()
        _, base, _, radius = exciton_radius(*states["base"], pin.SPACING)
        _, shifted, moment, rms = exciton_radius(*states["translated"], pin.SPACING)
        np.testing.assert_allclose(shifted, np.roll(base, 1, axis=1), rtol=0, atol=pin.ATOL)
        np.testing.assert_allclose(
            [radius, moment, rms],
            [np.sqrt(260 / 7), 197 / 7, np.sqrt(197 / 7)],
            rtol=0,
            atol=pin.ATOL,
        )

    def test_large_spacing_single_displacement(self):
        # Alternating signs along kx put all probability at displacement (1, 0).
        a = np.array([[1, 1], [-1, -1]], complex)
        unity = np.ones_like(a)
        for calculate in (exciton_radius, pin.dense_pair):
            for dx in (2**32, float(2**32)):
                with self.subTest(method=calculate.__name__, dx=dx):
                    _, probability, moment, rms = calculate(a, unity, unity, (dx, 3))
                    np.testing.assert_array_equal([probability[1, 0], moment, rms], [1, 2**64, 2**32])

    def test_batch_normalizes_each_state(self):
        states = pin.states()
        a, c, v = states["base"]
        batch = np.stack([a, states["scaled"][0], states["translated"][0]])
        norm, probability, moment, rms = exciton_radius(batch, c, v, pin.SPACING)
        expected = np.array([260, 260, 197]) / 7
        np.testing.assert_allclose(norm, [1, 13, 1], rtol=0, atol=pin.ATOL)
        np.testing.assert_allclose(probability.sum(axis=(-2, -1)), 1, rtol=0, atol=pin.ATOL)
        np.testing.assert_allclose(moment, expected, rtol=0, atol=pin.ATOL)
        np.testing.assert_allclose(rms, np.sqrt(expected), rtol=0, atol=pin.ATOL)

    def test_subnormal_norm_preserves_probability(self):
        a = np.array([[1, 2], [0, 0]], complex)
        batch = np.stack([a, a * 2.0**-537, a * 2.0**-538])
        norm, probability, moment, rms = exciton_radius(batch, 1, 1, pin.SPACING)
        quantum = np.finfo(float).smallest_subnormal
        np.testing.assert_array_equal(norm[1:], [5 * quantum, quantum])
        # The unitary transform has rows (3/2, -1/2) before scaling.
        expected = np.array([[9, 1], [9, 1]]) / 20
        for state in probability:
            np.testing.assert_allclose(state, expected, rtol=0, atol=pin.ATOL)
        np.testing.assert_allclose(moment, 2.9, rtol=0, atol=pin.ATOL)
        np.testing.assert_allclose(rms, np.sqrt(2.9), rtol=0, atol=pin.ATOL)

    def test_phases_cannot_expand_mesh_or_batch(self):
        for shape in ((1, 2), (1, 2, 2)):
            a = np.ones(shape)
            expanded = np.ones((2, *shape[1:]))
            for c, v in ((expanded, 1), (1, expanded)):
                with self.subTest(shape=shape, conduction=c), np.testing.assert_raises(ValueError):
                    exciton_radius(a, c, v, pin.SPACING)

    def test_invalid_norm(self):
        a, c, v = pin.states()["base"]
        for value in (0, 2.0**-550, 2.0**512, np.nan, np.inf):
            with self.subTest(value=value), np.testing.assert_raises_regex(ValueError, "norm"):
                exciton_radius(np.stack([a, np.full_like(a, value)]), c, v, pin.SPACING)
