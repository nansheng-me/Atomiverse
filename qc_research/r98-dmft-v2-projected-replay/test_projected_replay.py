"""Replay the noninteracting silicon projection with the dense CPU fixture."""

import unittest
from functools import partial

import numpy as np
from fixtures.dmft.dmft import local_matrix, wannier_h
from pin import ARCHIVE, BETA, EV_PER_HA, eigensystem, frequencies, spectral

close = partial(np.testing.assert_allclose, rtol=0, atol=1e-12, equal_nan=False)
IDENTITY = np.eye(4, dtype=np.complex128)
PHASE = np.diag(np.exp(1j * np.array([0, 0.3, -0.8, 1.4])))
FOURIER = np.exp(2j * np.pi * np.outer(np.arange(4), np.arange(4)) / 4) / 2
BASES = {"original": IDENTITY, "phase": PHASE, "mixed": PHASE @ FOURIER}
WEIGHTS = np.ones(8)


class ProjectedReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bands, cls.gauge = eigensystem()
        cls.energies = EV_PER_HA * cls.bands
        cls.z = frequencies(cls.energies)
        cls.spectra = {name: spectral(cls.z, cls.energies, cls.gauge @ q) for name, q in BASES.items()}
        cls.sigma = np.zeros((len(cls.z), 4, 4), dtype=np.complex128)
        with np.load(ARCHIVE, allow_pickle=False) as data:
            cls.h = data["h"]
        assert cls.h.shape == (8, 4, 4)
        assert np.isfinite(cls.h).all()
        close(cls.h, cls.h.conj().transpose(0, 2, 1))

    def test_projection_and_grid_provenance(self):
        close(wannier_h(2 * self.bands, self.gauge), self.h)
        mu = self.energies.max() + 0.2
        close(mu, 6.766480323599033)
        with np.load(ARCHIVE, allow_pickle=False) as data:
            saved_z, saved_g = data["z"], data["gloc"]
            weiss = data["weiss_inverse"]
        assert saved_z.shape == (64,)
        assert saved_g.shape == weiss.shape == (64, 4, 4)
        assert np.isfinite(saved_z).all() and np.isfinite(saved_g).all()
        assert np.isfinite(weiss).all()
        close(saved_z, mu + 1j * np.pi * (2 * np.arange(64) + 1) / BETA)
        reference, _ = spectral(saved_z, self.energies, self.gauge)
        close(saved_g, reference)
        close(self.z[:3], mu + 1j * np.array([0.19, 1.37, 5.23]))
        close(self.z[3:], mu + 1j * np.pi * np.array([129, 187, 255]) / 40)
        assert np.min(np.abs(self.z[:, None] - saved_z)) > 1e-12

    def test_full_green_and_trace(self):
        original, _ = self.spectra["original"]
        band_trace = (1 / (self.z[:, None, None] - self.energies)).sum(axis=2).mean(axis=1)
        for name, q in BASES.items():
            with self.subTest(basis=name):
                adj = q.conj().T
                close(adj @ q, IDENTITY)
                h = adj @ self.h @ q
                reference, _ = self.spectra[name]
                green, _ = local_matrix(self.z, h, WEIGHTS, self.sigma)
                scaled, _ = local_matrix(self.z, h, 3.7 * WEIGHTS, self.sigma)
                close(green, reference)
                close(green, adj @ original @ q)
                close(green.trace(axis1=1, axis2=2), band_trace)
                close(scaled, green)

    def test_contour_moments(self):
        original = np.stack((IDENTITY, self.h.mean(axis=0), (self.h @ self.h).mean(axis=0)))
        assert np.max(np.abs(self.energies)) < 6.56649
        roots = np.exp(2j * np.pi * np.arange(64) / 64)
        sigma = np.zeros((len(roots), 4, 4), dtype=np.complex128)
        for name, q in BASES.items():
            adj = q.conj().T
            _, moments = self.spectra[name]
            h = adj @ self.h @ q
            rotated = adj @ original @ q
            for radius in (16, 32):
                z = radius * roots
                green, _ = local_matrix(z, h, WEIGHTS, sigma)
                for p, tol in enumerate((1e-12, 1e-12, 1e-11)):
                    with self.subTest(basis=name, radius=radius, order=p):
                        measured = ((z[:, None, None] ** (p + 1)) * green).mean(axis=0)
                        close(measured, moments[p], atol=tol)
                        close(measured, rotated[p], atol=tol)
                        close(measured.trace(), original[p].trace(), atol=tol)
                        if p == 0:
                            close(measured, IDENTITY)
                            close(measured.trace(), 4)

    def test_reversed_rotation_escapes_trace_check(self):
        reference, _ = self.spectra["phase"]
        wrong_h = PHASE @ self.h @ PHASE.conj().T
        wrong, _ = local_matrix(self.z, wrong_h, WEIGHTS, self.sigma)
        close(wrong.trace(axis1=1, axis2=2), reference.trace(axis1=1, axis2=2))
        assert np.max(np.abs(wrong - reference)) > 0.1
