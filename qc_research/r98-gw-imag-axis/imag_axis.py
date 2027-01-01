"""Finite-q bare response on the imaginary frequency axis, in Hartree units."""

import numpy as np


def _real_hartree(values, name):
    values = np.asarray(values)
    if np.iscomplexobj(values) or (values.dtype == object and any(map(np.iscomplexobj, values.flat))):
        raise ValueError(f"supply real {name} in Ha")
    return np.asarray(values, dtype=np.float64)


class ImaginaryAxis:
    """Pack (k, auxiliary, occupied, virtual) amplitudes on a cyclic mesh with real energies in Ha."""

    def __init__(self, energies_Ha, shift, amplitudes):
        energies = _real_hartree(energies_Ha, "energies")
        amplitudes = np.asarray(amplitudes, dtype=np.complex128)
        nk, naux, nocc, nvir = amplitudes.shape
        if min(amplitudes.shape) == 0 or energies.shape != (nk, nocc + nvir):
            raise ValueError("expected nonempty blocks with matching k points and orbitals")
        dest = (np.arange(nk) + shift) % nk
        gaps = (energies[dest, None, nocc:] - energies[:, :nocc, None]).ravel()
        if not np.all(np.isfinite(gaps) & (gaps > 0)):
            raise ValueError("transition gaps must be finite and positive")

        self._v = amplitudes.swapaxes(0, 1).copy(order="C").reshape(naux, -1)
        self._adjoint = self._v.conj().T
        self._d2 = gaps * gaps
        self._odd = np.empty((4, gaps.size))
        self._odd[0] = (4.0 / nk) * gaps
        for p in range(1, 4):
            self._odd[p] = self._odd[p - 1] * self._d2

    def _contract(self, weights):
        return (self._v * weights[:, None, :]) @ self._adjoint

    def moments(self):
        """Return M₁, M₃, M₅ and M₇ in Ha raised to the corresponding power."""
        return self._contract(self._odd)

    def response(self, u):
        """Return χ₀(iu) in inverse Ha for real frequencies u in Ha, including zero."""
        u = _real_hartree(u, "u")
        if u.ndim != 1 or not np.isfinite(u).all():
            raise ValueError("expected a vector of finite frequencies")
        return self._contract(-self._odd[0] / (u[:, None] ** 2 + self._d2))

    def scaled_remainder(self, u):
        """Return u⁶(χ₀ + M₁/u² − M₃/u⁴) in Ha⁵ for real, positive u in Ha."""
        u = _real_hartree(u, "u")
        if u.ndim != 1 or not np.all(np.isfinite(u) & (u > 0)):
            raise ValueError("expected a vector of finite positive frequencies")
        return self._contract(-self._odd[2] / (1 + self._d2 / u[:, None] ** 2))
