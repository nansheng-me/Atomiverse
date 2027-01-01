"""Generate an offline finite-q PySCF pin and check it by summing both poles."""

import json

import numpy as np

ATOL = 2e-14  # Ha^-1 for the bounded three-point deck


def explicit_sum(energies, destinations, amplitudes, frequencies):
    """Sum complex pole fractions in the supplied k-pair order, in inverse Hartree."""
    nk, naux, nocc, nvir = amplitudes.shape
    response = np.zeros((len(frequencies), naux, naux), dtype=complex)
    for k, j in enumerate(destinations):
        for i, a in np.ndindex(nocc, nvir):
            delta = energies[j, nocc + a] - energies[k, i]
            transition = amplitudes[k, :, i, a]
            product = np.outer(transition, transition.conj())
            for f, u in enumerate(frequencies):
                forward = 2 / (1j * u - delta)
                backward = -2 / (1j * u + delta)
                response[f] += forward * product + backward * product
    return response / nk


if __name__ == "__main__":
    import pyscf
    from pyscf.pbc.gw.krgw_ac import get_rho_response

    energies = np.array([[-1.1, -0.5, 0.2, 0.65], [-0.9, -0.4, 0.35, 0.8], [-0.9, -0.4, 0.35, 0.8]])
    destinations = [1, 2, 0]
    frequencies = [0.0, 0.17, 1.2, 10.0]
    # Binary fractions keep this asymmetric complex deck exactly reproducible.
    rng = np.random.default_rng(92)
    real, imag = rng.integers(-8, 9, size=(2, 3, 3, 2, 2))
    amplitudes = (real + 1j * imag) / 32
    response = np.stack([get_rho_response(u, energies, amplitudes, destinations) for u in frequencies])
    scalar = explicit_sum(energies, destinations, amplitudes, frequencies)
    np.testing.assert_allclose(scalar, response, atol=ATOL, rtol=0, equal_nan=False)
    record = {
        "oracle": "pyscf.pbc.gw.krgw_ac.get_rho_response",
        "version": pyscf.__version__,
        "k": [0, 1 / 3, 2 / 3],
        "shift": 1,
        "destinations": destinations,
        "nocc": amplitudes.shape[2],
        "energies_Ha": energies.tolist(),
        "frequencies_Ha": frequencies,
        "amplitudes_real": amplitudes.real.tolist(),
        "amplitudes_imag": amplitudes.imag.tolist(),
        "chi0_real_per_Ha": response.real.tolist(),
        "chi0_imag_per_Ha": response.imag.tolist(),
    }
    print(json.dumps(record, allow_nan=False, separators=(",", ":")))
