#!/usr/bin/env python3
"""Emit full-mesh Lehmann responses and cross-check the symmetric one with PySCF."""

import json

import numpy as np
import pyscf
from pyscf.pbc.gw.krgw_ac import get_rho_response


def model(size):
    """Return energies[k, band] in Ha and spinors[k, site, band] in the time-reversal gauge."""
    theta = 2 * np.pi * np.arange(size) / size
    energies = np.column_stack((-0.5 + 0.1 * np.cos(theta), 0.75 + 0.2 * np.cos(theta)))
    phase = np.exp(1j * (theta + 0.4 * np.sin(theta)))
    spinors = np.ones((size, 2, 2), dtype=complex)
    spinors[:, 1, 0] = phase
    spinors[:, 1, 1] = -phase
    return energies, spinors / np.sqrt(2)


def directed_response(energies, spinors, frequencies):
    """Sum both transition directions without assuming time reversal, in Ha^-1."""
    size = len(energies)
    occupations = (1, 0)
    response = np.zeros((size, len(frequencies), 2, 2), dtype=complex)
    for q in range(size):
        for k in range(size):
            j = (k + q) % size
            for n, fn in enumerate(occupations):
                for m, fm in enumerate(occupations):
                    if fn == fm:
                        continue
                    density = spinors[k, :, n].conj() * spinors[j, :, m]
                    residue = np.outer(density, density.conj())
                    denominator = 1j * frequencies + energies[k, n] - energies[j, m]
                    response[q] += (2 / size) * (fn - fm) * residue / denominator[:, None, None]
    return response


def pyscf_response(energies, spinors, frequencies):
    """Contract unit density vertices on the full symmetric mesh (Zhu and Chan, Eq. 24)."""
    size = len(energies)
    response = np.empty((size, len(frequencies), 2, 2), dtype=complex)
    for q in range(size):
        # PySCF uses -k + j + kL = 0 modulo reciprocal vectors, so kL = -q.
        kidx = (np.arange(size) + q) % size
        vertices = spinors[:, :, 0].conj() * spinors[kidx, :, 1]
        lia = np.ascontiguousarray(vertices[:, :, None, None], dtype=np.complex128)
        for index, u in enumerate(frequencies):
            response[q, index] = get_rho_response(u, energies, lia, kidx)
    return response


if __name__ == "__main__":
    energies, spinors = model(6)
    frequencies = np.array([0.0, 0.3, 1.2])
    symmetric = directed_response(energies, spinors, frequencies)
    reference = pyscf_response(energies, spinors, frequencies)
    np.testing.assert_allclose(symmetric, reference, atol=1e-12, rtol=0, equal_nan=False)

    shifted = energies.copy()
    shifted[5, 1] += 0.25
    broken = directed_response(shifted, spinors, frequencies)
    record = {
        "pyscf_version": pyscf.__version__,
        "pyscf_max_error_Ha_inv": np.max(np.abs(symmetric - reference)),
        "q": list(range(len(energies))),
        "u_Ha": frequencies.tolist(),
        "energies_Ha": energies.tolist(),
        "shifted_energies_Ha": shifted.tolist(),
        "response_axes": ["q", "u", "site", "site_prime"],
        "static_change_Ha_inv": (broken - symmetric)[0, 0, 0, 0].real,
    }
    for name, values in (("spinors", spinors), ("symmetric_Ha_inv", symmetric), ("broken_Ha_inv", broken)):
        record[name] = {"real": values.real.tolist(), "imag": values.imag.tolist()}
    print(json.dumps(record, allow_nan=False))
