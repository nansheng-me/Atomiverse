"""Spectral reference for the four projected silicon orbitals, independent of dense inversion."""

import json
from pathlib import Path

import numpy as np

ARCHIVE = Path(__file__).resolve().parents[1] / "fixtures" / "projected.npz"
EV_PER_HA = 27.211386
BETA = 40.0


def eigensystem():
    """Read only the Hartree bands and the band-to-orbital gauge."""
    with np.load(ARCHIVE, allow_pickle=False) as data:
        bands, gauge = data["bands_ha"], data["gauge"]
    if bands.shape != (8, 4) or not np.isrealobj(bands) or not np.isfinite(bands).all():
        raise ValueError("Expected eight sets of four finite real bands")
    if gauge.shape != (8, 4, 4) or not np.isfinite(gauge).all():
        raise ValueError("Expected eight finite 4 by 4 gauges")
    if np.max(np.abs(gauge.conj().transpose(0, 2, 1) @ gauge - np.eye(4))) > 1e-12:
        raise ValueError("Nonunitary orbital gauge")
    return bands, gauge


def frequencies(energies):
    """Six fresh complex energies in eV including the chemical potential once."""
    matsubara = (2 * np.array([64, 93, 127]) + 1) * np.pi / BETA
    return energies.max() + 0.2 + 1j * np.r_[0.19, 1.37, 5.23, matsubara]


def spectral(z, energies, gauge):
    """Return G(z) and M0 through M2 from equal-weight band projectors in the supplied basis."""
    nk, orbitals = energies.shape
    poles = energies.ravel()
    rows = gauge.reshape(-1, orbitals)
    projectors = rows.conj()[:, :, None] * rows[:, None, :]
    residues = projectors.reshape(poles.size, -1) / nk
    green = (1 / (z[:, None] - poles)) @ residues
    moments = np.stack((np.ones_like(poles), poles, poles**2)) @ residues
    return green.reshape(len(z), orbitals, orbitals), moments.reshape(3, orbitals, orbitals)


if __name__ == "__main__":
    bands, gauge = eigensystem()
    energies = EV_PER_HA * bands
    z = frequencies(energies)
    green, moments = spectral(z, energies, gauge)
    record = {"units": {"z": "eV", "green": "eV^-1", "moments": ["1", "eV", "eV^2"]}}
    for name, values in (("z", z), ("green", green), ("moments", moments)):
        record[name] = np.stack((values.real, values.imag), axis=-1).tolist()
    print(json.dumps(record, allow_nan=False))
