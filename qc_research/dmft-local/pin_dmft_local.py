"""Offline spectral reference for the noninteracting local Green function trace."""

import json
from pathlib import Path

import numpy as np

ARCHIVE = Path(__file__).resolve().parents[1] / "fixtures" / "projected.npz"
MULTIPLICITIES = (8, 1, 2, 3, 4, 5, 6, 0)
ATOL = 1e-10
FREE_ATOL = 1e-13


def pole_trace(bands_ha, z, multiplicities):
    """Sum all band poles per k at complex energies z (eV), returning the weighted trace in 1/eV."""
    energies = np.ascontiguousarray(bands_ha) * 27.211386
    total = sum(multiplicities)
    trace = np.empty(len(z), dtype=np.complex128)
    block_size = 64
    for start in range(0, len(z), block_size):
        block = slice(start, start + block_size)
        poles = 1 / (z[block, None, None] - energies)
        trace[block] = poles.sum(axis=-1) @ multiplicities / total
    return trace


if __name__ == "__main__":
    with np.load(ARCHIVE, allow_pickle=False) as data:
        trace = pole_trace(data["bands_ha"], data["z"], MULTIPLICITIES)
    record = {
        "feature": "dmft-local",
        "archive": ARCHIVE.name,
        "input_units": {"bands_ha": "Ha", "z": "eV"},
        "multiplicities": MULTIPLICITIES,
        "trace_per_eV": np.stack((trace.real, trace.imag), axis=-1).tolist(),
        "atol_per_eV": ATOL,
        "rtol": 0,
        "free_level_at_i_per_eV": [0, -1],
        "free_atol_per_eV": FREE_ATOL,
    }
    print(json.dumps(record, allow_nan=False))
