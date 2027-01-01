"""Independent sitewise projection with PySCF phases and Pauli matrices."""

import json

import numpy as np
from pyscf import lib
from pyscf.pbc import gto


def dense_scattering(q, phases, moments):
    """Project each moment for one reflection before applying its site phase."""
    projector = np.eye(3) - np.outer(q, q) / (q @ q)
    transverse = phases @ (moments @ projector)
    amplitude = np.einsum("k,kij->ij", transverse, lib.PauliMatrices)
    return transverse, np.vdot(transverse, transverse).real, np.abs(amplitude) ** 2


if __name__ == "__main__":
    cell = gto.M(a=4 * np.eye(3), atom="H 0 0 0; H -1 0 1", unit="Bohr", basis="sto-3g", verbose=0)
    indices = np.array([[0, 0, 1], [0, 0, -1], [1, 2, 2], [0, 0, 2], [0, 0, 4]])
    vectors = np.pi / 2 * indices
    for hkl, q, phases in zip(indices, vectors, cell.get_SI(Gv=vectors).T, strict=True):
        for case, moments in (
            ("mixed", np.array([[1, 0, 2], [0, 1, -1]])),
            ("longitudinal", np.array([q, -2 * q])),
            ("equal_x", np.array([[1, 0, 0], [1, 0, 0]])),
        ):
            transverse, intensity, channels = dense_scattering(q, phases, moments)
            print(
                json.dumps(
                    {
                        "hkl": hkl.tolist(),
                        "case": case,
                        "T": np.column_stack((transverse.real, transverse.imag)).tolist(),
                        "I": intensity,
                        "channels": channels.tolist(),
                    },
                    allow_nan=False,
                )
            )
