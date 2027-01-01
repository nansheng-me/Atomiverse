"""Independent spin and Hamiltonian reference for the two-site Hubbard dimer."""

import json

import numpy as np
import pyscf
from pyscf.fci import direct_spin1, spin_op
from scipy.linalg import block_diag


def reference():
    """Build the full spin spectrum, symmetry projectors and energy blocks."""
    t, u = 0.5, 1.5
    h = np.array([[0.0, -t], [-t, 0.0]])
    eri = np.zeros((2, 2, 2, 2))
    eri[0, 0, 0, 0] = eri[1, 1, 1, 1] = u
    q_blocks, h_blocks = [], []
    for electrons, size in [((2, 0), 1), ((1, 1), 4), ((0, 2), 1)]:
        columns = [spin_op.contract_ss(unit, 2, electrons).ravel() for unit in np.eye(size)]
        q_blocks.append(np.column_stack(columns))
        addresses, block = direct_spin1.pspace(h, eri, 2, electrons, np=size)
        np.testing.assert_array_equal(addresses, np.arange(size))
        h_blocks.append(block)

    q = block_diag(*q_blocks)
    ham = block_diag(*h_blocks)
    values, vectors = np.linalg.eigh(q)
    np.testing.assert_allclose(values, [0, 0, 0, 2, 2, 2], atol=1e-12, rtol=0)
    state = np.eye(6)[2]  # |01>
    mean = state @ q @ state
    result = {
        "pyscf": pyscf.__version__,
        "basis": ["αα", "00", "01", "10", "11", "ββ"],
        "t": t,
        "U": u,
        "Q": q.tolist(),
        "H": ham.tolist(),
        "spin_spectrum": values.tolist(),
        "mean_01": mean,
        "variance_01": state @ q @ q @ state - mean**2,
    }
    operators = {"Q": q}
    for name, basis in [("singlet", vectors[:, :3]), ("triplet", vectors[:, 3:])]:
        projector = basis @ basis.T
        operators[name] = projector
        result[name] = {
            "projector": projector.tolist(),
            "energies": np.linalg.eigvalsh(basis.T @ ham @ basis).tolist(),
            "weight_01": state @ projector @ state,
        }

    field = np.diag([1, 0, 1, -1, 0, -1]) / 8
    for label, matrix in [("commutators", ham), ("field_commutators", ham + field)]:
        result[label] = {name: np.max(np.abs(matrix @ op - op @ matrix)) for name, op in operators.items()}
    return result


if __name__ == "__main__":
    print(json.dumps(reference(), allow_nan=False))
