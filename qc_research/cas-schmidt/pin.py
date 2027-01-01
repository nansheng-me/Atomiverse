"""Independent spatial-cut reference using a full site tensor and NumPy's xGESDD."""

import json
import platform

import numpy as np

CAPS = (0, 1, 2, 3, 4, 20)
STATES = {
    "determinant": {(3, 0): 1},
    "pair": {(1, 2): 1, (2, 1): -1},
    "sectors": {(1, 0, 2, 0): 3, (0, 1, 0, 2): 1, (3, 0, 0, 0): 2},
    "complex": {
        (1, 0, 2, 0): 1 + 2j,
        (1, 0, 0, 2): 3j,
        (0, 1, 2, 0): -2,
        (0, 1, 0, 2): 1 - 1j,
        (0, 0, 3, 0): 1,
    },
    "cutoff": {(3, 0): 1, (1, 2): 2e-12, (2, 1): 5e-13},
}


def dense_schmidt(state, cut, caps):
    """Replay a small, unscaled input directly in the full Fock basis."""
    sites = len(next(iter(state)))
    tensor = np.zeros((4,) * sites, dtype=np.complex128)
    for occupation, value in state.items():
        tensor[occupation] = value
    tensor /= np.linalg.norm(tensor)
    matrix = tensor.reshape(4**cut, 4 ** (sites - cut))
    singular = np.linalg.svd(matrix, compute_uv=False)
    squares = singular**2
    total = squares.sum()
    np.testing.assert_allclose(total, 1.0, atol=1e-12, rtol=0, equal_nan=False)
    return int(np.count_nonzero(singular > 1e-12)), [float(squares[cap:].sum() / total) for cap in caps]


if __name__ == "__main__":
    for name, state in STATES.items():
        for cut in range(1, len(next(iter(state)))):
            rank, weights = dense_schmidt(state, cut, CAPS)
            record = {
                "case": name,
                "cut": cut,
                "caps": CAPS,
                "rank": rank,
                "weights": weights,
                "cutoff": 1e-12,
                "atol": 1e-12,
                "rtol": 0,
                "python": platform.python_version(),
                "numpy": np.__version__,
            }
            print(json.dumps(record, allow_nan=False))
