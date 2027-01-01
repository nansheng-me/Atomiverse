"""Independent dense tensor products in left-to-right site order."""

from functools import reduce
from operator import matmul

import numpy as np

_PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.diag([1, -1]).astype(complex),
}


def _tensor(word):
    return reduce(np.kron, map(_PAULI.__getitem__, word))


BONDS = tuple(_tensor(word) for word in ("XXIIII", "IYYIII", "IIZZII", "IIIXXI", "IIIIYY", "ZIIIIZ"))
H = -sum(j * bond for j, bond in zip((1, 0.75, 1.25) * 2, BONDS, strict=True))
W = _tensor("YZXYZX")
H_Y = H + _tensor("YIIIII") / 8
H_X = H + _tensor("XIIIII") / 8


def commutator_norm(matrix):
    """Return the Frobenius norm of the dense commutator with W."""
    return float(np.linalg.norm(matrix @ W - W @ matrix, ord="fro"))


if __name__ == "__main__":
    print("ordered product", np.linalg.norm(W - reduce(matmul, BONDS), ord="fro"))
    print("Hermiticity", np.linalg.norm(W - W.conj().T, ord="fro"))
    print("involution", np.linalg.norm(W @ W - np.eye(64), ord="fro"))
    print("trace", W.trace())
    print("bond commutators", [commutator_norm(bond) for bond in BONDS])
    print("H, H + Y0/8, H + X0/8", [commutator_norm(a) for a in (H, H_Y, H_X)])
