"""Independent full-space exchange and reduced-density reference."""

import json

import numpy as np
import scipy
from scipy.linalg import eigh

_CUT = 4


def reference():
    """Compute the absolute energies and lost probabilities for the central cut."""
    bonds = [1.0, 0.7] * (_CUT - 1) + [1.0]
    dim = 2**_CUT
    swap = np.eye(4)[[0, 2, 1, 3]]
    exchange = swap / 2 - np.eye(4) / 4
    np.testing.assert_allclose(eigh(exchange, eigvals_only=True), [-0.75, 0.25, 0.25, 0.25], rtol=0, atol=1e-14)
    h = np.zeros((dim**2, dim**2), order="F")
    for i, coupling in enumerate(bonds):
        left = np.kron(np.eye(2**i), coupling * exchange)
        h += np.kron(left, np.eye(2 ** (len(bonds) - 1 - i)))

    energies, vectors = eigh(h, subset_by_index=[0, 1], driver="evr")
    ground = vectors[:, 0]
    gap = energies[1] - energies[0]
    residual = np.linalg.norm(h @ ground - energies[0] * ground)
    if not (gap > 1e-8 and residual <= 1e-11):
        raise ValueError(f"Unresolved ground state: {gap=}, {residual=}")
    np.testing.assert_allclose(ground @ ground, 1, rtol=0, atol=1e-12)

    c = ground.reshape(dim, dim)
    weights, basis = eigh(c @ c.T)
    weights, basis = weights[::-1], basis[:, ::-1]
    np.testing.assert_allclose(weights.sum(), 1, rtol=0, atol=1e-12)
    rows = []
    for rank in (1, 4, 7, dim):
        if rank < weights.size and not weights[rank - 1] - weights[rank] > 1e-8:
            raise ValueError(f"Unresolved density spectrum at rank {rank}")
        q = basis[:, :rank]
        projected = (q @ (q.T @ c)).ravel()
        norm_sq = projected @ projected
        discarded = weights[rank:].sum()
        np.testing.assert_allclose(norm_sq + discarded, 1, rtol=0, atol=1e-12)
        rows.append(
            {
                "rank": rank,
                "energy": projected @ h @ projected / norm_sq,
                "discarded": discarded,
            }
        )
    return {
        "model": "open spin-1/2 Heisenberg chain, hbar=1",
        "bonds": bonds,
        "cut_after": _CUT,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "ground_energy": energies[0],
        "gap": gap,
        "residual": residual,
        "truncations": rows,
    }


if __name__ == "__main__":
    print(json.dumps(reference(), allow_nan=False))
