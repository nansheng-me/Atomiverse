"""Dense spin-flip reference from hand-derived gaps, including dark states."""

import json

import numpy as np

if __name__ == "__main__":
    for q_index, gaps, vertex in (
        (0, [2.0, 2.0, 2.0], 4.0),
        (0, [2.0, 2.0, 2.0], 3.0),
        (1, [1.75, 2.25, 2.50], 4.0),
    ):
        h = np.diag(gaps) - vertex * np.ones((3, 3)) / 6
        energies, vectors = np.linalg.eigh(h)
        weights = vectors.sum(axis=0) ** 2 / 6
        print(
            json.dumps(
                {
                    "q_index": q_index,
                    "gaps_eV": gaps,
                    "J_eV": vertex,
                    "energies_eV": energies.tolist(),
                    "weights": weights.tolist(),
                },
                allow_nan=False,
            )
        )
