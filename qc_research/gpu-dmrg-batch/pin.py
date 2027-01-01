"""Independent scalar packing and per-sector LAPACK reference for the fixed deck."""

import json

import numpy as np
import scipy
from scipy.linalg import svd


def reference():
    """Enumerate the specified layout and solve each original matrix independently."""
    blocks = {
        "left": [[3, 0], [0, 4], [4, 0]],
        "wide": [[1, 2, -1], [0, 3, 2]],
        "right": [[1, 0], [-2, 0], [2, 0]],
        "scalar": [[-7]],
        "pair": [[0, 2], [-2, 0]],
    }
    ids = list(blocks)
    order = [0, 2, 1, 3, 4]
    values = []
    offsets = []
    for i in order:
        offsets.append(len(values))
        for row in blocks[ids[i]]:
            values.extend(row)
    offsets.append(len(values))

    rows, columns, bonds = [0], [0], [0]
    shapes = []
    spectra = {}
    for label, block in blocks.items():
        m, n = len(block), len(block[0])
        shapes.append([m, n])
        rows.append(rows[-1] + m)
        columns.append(columns[-1] + n)
        bonds.append(bonds[-1] + min(m, n))
        _, s, _ = svd(np.asarray(block, dtype=float), full_matrices=False, lapack_driver="gesvd")
        spectra[label] = s.tolist()

    return {
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "atol": 1e-12,
        "rtol": 0,
        "blocks": blocks,
        "ids": ids,
        "shapes": shapes,
        "order": order,
        "inverse": [order.index(i) for i in range(len(ids))],
        "offsets": offsets,
        "values": values,
        "rows": rows,
        "columns": columns,
        "bonds": bonds,
        "spectra": spectra,
    }


if __name__ == "__main__":
    print(json.dumps(reference(), allow_nan=False))
