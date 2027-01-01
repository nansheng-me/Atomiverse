"""Track Cartesian phonon modes along an ordered path on the CPU."""

import numpy as np
from scipy.optimize import linear_sum_assignment

BLOCK_TOL = 1e-12


def track(masses, eigenvalues, displacements):
    """Return eigenvalues and Cartesian columns in the first frame's order and phases.

    Supply masses per coordinate, squared frequencies (point, mode) and
    M-orthonormal columns (point, coordinate, mode). The anchor must be
    resolved and each matched overlap must have full rank.
    """
    if np.iscomplexobj(masses) or np.iscomplexobj(eigenvalues):
        raise ValueError("masses and squared frequencies must be real")
    masses = np.asarray_chkfinite(masses, dtype=float)
    values = np.asarray_chkfinite(eigenvalues, dtype=float)
    dtype = complex if np.iscomplexobj(displacements) else float
    columns = np.asarray_chkfinite(displacements, dtype=dtype)
    if masses.ndim != 1 or not masses.size or np.any(masses <= 0):
        raise ValueError("supply positive masses per coordinate")
    if values.ndim != 2 or not values.size or columns.shape != (len(values), masses.size, values.shape[1]):
        raise ValueError("supply one displacement column per mode and point")
    if np.any(np.diff(np.sort(values[0])) <= BLOCK_TOL):
        raise ValueError("start at a resolved spectrum")

    scale = np.sqrt(masses)[:, None]
    modes = scale * columns
    count = values.shape[1]
    gram = modes.conj().transpose(0, 2, 1) @ modes
    if not np.allclose(gram, np.eye(count), rtol=0, atol=1e-12):
        raise ValueError("supply M-orthonormal displacement columns")

    tracked = values.copy()
    for step in range(1, len(values)):
        order = np.argsort(values[step])
        spectrum = values[step, order]
        current = modes[step][:, order]
        previous = modes[step - 1]
        overlap = previous.conj().T @ current
        scores = np.abs(overlap) ** 2

        # Compare with the block minimum so a chain of small gaps cannot
        # join modes whose total spread exceeds the resolution.
        blocks = []
        start = 0
        for end in range(1, count + 1):
            if end < count and spectrum[end] - spectrum[start] <= BLOCK_TOL:
                continue
            if end - start > 1:
                block = slice(start, end)
                scores[:, block] = scores[:, block].sum(axis=1, keepdims=True)
                blocks.append(block)
            start = end

        labels, match = linear_sum_assignment(scores, maximize=True)
        tracked[step] = spectrum[match]
        # Equal score columns encode capacity. Their individual matches
        # carry no information about directions inside the block.
        isolated = np.ones(count, dtype=bool)
        for block in blocks:
            incoming = labels[(match >= block.start) & (match < block.stop)]
            left, singular, right_h = np.linalg.svd(overlap[incoming, block].conj().T)
            if singular[-1] <= 1e-12:
                raise ValueError("singular block overlap")
            modes[step][:, incoming] = current[:, block] @ (left @ right_h)
            tracked[step, incoming] = spectrum[block]
            isolated[incoming] = False

        diagonal = overlap[labels[isolated], match[isolated]]
        magnitude = np.abs(diagonal)
        if np.any(magnitude <= 1e-12):
            raise ValueError("singular mode overlap")
        modes[step][:, isolated] = current[:, match[isolated]] * (diagonal.conj() / magnitude)

    return tracked, modes / scale
