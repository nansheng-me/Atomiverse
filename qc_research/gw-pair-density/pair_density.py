"""Complex periodic transition densities from finite plane-wave expansions."""

import numpy as np

_SPATIAL = (-3, -2, -1)


def _labels(values, lower, upper):
    labels = np.asarray(values)
    if labels.ndim != 2 or labels.shape[1] != 3 or not len(labels) or labels.dtype.kind not in "iu":
        raise ValueError("expected a nonempty array of integer Miller triples")
    if np.any(labels < lower) or np.any(labels > upper):
        raise ValueError("Miller triples outside the signed mesh")
    labels = labels.astype(np.intp, copy=False)
    if len(np.unique(labels, axis=0)) != len(labels):
        raise ValueError("duplicate Miller triples")
    return labels


def _synthesize(labels, coefficients, mesh):
    bands = np.asarray(coefficients, dtype=np.complex128)
    if bands.ndim != 2 or not len(bands) or bands.shape[1] != len(labels) or not np.isfinite(bands).all():
        raise ValueError("expected finite coefficients of shape (bands, number of Miller triples)")
    grid = np.zeros((len(bands), *mesh), dtype=np.complex128)
    # Negative indices already address H mod mesh in natural FFT order.
    grid[:, *labels.T] = bands
    return np.fft.ifftn(grid, axes=_SPATIAL, norm="forward", out=grid)


def pair_density(h, bra, k, ket, g, mesh):
    """Return dimensionless complex128 rho[i, a, G] for the requested signed triples.

    The rows of bra and ket hold periodic coefficients on supports h and k
    at the initial momentum and the unfolded final momentum, respectively.
    All labels and all differences k - h must fit the signed FFT mesh.
    """
    mesh = np.asarray(mesh)
    if mesh.shape != (3,) or mesh.dtype.kind not in "iu" or np.any(mesh <= 0) or mesh.max() > np.iinfo(np.intp).max:
        raise ValueError("expected three positive integer mesh dimensions")
    mesh = mesh.astype(np.intp, copy=False)
    lower, upper = -(mesh // 2), (mesh - 1) // 2
    h = _labels(h, lower, upper)
    k = _labels(k, lower, upper)
    g = _labels(g, lower, upper)
    if np.any(k.min(axis=0) - h.max(axis=0) < lower) or np.any(k.max(axis=0) - h.min(axis=0) > upper):
        raise ValueError("mesh would alias a ket minus bra difference")

    left = _synthesize(h, bra, mesh)
    right = _synthesize(k, ket, mesh)
    rho = np.empty((len(left), len(right), len(g)), dtype=np.complex128)
    block = np.empty_like(right)
    for i, wave in enumerate(left):
        np.multiply(wave.conj(), right, out=block)
        np.fft.fftn(block, axes=_SPATIAL, norm="forward", out=block)
        rho[i] = block[:, *g.T]
    return rho
