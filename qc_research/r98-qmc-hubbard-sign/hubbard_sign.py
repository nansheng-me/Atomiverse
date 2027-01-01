"""CPU determinant weights at zero shifted chemical potential for three slices."""

from typing import NamedTuple

import numpy as np


class FieldWeights(NamedTuple):
    """One row per field, with spin columns ordered (+, -)."""

    spin_sign: np.ndarray
    spin_logabs: np.ndarray

    @property
    def sign(self):
        """Sign of the two-spin weight, including zero."""
        return self.spin_sign.prod(axis=1)

    @property
    def logabs(self):
        """Natural log of the absolute weight without the common HS factor."""
        return self.spin_logabs.sum(axis=1)


def field_weights(adjacency, fields):
    """Evaluate (batch, 3, sites) Ising fields in chronological order on a unit graph."""
    graph = np.asarray(adjacency)
    if (
        graph.ndim != 2
        or not len(graph)
        or not np.isrealobj(graph)
        or not np.array_equal(graph, graph.T)
        or graph.diagonal().any()
        or not ((graph == 0) | (graph == 1)).all()
    ):
        raise ValueError("Expected symmetric unit adjacency with zero diagonal")
    fields = np.asarray(fields)
    if (
        fields.ndim != 3
        or fields.shape[1:] != (3, len(graph))
        or not np.isrealobj(fields)
        or not ((fields == -1) | (fields == 1)).all()
    ):
        raise ValueError("Expected +/-1 fields of shape (batch, 3, sites)")

    levels, vectors = np.linalg.eigh(graph.astype(np.float64))
    # Scale each block row by R = 2^(-max(A, 0)) in the kinetic eigenbasis.
    positive = np.maximum(levels, 0)
    scale = (vectors * np.exp2(-positive)) @ vectors.T
    kinetic = (vectors * np.exp2(np.minimum(levels, 0))) @ vectors.T  # R T
    log_shift = 3 * np.log(2) * positive.sum()

    # Elimination gives det(I + B3 B2 B1) before scaling, with B_l = T D_l.
    n = len(graph)
    matrix = np.zeros((len(fields), 2, 3 * n, 3 * n))
    blocks = matrix.reshape(len(fields), 2, 3, n, 3, n)
    spins = np.array([[1], [-1]])
    for layer, factor in enumerate((-1, -1, 1)):
        diagonal = np.where(fields[:, layer, None, :] == spins, 8.0, 0.125)
        blocks[:, :, layer, :, layer, :] = scale
        blocks[:, :, (layer + 1) % 3, :, layer, :] = kinetic * (factor * diagonal)[..., None, :]
    sign, logabs = np.linalg.slogdet(matrix)
    return FieldWeights(sign, logabs + log_shift)
