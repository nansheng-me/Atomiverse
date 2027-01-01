"""Thermal occupations of a shifted Anderson impurity with one bath orbital."""

from math import isfinite
from numbers import Real

import numpy as np


def impurity_density(beta, u, epsilon_b, v):
    """Return dimensionless (total impurity density, double occupancy) at mu=0.

    beta is positive in inverse eV. The shifted interaction u, bath energy
    epsilon_b and real hopping v are in eV. All charge sectors contribute.
    """
    parameters = (beta, u, epsilon_b, v)
    if not all(isinstance(x, Real) and not isinstance(x, bool) and isfinite(x) for x in parameters):
        raise ValueError("expected finite real parameters")
    beta, u, epsilon_b, v = map(float, parameters)
    if beta <= 0:
        raise ValueError("beta must be positive")

    # For one spin, hopping mixes only the middle states of (empty, d, b, db).
    # Remove the bath ground energy before adding a possibly much smaller U.
    bath = np.array([0.0, 0.0, epsilon_b, epsilon_b])
    block = np.diag(bath - bath.min())
    block[1, 2] = block[2, 1] = v
    identity = np.eye(4)
    h = np.kron(block, identity) + np.kron(identity, block)
    occupied = np.array([0.0, 1.0, 0.0, 1.0])
    number = np.add.outer(occupied, occupied).ravel()
    pair = np.outer(occupied, occupied).ravel()
    # Remove the common interaction energy before resolving small hopping splittings.
    interaction = u * (pair - 0.5 * number + 0.25)
    h[np.diag_indices(16)] += interaction - interaction.min()

    # Resolve mixing within the low-energy cluster at its own energy scale.
    # The largest gap separates it from the states left unchanged in the trace.
    levels, states = np.linalg.eigh(h)
    split = np.argmax(np.diff(levels)) + 1
    low = states[:, :split]
    _, rotation = np.linalg.eigh(low.T @ (h @ low))
    states[:, :split] = low @ rotation

    # Rayleigh quotients resolve weak hopping shifts before beta magnifies roundoff.
    energies = np.sum(states * (h @ states), axis=0)
    weights = np.exp(-beta * (energies - energies.min()))
    partition = weights.sum()
    if not 0 < partition < np.inf:
        raise ArithmeticError("invalid thermal normalization")
    probabilities = states**2 @ (weights / partition)
    return float(probabilities @ number), float(probabilities @ pair)
