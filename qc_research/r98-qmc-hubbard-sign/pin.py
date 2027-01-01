"""Exact spinless Fock traces for three Ising slices on a square or triangle."""

from fractions import Fraction
from itertools import product

import numpy as np


def exact_traces(sites):
    """Return all chronological fields and their (+, -) spin traces as fractions."""
    if sites not in (3, 4):
        raise ValueError("The kinetic polynomials require a triangle or square")
    size = 1 << sites
    occupations = (np.arange(size)[:, None] >> np.arange(sites)) & 1
    hopping = np.zeros((size, size), dtype=np.int64)
    for state, i in product(range(size), range(sites)):
        j = (i + 1) % sites
        if occupations[state, i] != occupations[state, j]:
            between = occupations[state, min(i, j) + 1 : max(i, j)]
            hopping[state ^ (1 << i) ^ (1 << j), state] = (-1) ** between.sum()

    # Interpolate 2**H on each spectrum, keeping a common denominator.
    identity = np.eye(size, dtype=np.int64)
    if sites == 4:
        denominator = 32
        kinetic = 32 * identity + 30 * hopping + 9 * (hopping @ hopping)
    else:
        denominator = 12
        kinetic = 12 * identity
        number = occupations.sum(axis=1)
        for count, constant, slope in ((1, 20, 14), (2, 17, 7)):
            rows = number == count
            kinetic[rows] = constant * identity[rows] + slope * hopping[rows]

    # Each rescaled column gains at most 8**sites. Bound all partial sums.
    norm = int(np.abs(kinetic).sum(axis=1).max())
    if size * (norm * 8**sites) ** 3 >= 2**63:
        raise OverflowError("Fock trace could exceed signed int64")

    fields = np.array(list(product((-1, 1), repeat=3 * sites))).reshape(-1, 3, sites)
    exponents = fields @ occupations.T
    traces = np.empty((len(fields), 2), dtype=object)
    for column, powers in enumerate((exponents, -exponents)):
        minimum = powers.min(axis=2)
        multipliers = 8 ** (powers - minimum[:, :, None])
        slices = kinetic * multipliers[:, :, None, :]
        numerators = np.einsum("bij,bji->b", slices[:, 2] @ slices[:, 1], slices[:, 0])
        traces[:, column] = [
            Fraction(int(value), denominator**3 * 8 ** int(-shift))
            for value, shift in zip(numerators, minimum.sum(axis=1), strict=True)
        ]
    return fields, traces


if __name__ == "__main__":
    for n in (4, 3):
        fields, traces = exact_traces(n)
        weights = traces.prod(axis=1)
        print(
            n,
            "sites, fields",
            len(fields),
            "negative",
            sum(weights < 0),
            "zero",
            sum(weights == 0),
            "minimum",
            min(weights),
        )
        if n == 3:
            witness = [[1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
            index = fields.tolist().index(witness)
            print("Triangle d+, d-, W", *traces[index], weights[index])
