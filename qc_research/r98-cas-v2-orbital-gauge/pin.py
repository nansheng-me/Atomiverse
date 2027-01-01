#!/usr/bin/env python3
"""Compare fixed-population Hubbard eigenstates with fresh FCI solves in two orbital gauges."""

import json
from math import comb, cos, sin, sqrt
from typing import NamedTuple

import numpy as np
import pyscf
from numpy.testing import assert_allclose
from pyscf import ao2mo, fci


class Chain(NamedTuple):
    epsilon: tuple[float, ...]
    hopping: tuple[float, ...]
    repulsion: tuple[float, ...]
    rotations: tuple[tuple[int, int, float], ...]


DIMER = Chain((0.0, 0.0), (1.0,), (3.0, 3.0), ((0, 1, 0.37),))
FOUR_SITES = Chain(
    (-0.30, 0.10, 0.25, -0.05),
    (0.80, 0.55, 0.70),
    (1.60, 2.00, 1.30, 1.90),
    (*DIMER.rotations, (1, 2, -0.53), (2, 3, 0.29), (3, 0, -0.41)),
)
ATOL = 1e-11


class SiteState(NamedTuple):
    energy: float
    gap: float
    ci: np.ndarray
    hamiltonian: np.ndarray
    interaction: np.ndarray

    @property
    def w(self):
        return self.interaction @ np.square(self.ci)


def site_solution(chain):
    """Solve the half-filled chain in ascending bit order, beta index fastest."""
    m = len(chain.epsilon)
    bits = np.array([i for i in range(1 << m) if i.bit_count() == m // 2])
    occupations = (bits[:, None] >> np.arange(m)) & 1
    kinetic = np.diag(occupations @ np.asarray(chain.epsilon, dtype=float))
    flips = bits[:, None] ^ bits
    for i, hopping in enumerate(chain.hopping):
        # Adjacent sites have no intervening fermions of this spin.
        kinetic[flips == (3 << i)] = -hopping
    interaction = ((occupations * chain.repulsion) @ occupations.T).ravel()
    eye = np.eye(len(bits))
    hamiltonian = np.kron(kinetic, eye) + np.kron(eye, kinetic) + np.diag(interaction)
    levels, states = np.linalg.eigh(hamiltonian)
    return SiteState(levels[0], levels[1] - levels[0], states[:, 0], hamiltonian, interaction)


def orbital_rotation(chain):
    """Return columns of the rotated orbitals in the site basis."""
    rotation = np.eye(len(chain.epsilon))
    for i, j, theta in chain.rotations:
        c, s = cos(theta), sin(theta)
        rotation[:, [i, j]] = rotation[:, [i, j]] @ [[c, -s], [s, c]]
    return rotation


def solve_gauge(chain, rotation, site):
    """Solve for two roots and compare the lower one to the independent site state."""
    m = len(chain.epsilon)
    nelec = (m // 2, m // 2)
    hop = np.diag(chain.hopping, 1)
    h = rotation.T @ (np.diag(chain.epsilon) - hop - hop.T) @ rotation
    g = np.zeros((m,) * 4)
    i = np.arange(m)
    g[i, i, i, i] = chain.repulsion
    eri = ao2mo.incore.full(g, rotation, compact=False)
    energies, roots = fci.direct_spin1.kernel(h, eri, m, nelec, nroots=2, pspace_size=comb(m, m // 2) ** 2)
    ci = roots[0]
    gap = energies[1] - energies[0]
    if not gap > 1e-6:
        raise AssertionError(f"Unresolved ground state: gap {gap} Ha")
    spin_squared, _ = fci.spin_op.spin_square0(ci, m, nelec)
    gamma, pair = fci.direct_spin1.make_rdm12(ci, m, nelec, reorder=True)
    w = 0.5 * np.einsum("pqrs,pqrs", eri, pair)
    energy_rdm = np.einsum("pq,qp", h, gamma) + w
    contraction = np.einsum("pqrr->pq", pair) - (m - 1) * gamma.T
    lifted = fci.addons.transform_ci_for_orbital_rotation(ci, m, nelec, rotation.T).ravel()
    overlap = abs(site.ci @ lifted)
    residual = np.linalg.norm(site.hamiltonian @ lifted - energies[0] * lifted)
    lifted_w = site.interaction @ np.square(lifted)
    site_w = site.w
    assert_allclose(
        [energies[0], gap, w, energy_rdm, energy_rdm - energies[0], lifted_w, residual],
        [site.energy, site.gap, site_w, site.energy, 0, site_w, 0],
        atol=ATOL,
        rtol=0,
        equal_nan=False,
        err_msg="Energy, gap, interaction, closure or site residual (Ha)",
    )
    assert_allclose([spin_squared, overlap, np.trace(gamma)], [0, 1, m], atol=ATOL, rtol=0)
    assert_allclose(contraction, 0, atol=ATOL, rtol=0)
    result = {
        "energy_ha": energies[0],
        "gap_ha": gap,
        "w_ha": w,
        "rdm_energy_ha": energy_rdm,
        "spin_squared": spin_squared,
        "trace": np.trace(gamma),
        "contraction_error": np.max(abs(contraction)),
        "overlap": overlap,
        "residual_ha": residual,
        "lifted_w_ha": lifted_w,
        "wrong_g_error_ha": abs(0.5 * np.einsum("pqrs,pqrs", g, pair) - site_w),
    }
    return result, gamma, pair


def check_chain(chain):
    """Check both gauges, including full tensor covariance and a mismatched interaction."""
    m = len(chain.epsilon)
    site = site_solution(chain)
    if chain == DIMER:
        u, t = chain.repulsion[0], chain.hopping[0]
        delta = sqrt(u**2 + 16 * t**2)
        assert_allclose([site.energy, site.w], [(u - delta) / 2, u * (1 - u / delta) / 2], atol=ATOL, rtol=0)
    r = orbital_rotation(chain)
    assert_allclose(r.T @ r, np.eye(m), atol=ATOL, rtol=0)
    identity, gamma, pair = solve_gauge(chain, np.eye(m), site)
    rotated, gamma_r, pair_r = solve_gauge(chain, r, site)
    assert_allclose(gamma_r, r.T @ gamma @ r, atol=ATOL, rtol=0, equal_nan=False)
    pair_expected = np.einsum("pqrs,pa,qb,rc,sd->abcd", pair, r, r, r, r, optimize=True)
    assert_allclose(pair_r, pair_expected, atol=ATOL, rtol=0, equal_nan=False)
    assert_allclose(identity["wrong_g_error_ha"], 0, atol=ATOL, rtol=0)
    for key in ("energy_ha", "w_ha", "rdm_energy_ha", "lifted_w_ha"):
        assert_allclose(rotated[key], identity[key], atol=ATOL, rtol=0, equal_nan=False, err_msg=key)
    if not rotated["wrong_g_error_ha"] > 1e-3:
        raise AssertionError("Unrotated interaction failed to expose a gauge mismatch")
    return {
        "sites": m,
        "site": {"energy_ha": site.energy, "w_ha": site.w, "gap_ha": site.gap},
        "identity": identity,
        "rotated": rotated,
    }


if __name__ == "__main__":
    record = {"pyscf": pyscf.__version__, "cases": [check_chain(c) for c in (DIMER, FOUR_SITES)]}
    print(json.dumps(record, allow_nan=False))
