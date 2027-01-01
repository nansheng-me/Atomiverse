"""Independent PySCF determinant expansion for the four-electron model."""

import json
from functools import partial
from types import SimpleNamespace

import numpy as np
import pyscf
from pyscf.fci import cistring, direct_spin1
from pyscf.mp import mp2
from pyscf.scf.hf import dot_eri_dm

check = partial(np.testing.assert_allclose, atol=1e-12, rtol=0, equal_nan=False)


def model():
    """Return canonical energies, chemist's ERIs (both in Hartree) and occupied count."""
    eps = np.array([-1.1, -0.6, 0.2, 0.55, 0.93])
    k, p, q = np.ogrid[:4, : eps.size, : eps.size]
    factors = (((k + 2) * (p + q + 1) + 3 * p * q + 2 * k**2) % 13 - 6) / 60
    return eps, np.einsum("kpq,krs->pqrs", factors, factors), 2


def reference(eps, g, nocc):
    """Compute U, D and the squared first-order norm from determinant coefficients."""
    norb = eps.size
    nelec = (nocc, nocc)
    fock = np.diag(eps)
    h = fock - sum(2 * g[:, :, i, i] - g[:, i, i, :] for i in range(nocc))
    strings = cistring.make_strings(range(norb), nocc)
    np.testing.assert_equal(strings[0], (1 << nocc) - 1)
    occupations = (strings[:, None] >> np.arange(norb)) & 1
    spin_energy = occupations @ eps
    h0 = np.add.outer(spin_energy, spin_energy).ravel()
    np.testing.assert_equal(h0.size, 100)
    addresses, w = direct_spin1.pspace(h, g, norb, nelec, np=h0.size)
    np.testing.assert_array_equal(addresses, np.arange(h0.size))
    w[np.diag_indices(h0.size)] -= h0
    gaps = h0[1:] - h0[0]
    np.testing.assert_array_less(0, gaps)

    c0, c1, c2 = np.zeros((3, h0.size))
    c0[0] = 1
    c1[1:] = -w[1:, 0] / gaps
    c2[1:] = -(w @ c1 - w[0, 0] * c1)[1:] / gaps
    holes = nocc - occupations[:, :nocc].sum(axis=1)
    check(c1[np.add.outer(holes, holes).ravel() == 1], 0)

    links = cistring.gen_linkstr_index(range(norb), nocc, strings)
    rdm = partial(direct_spin1.trans_rdm1, norb=norb, nelec=nelec, link_index=(links, links))
    r00 = rdm(c0, c0)
    check(r00, np.diag(2 * occupations[0]))
    coulomb, exchange = dot_eri_dm(g, r00)
    check(h + coulomb - exchange / 2, fock)
    check(rdm(c0, c1) + rdm(c1, c0), 0)
    norm = c1 @ c1
    unrelaxed = r00 + rdm(c1, c1) - norm * r00
    full = unrelaxed + rdm(c0, c2) + rdm(c2, c0)

    # Independent canonical MP2 check on the same occupied-virtual integrals.
    mp = SimpleNamespace(nmo=norb, nocc=nocc, frozen=None)
    eris = SimpleNamespace(mo_energy=eps, ovov=g[:nocc, nocc:, :nocc, nocc:])
    _, t2 = mp2.kernel(mp, eris=eris)
    check(mp.t1, 0)
    check(unrelaxed, mp2.make_rdm1(mp, t2))
    return unrelaxed, full, norm


if __name__ == "__main__":
    eps, g, nocc = model()
    u, d, norm = reference(eps, g, nocc)
    print(
        json.dumps(
            {
                "pyscf": pyscf.__version__,
                "model": {"energies_Ha": eps.tolist(), "nocc": nocc, "factors": 4},
                "S": norm,
                "U": u.tolist(),
                "D": d.tolist(),
                "trace": {"U": u.trace(), "D": d.trace()},
            },
            allow_nan=False,
        )
    )
