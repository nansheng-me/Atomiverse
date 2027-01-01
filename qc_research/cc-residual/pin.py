"""Offline H4/STO-3G references from PySCF RCCSD and a dense similarity transform."""

import json
from math import comb

import numpy as np
import pyscf
from pyscf import ao2mo, gto, lib, scf
from pyscf.cc import rccsd
from pyscf.fci import cistring, direct_spin1
from scipy.linalg import expm

ATOL = 1e-10


def dense_projection(h, t1, t2):
    """Use PySCF link signs for both the excitation matrices and the projected bras."""
    o, v = t1.shape
    links = cistring.gen_linkstr_index(range(o + v), o)
    n = len(links)
    one_spin = np.zeros((o, v, n, n))
    for src, moves in enumerate(links):
        for a, i, dst, sign in moves:
            if i < o <= a:
                one_spin[i, a - o, dst, src] = sign
    eye = np.eye(n)
    excitation = np.kron(one_spin, eye) + np.kron(eye, one_spin)
    cluster = np.einsum("ia,iaxy->xy", t1, excitation)
    cluster += 0.5 * np.einsum("ijab,iaxz,jbzy->xy", t2, excitation, excitation, optimize=True)
    column = (expm(-cluster) @ h @ expm(cluster))[:, 0].reshape(n, n)
    bras = one_spin[..., 0]
    return np.einsum("iax,x->ia", bras, column[:, 0]), np.einsum("iax,jby,xy->ijab", bras, bras, column)


def reference(cc, eris, h, t1, t2):
    """Recover R = D (J - t) from the unshifted update at the supplied state."""
    o = cc.nocc
    d1 = eris.mo_energy[:o, None] - eris.mo_energy[o:]
    d2 = lib.direct_sum("ia,jb->ijab", d1, d1)
    j1, j2 = cc.update_amps(t1, t2, eris)
    r1, r2 = d1 * (j1 - t1), d2 * (j2 - t2)
    dense = dense_projection(h, t1, t2)
    for block, expected in zip((r1, r2), dense, strict=True):
        np.testing.assert_allclose(block, expected, rtol=0, atol=ATOL, equal_nan=False)
    return {
        "t1": t1.tolist(),
        "t2": t2.tolist(),
        "jacobi_projection": [r1.tolist(), r2.tolist()],
        "dense_projection": [block.tolist() for block in dense],
        "by_denominator": [np.max(abs(j1 - t1)), np.max(abs(j2 - t2))],
        "by_gap": [np.max(abs(r)) / -d1.max() for r in (r1, r2)],
    }


def main():
    z = [0.0, 0.74, 2.70, 3.51]
    mol = gto.M(atom=[("H", (0, 0, x)) for x in z], unit="Angstrom", basis="sto-3g", charge=0, spin=0, verbose=0)
    hf = scf.RHF(mol).run(conv_tol=1e-12)
    if not hf.converged:
        raise RuntimeError("RHF did not converge")
    cc = rccsd.RCCSD(hf)
    cc.cc2 = False
    cc.level_shift = 0.0
    cc.conv_tol = 1e-12
    cc.conv_tol_normt = 1e-11
    cc.max_cycle = 200
    eris = cc.ao2mo()
    c = eris.mo_coeff
    h1 = c.T @ hf.get_hcore() @ c
    eri = ao2mo.incore.full(mol.intor("int2e", aosym="s8"), c)
    size = comb(cc.nmo, cc.nocc) ** 2
    addr, h = direct_spin1.pspace(h1, eri, cc.nmo, mol.nelec, np=size)
    np.testing.assert_array_equal(addr, np.arange(size))
    _, t1, t2 = cc.kernel(eris=eris)
    if not cc.converged:
        raise RuntimeError("RCCSD did not converge")
    rng = np.random.default_rng(417)
    singles = rng.normal(scale=0.04, size=t1.shape)
    doubles = rng.normal(scale=0.08, size=t2.shape)
    doubles = (doubles + doubles.transpose(1, 0, 3, 2)) / 2
    data = {
        "pyscf": pyscf.__version__,
        "z_angstrom": z,
        "basis": mol.basis,
        "rhf_tol": hf.conv_tol,
        "energy_tol": cc.conv_tol,
        "amplitude_tol": cc.conv_tol_normt,
        "atol": ATOL,
        "nocc": int(cc.nocc),
        "energies": eris.mo_energy.tolist(),
        "h": h.tolist(),
        "states": {
            "trial": reference(cc, eris, h, singles, doubles),
            "solved": reference(cc, eris, h, t1, t2),
        },
    }
    print(json.dumps(data, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
