#!/usr/bin/env python3
"""Print independent spin-orbital RDM pins using real PySCF FCI transitions."""

import json

import numpy as np
import pyscf
from pyscf.fci import cistring, direct_spin1


def reference(modes, particles, amplitudes):
    """Embed physical modes in the formal alpha sector and leave beta empty."""
    sector = (particles, 0)
    strings = cistring.make_strings(range(modes), particles)
    ci = np.array([amplitudes.get(int(mask), 0) for mask in strings], dtype=np.complex128)
    x = np.ascontiguousarray(ci.real[:, None])
    y = np.ascontiguousarray(ci.imag[:, None])
    links = (
        cistring.gen_linkstr_index(range(modes), particles, strings),
        cistring.gen_linkstr_index(range(modes), 0),
    )
    xx = direct_spin1.make_rdm12(x, modes, sector, link_index=links, reorder=True)
    yy = direct_spin1.make_rdm12(y, modes, sector, link_index=links, reorder=True)
    xy = direct_spin1.trans_rdm12(x, y, modes, sector, link_index=links, reorder=True)
    yx = direct_spin1.trans_rdm12(y, x, modes, sector, link_index=links, reorder=True)
    dm1, dm2 = (a + b + 1j * (c - d) for a, b, c, d in zip(xx, yy, xy, yx, strict=True))
    return dm1.T, dm2.transpose(0, 2, 1, 3)


def entries(tensor):
    """List all nonzeros in row-major index order."""
    return [
        [*map(int, index), tensor[index].real.item(), tensor[index].imag.item()]
        for index in zip(*np.nonzero(tensor), strict=True)
    ]


if __name__ == "__main__":
    for name, state in (
        ("slater", {0b100101: 1}),
        ("correlated", {0b000111: 1 / 3, 0b011001: 2j / 3, 0b100110: -2j / 3}),
    ):
        one, two = reference(6, 3, state)
        print(
            json.dumps(
                {
                    "pyscf": pyscf.__version__,
                    "case": name,
                    "modes": 6,
                    "particles": 3,
                    "basis": "ascending creation order, low bit = mode 0",
                    "state": [[mask, c.real, c.imag] for mask, c in state.items()],
                    "format": "indices followed by real, imaginary. Omitted entries are zero.",
                    "gamma[p,r] = <a+_p a_r>": entries(one),
                    "Gamma[p,q,r,s] = <a+_p a+_q a_s a_r>": entries(two),
                }
            )
        )
