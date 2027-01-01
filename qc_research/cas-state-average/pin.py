"""Write independent two-electron pure and ensemble RDM pins to stdout."""

import json

import numpy as np
import pyscf
from pyscf import fci, gto, mcscf


def main():
    u = np.array([3, 4]) / 5
    v = np.array([-4, 3]) / 5
    roots = [np.outer(u, u), (np.outer(u, v) + np.outer(v, u)) / np.sqrt(2)]
    tolerances = {"atol": 1e-12, "rtol": 0, "equal_nan": False}
    vectors = np.reshape(roots, (2, -1))
    np.testing.assert_allclose(vectors @ vectors.T, np.eye(2), **tolerances)

    # An unrun CASCI supplies only the state-average solver interface.
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    mc = mcscf.CASCI(mol, 2, 2)
    mc.fcisolver = fci.direct_spin1.FCISolver(mol)
    weights = [0.75, 0.25]
    solver = mc.state_average(weights).fcisolver
    cases = [
        {"weights": probabilities, "rdm1": one.tolist(), "rdm2": two.tolist()}
        for probabilities, (one, two) in [
            ([1, 0], fci.direct_spin1.make_rdm12(roots[0], 2, (1, 1))),
            ([0, 1], fci.direct_spin1.make_rdm12(roots[1], 2, (1, 1))),
            (weights, solver.make_rdm12(roots, 2, (1, 1))),
        ]
    ]
    pin = {
        "pyscf": pyscf.__version__,
        "convention": "C[alpha,beta], spin-summed <q+ p> and <p+ s+ t q> in pqst order",
        "u": u.tolist(),
        "v": v.tolist(),
        "roots": [c.tolist() for c in roots],
        "cases": cases,
        "tolerances": tolerances,
    }
    print(json.dumps(pin, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
