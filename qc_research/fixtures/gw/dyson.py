"""Dominant diagonal Dyson pole from an auxiliary Hermitian eigenproblem."""

import csv
import numpy as np
from gw import modes, poles, correlation


def roots(eps, eri, o, vxc):
    _, omega, xy = modes(eps, eri, o)
    for p, e in enumerate(eps):
        E, w = poles(p, eps, eri, o, omega, xy)
        h = e - np.trace(eri[p, :o, :o, p]) - vxc[p]
        A = np.diag(np.r_[h, E.ravel()])
        A[1:, 0] = A[0, 1:] = np.sqrt(w.ravel())
        x, U = np.linalg.eigh(A)
        s = U[0] ** 2
        j = np.argmax(s)
        sc, der, _ = correlation(x[j], E, w)
        res = abs(x[j] - h - sc)
        assert (
            abs(s.sum() - 1) < 1e-10
            and abs(x @ s - h) < 1e-10
            and res < 1e-8
            and abs(s[j] - 1 / (1 - der)) < 1e-7
        )
        yield p, x[j], s[j], np.sort(s)[-2], res


if __name__ == "__main__":
    a = np.load("../si.npz")
    rows = list(roots(a["eps"], a["eri"], int(a["nocc"]), a["vxc"]))
    with open("dyson.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["index", "dominant_Ha", "weight", "next_weight", "residual_Ha"]
        )
        writer.writerows(rows)
    qp = np.array([r[1] for r in rows])
    np.save("dominant.npy", qp)
    print("Dominant gap eV", 27.211386 * (min(qp[4:]) - max(qp[:4])))
