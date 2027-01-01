"""Block action of TDA kernels from a separately computed dense W and ERIs."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from bse import EV, real


def operator(e, m, v, w, spin, block=2):
    """Build the action only. (ia) is flattened with fastest index a."""
    e, v, w = map(real, (e, v, w))
    if (e.ndim != 1 or not 0 < m < e.size or v.shape != (e.size,)*4 or
            w.shape != v.shape or spin not in ("singlet", "triplet") or block < 1):
        raise ValueError("invalid band space, spin or block size")
    gaps = e[None, m:] - e[:m, None]
    if np.min(gaps) <= 0:
        raise ValueError("occupied/empty overlap")
    for tensor in (v, w):
        for permutation in ((1,0,2,3), (0,1,3,2), (2,3,0,1)):
            if not np.allclose(tensor, tensor.transpose(permutation), atol=1e-10, rtol=0):
                raise ValueError("non-Hermitian pair tensor")

    def apply(x):
        c = x.reshape(gaps.shape)
        y = gaps*c
        for start in range(0, m, block):
            rows = slice(start, min(m, start+block))
            y[rows] -= np.einsum("ijab,jb->ia", w[rows,:m,m:,m:], c)
            if spin == "singlet":
                y[rows] += 2*np.einsum("iajb,jb->ia", v[rows,m:,:m,m:], c)
        return y.ravel()

    return LinearOperator((gaps.size,)*2, matvec=apply, rmatvec=apply, dtype=float)


def lowest(op, count, seed=92):
    if not 0 < count < op.shape[0]:
        raise ValueError("invalid root count")
    start = np.random.default_rng(seed).normal(size=op.shape[0])
    en, c = eigsh(op, k=count, which="SA", tol=1e-12, v0=start)
    order = np.argsort(en)
    en, c = en[order], c[:,order]
    residual = np.linalg.norm(op@c - c*en, axis=0)
    return en, c, residual


def screen(eps, m, eri):
    """Dense screening in ordered pairs via Dyson. No TDA matrix here."""
    n = len(eps)
    p = np.zeros((n, n))
    p[:m, m:] = -2/(eps[None,m:]-eps[:m,None])
    p[m:,:m] = p[:m,m:].T
    v = eri.reshape(n*n,n*n)
    return np.linalg.solve(np.eye(n*n)-v*p.ravel(), v).reshape(eri.shape)


def compare_si():
    path = Path("../si.npz")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as f:
        v, m, eps = f["eri"], int(f["nocc"]), f["eps"]
    gw = json.loads(Path("../gw/si_gw.json").read_text())
    if (not gw["linearized"] or gw["input_sha256"] != digest or
            [item["index"] for item in gw["orbitals"]] != list(range(len(eps)))):
        raise ValueError("GW source mismatch")
    qp = np.array([item["linear_energy_Ha"] for item in gw["orbitals"]])
    w = screen(eps, m, v)
    result = {"input_sha256": digest}
    for mode, e in (("ks", eps), ("qp", qp)):
        meta = json.loads(Path("si_"+mode+".json").read_text())
        if meta["input_sha256"] != digest or meta["diagonal"] != mode.upper():
            raise ValueError("screening source mismatch")
        with np.load("si_"+mode+".npz") as data:
            # NPZ members are lazy. Never load h_singlet or h_triplet.
            screening_error = float(np.max(abs(w-data["w"])))
            if not screening_error < 1e-11:
                raise ArithmeticError("static screening mismatch")
            result[mode+"_screening_error_Ha"] = screening_error
            for spin in ("singlet","triplet"):
                op = operator(e,m,v,w,spin)
                en, c, res = lowest(op, 6)
                ref = data[spin][:6]
                err = max(abs(en - ref))
                orth = np.linalg.norm(c.T@c-np.eye(6))
                if not (err < 1e-10 and max(res) < 1e-10 and orth < 1e-10):
                    raise ArithmeticError((mode,spin,err,max(res),orth))
                result[mode+"_"+spin] = {
                    "lowest_eV": float(en[0]*EV),
                    "lowest_error_eV": float(abs(en[0]-ref[0])*EV),
                    "max_six_error_eV": float(err*EV),
                    "max_residual_norm_Ha": float(max(res)),
                    "orthogonality_error": float(orth)}
    return result


if __name__ == "__main__":
    print(json.dumps(compare_si(), indent=2, allow_nan=False))
