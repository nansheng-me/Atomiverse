"""Static, spin-restricted, real-orbital TDA-BSE for a finite Gamma-point model."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

EV = 27.211386245988


def real(a):
    a = np.asarray(a)
    if not np.isrealobj(a) or not np.isfinite(a).all():
        raise ValueError("inputs must be real and finite")
    return a.astype(float, copy=False)


def solve(eps, eri, nocc, qp=None):
    """Return all excitations, eigenvectors (columns) and kernels, in Hartree."""
    eps, v = real(eps), real(eri)
    if (eps.ndim != 1 or v.shape != (eps.size,)*4 or np.ndim(nocc)
            or np.asarray(nocc).dtype.kind not in "iu" or not 0 < nocc < eps.size):
        raise ValueError("expected eps[n], eri[n,n,n,n], 0<nocc<n")
    n = eps.size
    m = int(nocc)
    e = eps if qp is None else real(qp)
    if e.shape != eps.shape:
        raise ValueError("qp must supply one orbital energy per band")
    symmetry = max(float(np.max(abs(v-r))) for r in
                   (v.swapaxes(0, 1), v.swapaxes(2, 3), v.transpose(2, 3, 0, 1)))
    if symmetry > 1e-9:
        raise ValueError(f"chemist ERI symmetry defect {symmetry:.3g} Ha")
    i, a = np.repeat(np.arange(m), n-m), np.tile(np.arange(m, n), m)
    gap = eps[a]-eps[i]
    diag = e[a]-e[i]
    if min(gap.min(), diag.min()) <= 0:
        raise ValueError("positive occupied-to-empty gaps required")

    # Spin factor 2 and both time orderings give static P=-4/gap.
    # Reduce the inverse to the transition-density basis via Woodbury.
    ov = v[i, a].reshape(len(i), n*n)
    exchange = ov[:, i*n+a]
    metric = np.diag(gap/4) + exchange
    l = np.linalg.cholesky(metric)
    b = np.linalg.solve(l, ov)
    w = v - (b.T @ b).reshape(v.shape)
    direct = w[i[:, None], i, a[:, None], a]
    ht = np.diag(diag)-direct
    hs = ht+2*exchange
    et, ct = np.linalg.eigh(ht)
    es, cs = np.linalg.eigh(hs)
    return dict(ks_gap=gap.min(), reference_gap=diag.min(),
                i=i, a=a, w=w, singlet=es, triplet=et,
                singlet_vectors=cs, triplet_vectors=ct,
                h_singlet=hs, h_triplet=ht, eri_symmetry_error=symmetry)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="?", default="../si.npz")
    p.add_argument("--out", default="si_ks", help="prefix for JSON and NPZ")
    p.add_argument("--qp", help="QP energies in Ha as .npy or .npz with key qp or gw.py JSON")
    args = p.parse_args()
    digest = hashlib.sha256(Path(args.input).read_bytes()).hexdigest()
    qp = None
    if args.qp:
        if Path(args.qp).suffix == ".json":
            gw = json.loads(Path(args.qp).read_text())
            if not gw["linearized"] or gw["input_sha256"] != digest:
                raise ValueError("expected linearized GW result from the same input")
            rows = gw["orbitals"]
            if [row["index"] for row in rows] != list(range(len(rows))):
                raise ValueError("GW orbital order mismatch")
            qp = [row["linear_energy_Ha"] for row in rows]
        elif Path(args.qp).suffix == ".npz":
            with np.load(args.qp, allow_pickle=False) as f:
                qp = f["qp"]
        else:
            qp = np.load(args.qp, allow_pickle=False)
    with np.load(args.input, allow_pickle=False) as f:
        r = solve(f["eps"], f["eri"], f["nocc"], qp)
    mode = "KS" if qp is None else "QP"
    summary = dict(input=args.input, input_sha256=digest, qp_input=args.qp, diagonal=mode,
                   screening="KS static direct RPA", approximation="Gamma only, real TDA",
                   transitions=len(r["i"]), ks_gap_eV=float(r["ks_gap"]*EV),
                   reference_gap_eV=float(r["reference_gap"]*EV),
                   eri_symmetry_error_Ha=r["eri_symmetry_error"])
    for spin in ("singlet", "triplet"):
        en = r[spin]
        c = r[spin+"_vectors"]
        h = r["h_"+spin]
        summary[spin] = dict(lowest_eV=float(en[0]*EV),
                             gap_minus_lowest_eV=float((r["reference_gap"]-en[0])*EV),
                             first_10_eV=(en[:10]*EV).tolist(),
                             nonpositive_count=int(np.count_nonzero(en <= 0)),
                             max_residual_Ha=float(abs(h@c-c*en).max()))
    text = json.dumps(summary, indent=2, allow_nan=False)
    np.savez(args.out+".npz", **r, diagonal=mode)
    Path(args.out+".json").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
