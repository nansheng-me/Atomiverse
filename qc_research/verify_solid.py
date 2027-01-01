"""One shared frozen silicon input, two diagonal prescriptions, plus independent local projection."""

import json
import os
import subprocess
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import shutil
import tempfile

import numpy as np
from fixtures.dmft.dmft import local_matrix, wannier_h

folder = tempfile.TemporaryDirectory()
source = Path(__file__).resolve().parent / "fixtures"
for name in ["gw", "bse", "dmft"]:
    shutil.copytree(source / name, Path(folder.name) / name)
for name in ["si.npz", "projected.npz"]:
    shutil.copy(source / name, folder.name)
os.chdir(folder.name)


def run(script, *args, reject=None):
    p = subprocess.run(
        [sys.executable, "-B", script, "si.npz", *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if reject:
        if not p.returncode or reject not in p.stderr:
            raise RuntimeError("bad input not rejected as expected")
    elif p.returncode:
        raise RuntimeError(p.stderr)


def err(x, y):
    np.testing.assert_allclose(x, y, atol=1.0e-10, rtol=0)
    return float(np.max(abs(x - y)))


run("gw/gw.py", "--out", "gw.json")
run("bse/bse.py", "--out", "ks")
run("bse/bse.py", "--out", "qp", "--qp", "gw.json")
gw = json.loads(Path("gw.json").read_text())
qp = np.array([r["linear_energy_Ha"] for r in gw["orbitals"]])
res = {}
with np.load("si.npz") as f:
    eps, v, m = f["eps"], f["eri"], int(f["nocc"])
n = len(eps)
idx = np.array([(i, a) for i in range(m) for a in range(m, n)])
i, a = idx.T
bare = v.reshape(n * n, n * n)
pol = np.zeros(n * n)
pol[i * n + a] = -4 / (eps[a] - eps[i])
screen = np.linalg.solve(np.eye(n * n) - bare * pol, bare).reshape(v.shape)
for mode, energies in [("ks", eps), ("qp", qp)]:
    with np.load(mode + ".npz") as f:
        res[mode + "_screen_Ha"] = err(f["w"], screen)
        for spin in ["singlet", "triplet"]:
            ref = np.array(
                [
                    [
                        (energies[b] - energies[j]) * int((j, b) == (k, c))
                        - screen[j, k, b, c]
                        + (2 * v[j, b, k, c] if spin == "singlet" else 0)
                        for k, c in idx
                    ]
                    for j, b in idx
                ]
            )
            res[mode + "_" + spin + "_Ha"] = err(f[spin], np.linalg.eigvalsh(ref))
for key, msg in [("hash", "same input"), ("indices", "orbital order mismatch")]:
    bad = json.loads(Path("gw.json").read_text())
    if key == "hash":
        bad["input_sha256"] = "0" * 64
    else:
        bad["orbitals"].reverse()
    Path("invalid.json").write_text(json.dumps(bad))
    run("bse/bse.py", "--out", "invalid", "--qp", "invalid.json", reject=msg)
    Path("invalid.json").unlink()
with np.load("projected.npz") as f:
    bands, u, z = f["bands_ha"], f["gauge"], f["z"]
    h = wannier_h(2 * bands, u)
    res["H_eV"] = err(h, f["h"])
    g, winv = local_matrix(z, h, np.ones(len(h)), np.zeros_like(f["gloc"]))
    exact = np.einsum(
        "kai,fka,kaj->fij", u.conj(), 1 / (z[:, None, None] - bands * 27.211386), u
    ) / len(h)
    res["local_inv_eV"] = err(g, exact)
    res["weiss_eV"] = err(winv, np.linalg.inv(exact))
    res["frozen_G"] = err(g, f["gloc"])
    res["frozen_weiss"] = err(winv, f["weiss_inverse"])
Path("residuals.json").write_text(json.dumps(res, indent=2, allow_nan=False))
print(res)

os.chdir(source.parent)
folder.cleanup()
