"""Single shot projected silicon Green function; noninteracting only."""

import numpy as np
import sys

sys.path.insert(0, "../dmft92")
from dmft import local_matrix, wannier_h

centres = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) * (
    5.43 / 8 / 0.529177210903
)
gauges = []
bands = []
minimum = 1
for k in range(8):
    with open(f"mesh{k}.dat") as f:
        vol, n, ng = map(float, f.readline().split())
        e = np.fromstring(f.readline(), sep=" ")
        a = np.loadtxt(f)
    assert n == 4 and len(a) == ng
    q = a[:, :3]
    c = a[:, 3::2] + 1j * a[:, 4::2]
    assert abs(c.conj().T @ c - np.eye(4)).max() < 1e-8
    t = np.exp(
        -1j * q @ centres.T - np.sum(q * q, axis=1)[:, None] / (4 * 0.529177210903**2)
    )
    t /= np.linalg.norm(t, axis=0)
    u, s, vh = np.linalg.svd(c.conj().T @ t)
    minimum = min(minimum, float(s.min()))
    assert s.min() > 0.01
    gauges.append(u @ vh)
    bands.append(e)
gauge = np.array(gauges)
bands = np.array(bands)
h = wannier_h(2 * bands, gauge)
z = np.max(bands) * 27.211386 + 0.2 + 1j * np.pi * (2 * np.arange(64) + 1) / 40
gloc, bath = local_matrix(z, h, np.ones(8), np.zeros((64, 4, 4)))
exact = np.mean(1 / (z[:, None, None] - bands * 27.211386), axis=1).sum(axis=1)
err = np.max(abs(gloc.trace(axis1=1, axis2=2) - exact))
print("minimum overlap singular value", minimum, "max trace error /eV", err)
assert err < 1e-10
np.savez(
    "projected.npz",
    h=h,
    gauge=gauge,
    bands_ha=bands,
    z=z,
    gloc=gloc,
    weiss_inverse=bath,
)
