"""Static screened attraction in the resonant periodic transition basis."""

import numpy as np


def direct_kernel(occupied, empty, screened, total_momentum):
    """Return K in Ha, ordered (k, occupied band, empty band), last index fastest.

    Coefficients have shape (k, site, band) in an orthonormal site basis.
    screened[q, s, t] is the unnormalized negative-exponent Fourier transform
    of the static interaction in Ha. The integer total momentum shifts electrons.
    """
    occ = np.asarray_chkfinite(occupied, dtype=np.complex128)
    vir = np.asarray_chkfinite(empty, dtype=np.complex128)
    w = np.asarray_chkfinite(screened, dtype=np.complex128)
    if occ.ndim != 3 or vir.ndim != 3 or occ.shape[:2] != vir.shape[:2] or not occ.size or not vir.size:
        raise ValueError("expected nonempty (k, site, band) coefficients with matching meshes and sites")
    nk, sites, no = occ.shape
    nv = vir.shape[2]
    if w.shape != (nk, sites, sites):
        raise ValueError("expected screened interaction of shape (nk, sites, sites)")
    if isinstance(total_momentum, bool) or not isinstance(total_momentum, (int, np.integer)):
        raise TypeError("total momentum must be an integer mesh shift")

    k = np.arange(nk)
    w_conj = w.conj()
    if not np.allclose(w, w_conj.swapaxes(1, 2), atol=1e-12, rtol=0):
        raise ValueError("each screened block must be Hermitian")
    if not np.allclose(w[-k], w_conj, atol=1e-12, rtol=0):
        raise ValueError("screened blocks must obey reciprocal conjugacy")

    # Put sites last so each batch of band pairs is a stack of dense matrices.
    holes = np.ascontiguousarray(occ.swapaxes(1, 2))
    electrons = np.roll(np.ascontiguousarray(vir.swapaxes(1, 2)), -int(total_momentum), axis=0)
    bra_e = electrons.conj()
    ket_h = holes.conj()
    kernel = np.empty((nk, no, nv, nk, no, nv), dtype=np.complex128)
    for q, block in enumerate(w):
        kp = (k - q) % nk
        e = (bra_e[:, :, None] * electrons[kp, None]).reshape(nk, -1, sites)
        h = (holes[:, :, None] * ket_h[kp, None]).reshape(nk, -1, sites)
        # Conjugations are already in the pair densities. Only transpose h.
        pairs = e @ ((block / -nk) @ h.swapaxes(1, 2))
        kernel[k, :, :, kp] = pairs.reshape(nk, nv, nv, no, no).transpose(0, 3, 1, 4, 2)
    return kernel.reshape(nk * no * nv, -1)
