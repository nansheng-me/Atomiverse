"""Matsubara DMFT building blocks. Use eV and orthonormal orbitals throughout."""
import numpy as np


def wannier_h(eigenvalues_ry, gauge):
    """Bloch columns times gauge gives Wannier-gauge Bloch orbitals."""
    e = np.asarray(eigenvalues_ry)
    u = np.asarray(gauge)
    if (e.ndim != 2 or not np.isrealobj(e) or not np.isfinite(e).all()
            or u.shape != (*e.shape, e.shape[1])):
        raise ValueError("expected finite real (k,band) and square gauge per k")
    adj = u.conj().swapaxes(-1, -2)
    if not np.allclose(adj @ u, np.eye(e.shape[1]), atol=1e-10, rtol=0):
        raise ValueError("nonunitary gauge")
    return adj @ ((13.605693 * e[:, :, None]) * u)


def normalize(weights, n):
    w = np.asarray(weights, float)
    if w.shape != (n,) or np.any(w < 0) or not 0 < w.sum() < np.inf:
        raise ValueError("invalid k weights")
    return w / w.sum()


def local_matrix(z, hk, weights, sigma):
    """Full correlated subspace. z includes mu. Returns G_loc, Weiss inverse."""
    h = np.asarray(hk)
    if (h.ndim != 3 or h.shape[1] != h.shape[2]
            or not np.isfinite(h).all()
            or not np.allclose(h, h.conj().transpose(0, 2, 1), atol=1e-11, rtol=0)):
        raise ValueError("expected Hermitian H(k)")
    w = normalize(weights, len(h))
    if sigma.shape != (len(z), *h.shape[1:]):
        raise ValueError("bad self-energy dimensions")
    eye = np.eye(h.shape[-1])
    g = np.array([np.einsum("k,kij->ij", w, np.linalg.inv(x*eye-h-s))
                  for x, s in zip(z, sigma)])
    return g, np.linalg.inv(g) + sigma


def fk_half(iw, energies, weights, u, mix=0.55, tol=1e-11, steps=500):
    """Homogeneous, particle-hole symmetric spinless Falicov-Kimball DMFT.

    Static occupation fixed at 1/2. Hartree shift U/2 absorbed into mu.
    """
    e = np.asarray(energies, float)
    w = normalize(weights, len(e))
    if not (0 < mix <= 1 and u >= 0 and tol > 0 and np.all(iw.imag > 0)
            and np.all(iw.real == 0) and np.isfinite(iw).all() and np.isfinite(e).all()):
        raise ValueError("invalid controls or Matsubara grid")
    unique, index = np.unique(e, return_inverse=True)
    totals = np.bincount(index, weights=w)
    if (not np.allclose(unique, -unique[::-1], atol=1e-12, rtol=0)
            or not np.allclose(totals, totals[::-1], atol=1e-12, rtol=0)):
        raise ValueError("requires symmetric DOS")
    delta = np.zeros_like(iw, dtype=complex)
    history = []
    for _ in range(steps):
        weiss_inv = iw - delta
        gimp = 0.5/(weiss_inv-u/2) + 0.5/(weiss_inv+u/2)
        sigma = weiss_inv - 1/gimp
        gloc = (1/((iw-sigma)[:, None] - e)) @ w
        target = iw - sigma - 1/gloc
        err = max(abs(target - delta))
        mismatch = max(abs(gloc - gimp))
        if not np.isfinite([err, mismatch]).all() or np.max(target.imag) > 1e-10:
            raise ArithmeticError("nonfinite or noncausal bath")
        history.append((float(err), float(mismatch)))
        if err < tol and mismatch < tol:
            return gloc, sigma, delta, history
        delta += mix*(target-delta)
    raise RuntimeError("bath did not converge")


def anderson_ed(iw, beta, u, bath, hopping):
    """Finite-temperature spinful Anderson impurity, shifted interaction.

    One interacting orbital at zero, U(nup-1/2)(ndown-1/2).
    Up to three noninteracting, spin-degenerate bath sites. Real hopping.
    """
    if len(bath) != len(hopping) or len(bath) > 3 or beta <= 0:
        raise ValueError("invalid finite bath or temperature")
    size = 1 << (2*(1+len(bath)))
    def annihilation(j):
        c = np.zeros((size, size))
        for state in range(size):
            if state & (1 << j):
                phase = (state & ((1 << j)-1)).bit_count()
                c[state ^ (1 << j), state] = (-1)**phase
        return c
    d = [annihilation(s) for s in range(2)]
    nu, nd = (op.T @ op for op in d)
    half = 0.5*np.eye(size)
    h = u*(nu-half) @ (nd-half)
    for m, (eps, v) in enumerate(zip(bath, hopping), 1):
        for spin in range(2):
            b = annihilation(2*m+spin)
            h += eps*(b.T@b) + v*(d[spin].T@b + b.T@d[spin])
    levels, vec = np.linalg.eigh(h)
    p = np.exp(-beta*(levels-levels.min()))
    p /= p.sum()
    strength = abs(vec.T @ d[0] @ vec)**2 * (p[:, None]+p)
    diff = levels[:, None]-levels
    return np.array([(strength/(x+diff)).sum() for x in iw])


def two_site_dmft(u, hopping=1., beta=160., tol=1e-9, steps=250):
    """Low-temperature metallic branch, Potthoff two-site condition V²=t²Z.

    Bath energy is zero by symmetry. Estimate dSigma/dz by extrapolating
    Sigma(iw)/(iw) quadratically to zero from the first three frequencies.
    This closure enforces one moment, not a pointwise hybridization match.
    """
    if not (0 <= u < 6*hopping and beta > 0 and tol > 0):
        raise ValueError("requires a metallic branch and positive beta, tolerance")
    iw = 1j*np.pi*(2*np.arange(3)+1)/beta
    v2 = hopping**2
    for step in range(1, steps+1):
        g = anderson_ed(iw, beta, u, [0.], [np.sqrt(v2)])
        sigma = iw - v2/iw - 1/g
        slope = np.polynomial.polynomial.polyfit(iw.imag**2, (sigma/iw).real, 2)[0]
        z = 1/(1-slope)
        if not 0 < z <= 1+tol:
            raise ArithmeticError("nonphysical quasiparticle weight")
        target = hopping**2*z
        if abs(target-v2) < tol:
            return float(z), float(v2), step
        v2 = target
    raise RuntimeError("two-site moment condition did not converge")
