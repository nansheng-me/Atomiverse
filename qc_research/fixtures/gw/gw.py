"""Finite real Gamma-only, spin-restricted diagonal G0W0 with direct RPA screening.

Input eps, chemists' ERI and optional diagonal vxc are Hartree. The first
nocc spatial orbitals are doubly occupied. Pole sums are evaluated directly
on the real axis, without artificial broadening, away from active poles.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def real_array(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f'{name} must be real')
    a = np.asarray(value, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f'nonfinite {name}')
    return a


def modes(eps, eri, o):
    """Return occupied-to-empty energies, direct RPA poles and X+Y amplitudes."""
    gap = (eps[None, o:] - eps[:o, None]).ravel()
    if np.min(gap) <= 0:
        raise ValueError('positive occupied-to-virtual gap required')
    k = eri[:o, o:, :o, o:].reshape(gap.size, gap.size)
    root = np.sqrt(gap)
    m = 4 * root[:, None] * k * root[None, :] + np.diag(gap**2)
    w2, u = np.linalg.eigh((m + m.T) / 2)
    if w2[0] <= 0:
        raise ValueError('direct RPA instability: nonpositive squared frequency')
    omega = np.sqrt(w2)
    xy = root[:, None] * u / np.sqrt(omega)[None, :]
    return gap, omega, xy


def poles(p, eps, eri, o, omega, xy):
    # Spin sum gives two in the spectral residue of the screened interaction.
    d = eri[p, :, :o, o:].reshape(len(eps), -1) @ xy
    energies = eps[:, None] + np.where(np.arange(len(eps)) < o, -1, 1)[:, None] * omega
    return energies, 2 * d**2


def correlation(w, energies, weights):
    """Real correlation self-energy and analytic frequency derivative."""
    active = weights > 0
    if not np.any(active):
        return 0., 0., None
    den = w - energies[active]
    nearest = float(np.min(abs(den)))
    if nearest <= 1e-12:
        raise ValueError(f'on a self-energy pole within 1e-12 Ha at {w:g}')
    return float(np.sum(weights[active] / den)), -float(np.sum(weights[active] / den**2)), nearest


def solve(eps, eri, nocc, vxc=None):
    eps = real_array(eps, 'eps')
    eri = real_array(eri, 'eri')
    if eps.ndim != 1 or eri.shape != (eps.size,) * 4:
        raise ValueError('expected eps[n], eri[n,n,n,n]')
    n = eps.size
    occ = np.asarray(nocc)
    if occ.ndim or not np.issubdtype(occ.dtype, np.integer) or not 0 < int(occ) < n:
        raise ValueError('expected scalar integer 0 < nocc < n')
    o = int(occ)
    if vxc is not None:
        vxc = real_array(vxc, 'vxc')
        if vxc.shape != eps.shape:
            raise ValueError('vxc must contain diagonal elements for all orbitals')
    sym = max(float(np.max(abs(eri - partner))) for partner in
              [eri.swapaxes(0, 1), eri.swapaxes(2, 3), eri.transpose(2, 3, 0, 1)])
    if sym > 1e-9 * max(float(np.max(abs(eri))), 1.):
        raise ValueError(f'chemist ERI symmetry violated: max difference {sym:g} Ha')
    gap, omega, xy = modes(eps, eri, o)
    rows = []
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        for p, w in enumerate(eps):
            sx = -float(np.trace(eri[p, :o, :o, p]))
            energy, weight = poles(p, eps, eri, o, omega, xy)
            sc, deriv, nearest = correlation(w, energy, weight)
            z = 1. / (1. - deriv)
            row = dict(index=p, occupied=p < o, eps_Ha=float(w), sigma_x_Ha=sx,
                       sigma_c_Ha=sc, sigma_xc_Ha=sx + sc, dsigma_c_dw=deriv, Z=z,
                       nearest_active_pole_Ha=nearest)
            if vxc is not None:
                change = z * (sx + sc - float(vxc[p]))
                row.update(vxc_Ha=float(vxc[p]), linear_shift_Ha=change,
                           linear_energy_Ha=float(w) + change)
            rows.append(row)
    result = dict(method='finite Gamma real closed-shell diagonal G0W0 / direct RPA',
                  n=n, nocc=o, ntrans=len(gap), min_gap_Ha=float(min(gap)),
                  max_eri_symmetry_error_Ha=sym, rpa_omega_Ha=omega.tolist(),
                  linearized=vxc is not None, orbitals=rows)
    if vxc is not None:
        result['linear_gap_fixed_occupations_Ha'] = (
            min(r['linear_energy_Ha'] for r in rows[o:]) -
            max(r['linear_energy_Ha'] for r in rows[:o]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        result = solve(data['eps'], data['eri'], data['nocc'], data.get('vxc'))
    with args.input.open('rb') as f:
        result['input_sha256'] = hashlib.file_digest(f, 'sha256').hexdigest()
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(output + '\n')
    else:
        print(output)


if __name__ == '__main__':
    main()
