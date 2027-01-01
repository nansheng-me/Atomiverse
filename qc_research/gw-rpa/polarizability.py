"""Independent-particle response on a uniform periodic ring."""

import numpy as np


def polarizability(energies, nocc, shift, amplitudes, frequencies):
    """Return per-cell complex chi0[f,P,Q] in inverse Hartree on the CPU.

    energies[k,band] and the real vector frequencies are in Hartree. The first
    nocc bands are doubly occupied. Dimensionless amplitudes[k,P,i,a] connect
    occupied i at k to virtual a at (k + shift) modulo the mesh size.
    """
    if np.iscomplexobj(energies) or np.iscomplexobj(frequencies):
        raise ValueError("energies and imaginary-axis frequency coordinates must be real")
    energies = np.asarray_chkfinite(energies, dtype=np.float64)
    frequencies = np.asarray_chkfinite(frequencies, dtype=np.float64)
    amplitudes = np.asarray_chkfinite(amplitudes, dtype=np.complex128, order="C")
    if energies.ndim != 2 or not energies.size or frequencies.ndim != 1 or not frequencies.size:
        raise ValueError("expected nonempty energies[k,band] and frequencies[f]")
    nk, nbands = energies.shape
    if not isinstance(nocc, int | np.integer) or isinstance(nocc, bool) or not 0 < nocc < nbands:
        raise ValueError("nocc must be an integer between zero and the band count, exclusively")
    if not isinstance(shift, int | np.integer) or isinstance(shift, bool):
        raise ValueError("shift must be an integer mesh displacement")
    nocc = int(nocc)
    shift = int(shift)
    if amplitudes.ndim != 4 or not amplitudes.size:
        raise ValueError("expected nonempty amplitudes[k,P,i,a]")
    naux = amplitudes.shape[1]
    if amplitudes.shape != (nk, naux, nocc, nbands - nocc):
        raise ValueError("amplitude dimensions must match the mesh and occupied and virtual bands")

    response = np.zeros((frequencies.size, naux, naux), dtype=np.complex128)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for k, block in enumerate(amplitudes):
            j = (k + shift) % nk
            gaps = (energies[j, None, nocc:] - energies[k, :nocc, None]).ravel()
            if gaps.min() <= 0:
                raise ValueError("positive occupied-to-virtual gaps required at this shift")
            factors = block.reshape(naux, -1)
            adjoint = factors.conj().T
            numerator = (-4.0 / nk) * gaps
            squared = gaps * gaps
            for f, u in enumerate(frequencies):
                weights = numerator / (squared + u * u)
                response[f] += (factors * weights) @ adjoint
    return response
