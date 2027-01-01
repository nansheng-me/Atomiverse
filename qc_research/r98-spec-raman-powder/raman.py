"""CPU powder averages for static, symmetric Raman derivatives."""

import numpy as np

# Fixed length convention of PySCF 2.15.1, pyscf/data/nist.py.
BOHR_ANGSTROM = 0.52917721092


def _invariants(tensors):
    """Return the mean derivative, squared anisotropy and 45 times VV."""
    a = np.trace(tensors, axis1=1, axis2=2) / 3
    traceless = tensors - a[:, None, None] * np.eye(3)
    gamma2 = 1.5 * np.einsum("mij,mij->m", traceless, traceless)
    return a, gamma2, 45 * a**2 + 4 * gamma2


def powder(derivatives, *, length_unit="bohr"):
    """Return mode arrays a, gamma2, VV, VH, S and polarized rho at 90 degrees.

    Input shape is (modes, 3, 3) in bohr²/√u. Output a uses length_unit²/√u
    and squared observables use length_unit⁴/u. Choose 'bohr' or 'angstrom'.
    The dimensionless rho is independent of output units even if the
    intensities underflow. Only a zero tensor gives NaN for rho.
    """
    if np.iscomplexobj(derivatives):
        raise ValueError("Static Raman derivatives must be real")
    tensors = np.asarray_chkfinite(derivatives, dtype=np.float64, order="C")
    if tensors.ndim != 3 or tensors.shape[1:] != (3, 3):
        raise ValueError("Expected derivatives of shape (modes, 3, 3)")
    scale = np.max(np.abs(tensors), axis=(1, 2))
    tolerance = 16 * np.finfo(float).eps * scale
    if np.any(np.abs(tensors - tensors.swapaxes(1, 2)) > tolerance[:, None, None]):
        raise ValueError("Raman derivatives must be symmetric")

    # The common squared scale cancels in rho, even when it would underflow.
    normalized = tensors / np.where(scale > 0, scale, 1)[:, None, None]
    _, anisotropy, denominator = _invariants(normalized)
    rho = np.divide(3 * anisotropy, denominator, out=np.full_like(scale, np.nan), where=scale > 0)

    if length_unit == "angstrom":
        tensors = tensors * BOHR_ANGSTROM**2
    elif length_unit != "bohr":
        raise ValueError("Choose length_unit='bohr' or 'angstrom'")

    a, gamma2, parallel = _invariants(tensors)
    return {
        "a": a,
        "gamma2": gamma2,
        "VV": parallel / 45,
        "VH": gamma2 / 15,
        "S": parallel + 3 * gamma2,
        "rho": rho,
    }
