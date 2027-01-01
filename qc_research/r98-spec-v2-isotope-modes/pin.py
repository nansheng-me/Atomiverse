"""Offline internal-coordinate and PySCF references for the specified force field."""

import json
import math
import platform

import numpy as np
import pyscf
import scipy
from modes import ANGLE_DEG, FIELD, OXYGEN, RADIUS, D, H, water
from pyscf import gto
from pyscf.data import nist
from pyscf.hessian.thermo import harmonic_analysis

LABELS = ("bend", "symmetric stretch", "antisymmetric stretch")


def analytic(m, field=FIELD):
    """Squared frequencies for equal terminals in LABELS order, even at a crossing."""
    theta = math.radians(ANGLE_DEG)
    c, s = math.cos(theta), math.sin(theta)
    symmetric, antisymmetric, bend = field
    a11 = symmetric * (1 / m + (1 + c) / OXYGEN)
    a22 = antisymmetric * (1 / m + (1 - c) / OXYGEN)
    a33 = bend * (2 / m + 2 * (1 - c) / OXYGEN)
    a13 = -math.sqrt(2 * symmetric * bend) * s / OXYGEN
    split = math.hypot(a11 - a33, 2 * a13)
    return np.array([(a11 + a33 - split) / 2, (a11 + a33 + split) / 2, a22])


def pyscf_modes(xyz, masses, hessian):
    """Return PySCF wavenumbers and Cartesian columns in oxygen-first order."""
    mol = gto.M(atom=list(zip("OHH", xyz, strict=True)), unit="Bohr", verbose=0)
    result = harmonic_analysis(mol, hessian.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3), mass=np.asarray(masses))
    cm = result["freq_wavenumber"]
    if result["freq_error"] or cm.shape != (3,) or not np.isrealobj(cm) or not np.all(np.isfinite(cm) & (cm > 0)):
        raise ValueError("PySCF did not return three real positive frequencies")
    return cm, result["norm_mode"].reshape(3, 9).T


if __name__ == "__main__":
    factor = math.sqrt(nist.HARTREE2J / (nist.ATOMIC_MASS * nist.BOHR_SI**2)) / (200 * math.pi * nist.LIGHT_SPEED_SI)
    h, d = (factor * np.sqrt(analytic(m)) for m in (H, D))
    xyz, _, k = water()
    checks = {}
    for name, masses in {"H2O": (OXYGEN, H, H), "D2O": (OXYGEN, D, D), "HDO": (OXYGEN, H, D)}.items():
        cm, _ = pyscf_modes(xyz, masses, k)
        checks[name] = cm.tolist()
    np.testing.assert_allclose([checks["H2O"], checks["D2O"]], [h, d], rtol=0, atol=1e-7)
    print(
        json.dumps(
            {
                "versions": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "scipy": scipy.__version__,
                    "pyscf": pyscf.__version__,
                },
                "radius_bohr": RADIUS,
                "angle_deg": ANGLE_DEG,
                "masses_u_O_H_D": [OXYGEN, H, D],
                "field_Eh_bohr-2": FIELD,
                "SI": {
                    "Eh_J": nist.HARTREE2J,
                    "u_kg": nist.ATOMIC_MASS,
                    "bohr_m": nist.BOHR_SI,
                    "c_m_s": nist.LIGHT_SPEED_SI,
                },
                "labels": LABELS,
                "H_cm-1": h.tolist(),
                "D_cm-1": d.tolist(),
                "redshift_cm-1": (h - d).tolist(),
                "D_over_H": (d / h).tolist(),
                "pyscf_cm-1": checks,
            },
            allow_nan=False,
        )
    )
