"""Independent scalar MP2 references for binary64 inputs. Emit one JSON record per case."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

RTOL = 2e-15
K = Fraction(5, 16)  # (01|01) in fixtures/gw/test_gw.py, two_levels
TWO_LEVELS = {
    "unit_gap": (-0.5, 0.5),
    "small_gap": (0.0, 2.0**-20),
    "tiny_gap": (0.0, 2.0**-40),
    "one_step": (1.0, 1.0 + 2.0**-52),
}
REJECTED = {
    "zero_gap": ((1.0, 1.0), 1),
    "interior_zero": ((0.5, -1.0, 2.0, 0.5, 1.0), 2),
    "inverted": ((0.5, -1.0, 2.0, 0.25, 1.0), 2),
}
ASYMMETRIC = (1.0, 0.75, 1.0 + 2.0**-51, 1.5, 1.0 + 2.0**-52)


def reference(eps, nocc):
    """Enumerate ordered doubles from exact occupied and virtual pair energies."""
    energies = [Fraction(float(x)) for x in eps]
    occupied, virtual = energies[:nocc], energies[nocc:]
    if any(a <= i for i in occupied for a in virtual):
        raise ValueError("nonpositive excitation gap")
    result = np.empty((nocc, nocc, len(virtual), len(virtual)))
    for i, j, a, b in np.ndindex(result.shape):
        result[i, j, a, b] = float((occupied[i] + occupied[j]) - (virtual[a] + virtual[b]))
    return result


def two_level(eps):
    """Return D (Ha), t (dimensionless) and correlation energy (Ha) for a single pair."""
    gap = Fraction(eps[1]) - Fraction(eps[0])
    if gap <= 0:
        raise ValueError("nonpositive excitation gap")
    return float(-2 * gap), float(-K / (2 * gap)), float(-(K**2) / (2 * gap))


def silicon():
    """Read the immutable silicon spectrum and partition."""
    with np.load(Path(__file__).resolve().parents[1] / "fixtures" / "si.npz") as data:
        return data["eps"], int(data["nocc"])


if __name__ == "__main__":
    for name, pair in TWO_LEVELS.items():
        d, t, energy = two_level(pair)
        row = {
            "case": name,
            "eps_Ha": pair,
            "nocc": 1,
            "K_Ha": float(K),
            "D_0000_Ha": d,
            "t_0000": t,
            "E_corr_Ha": energy,
            "atol": 0,
            "rtol_D": 0,
            "rtol_t_E": RTOL,
        }
        print(json.dumps(row, allow_nan=False))

    for name, (eps, nocc), rtol in (("asymmetric", (ASYMMETRIC, 2), 0), ("silicon", silicon(), RTOL)):
        row = {
            "case": name,
            "eps_Ha": list(eps),
            "nocc": nocc,
            "axes": "ijab",
            "D_Ha": reference(eps, nocc).tolist(),
            "atol_Ha": 0,
            "rtol_D": rtol,
        }
        print(json.dumps(row, allow_nan=False))

    for name, (eps, nocc) in REJECTED.items():
        print(json.dumps({"case": name, "eps_Ha": eps, "nocc": nocc, "reject": "ValueError"}))
