"""Independent single-spin Green functions for two limits of the Anderson impurity."""

import json
from typing import NamedTuple

import numpy as np

BETA = 8.0
IW = 1j * (2 * np.arange(8) + 1) * np.pi / BETA
ED_ATOL = 1e-12
SOLVE_ATOL = 1e-13


class Case(NamedTuple):
    name: str
    u: float
    bath: tuple[float, ...]
    hopping: tuple[float, ...]


ATOM = Case("atom", 2.0, (), ())
SPECTATOR = Case("decoupled", 2.0, (-0.5,), (0.0,))
FREE = Case("free", 0.0, (-1.0, 0.5, 1.5), (0.25, -0.5, 0.75))


def reference(case, iw):
    """Return G_up in inverse eV, checking the free resolvent by a separate linear solve."""
    if len(case.bath) != len(case.hopping):
        raise ValueError("Each bath energy requires exactly one hopping amplitude")
    if not any(case.hopping):
        return 0.5 / (iw - case.u / 2) + 0.5 / (iw + case.u / 2)
    if case.u != 0:
        raise ValueError("The analytic limits require zero hopping or zero interaction")

    delta = sum(v**2 / (iw - eps) for eps, v in zip(case.bath, case.hopping, strict=True))
    free = 1 / (iw - delta)

    h = np.diag((0.0, *case.bath))
    h[0, 1:] = h[1:, 0] = case.hopping
    eye = np.eye(len(h))
    column = np.linalg.solve(iw[:, None, None] * eye - h, eye[0])
    np.testing.assert_allclose(free, column[:, 0], rtol=0, atol=SOLVE_ATOL, equal_nan=False)
    return free


if __name__ == "__main__":
    for case in (ATOM, SPECTATOR, FREE):
        g = reference(case, IW)
        record = {
            "case": case.name,
            "method": "two atomic poles" if not any(case.hopping) else "bath elimination and star solve",
            "beta_per_eV": BETA,
            "u_eV": case.u,
            "bath_eV": case.bath,
            "hopping_eV": case.hopping,
            "iw_eV": np.column_stack((IW.real, IW.imag)).tolist(),
            "G_up_per_eV": np.column_stack((g.real, g.imag)).tolist(),
            "ed_atol_per_eV": ED_ATOL,
            "solve_atol_per_eV": SOLVE_ATOL,
            "rtol": 0,
        }
        print(json.dumps(record, allow_nan=False))
