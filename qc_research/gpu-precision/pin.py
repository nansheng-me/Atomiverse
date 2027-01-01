"""Independent analytic, dense and GW fixture pins for signed cancellation."""

import json
import platform

import numpy as np
from fixtures.gw.gw import correlation

ATOL_HA = 2e-15
SMALL = 2.0**-26


def cases():
    """Yield name, pole energies (Ha), residues (Ha²) and exact Σc(0) (Ha)."""
    for sign, label in ((1, "positive"), (-1, "negative")):
        for scale, delta in (("resolved", 2.0**-20), ("small", SMALL)):
            e = sign * np.array([-1.0, -4.0, 1.0])
            r = np.array([1.0, 4 * delta, 1.0])
            yield f"{label}-{scale}-middle", e, r, sign * delta
            order = [0, 2, 1]
            yield f"{label}-{scale}-last", e[order], r[order], sign * delta
    yield "zero", np.array([-1.0, -4.0, 1.0]), np.array([1.0, 0.0, 1.0]), 0.0
    yield "input-rounding", np.array([-1.0, 1.0]), np.array([1.0 + SMALL, 1.0]), SMALL


def pins():
    """Check each reference against its exact residual before emitting it."""
    omega = 0.0
    for name, e, r, exact in cases():
        active = r > 0
        x = np.linalg.solve(np.diag(omega - e[active]), r[active])
        dense = float(x.sum())
        fixture = correlation(omega, e, r)[0]
        np.testing.assert_allclose([dense, fixture], exact, atol=ATOL_HA, rtol=0, equal_nan=False, err_msg=name)
        yield {
            "case": name,
            "omega_Ha": omega,
            "energies_Ha": e.tolist(),
            "residues_Ha2": r.tolist(),
            "analytic_Ha": exact,
            "dense_Ha": dense,
            "fixture_Ha": fixture,
            "atol_Ha": ATOL_HA,
            "rtol": 0,
            "python": platform.python_version(),
            "numpy": np.__version__,
        }


if __name__ == "__main__":
    for record in pins():
        print(json.dumps(record, allow_nan=False))
