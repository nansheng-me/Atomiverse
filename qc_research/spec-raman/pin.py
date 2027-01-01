"""Independent principal-value pins for the Placzek invariants."""

import json
from fractions import Fraction
from itertools import combinations
from operator import index

import numpy as np
from scipy.spatial.transform import Rotation

ATOL = 1e-12
SPECTRA = {
    "zero": (0, 0, 0),
    "isotropic": (-2, -2, -2),
    "uniaxial": (1, 1, 4),
    "traceless": (-2, 0, 2),
    "mixed": (-3, 1, 4),
}
ROTATION_VECTORS = [(0, 0, 0), (0, 0, np.pi / 4), (0.37, -0.61, 0.83), (-0.24, 0.91, 0.52)]


def principal_invariants(values):
    """Compute references from integer or Fraction eigenvalues, rounding only at return."""
    values = tuple(
        Fraction(index(v.numerator), index(v.denominator)) if isinstance(v, Fraction) else index(v) for v in values
    )
    mean = Fraction(sum(values), 3)
    gamma2 = Fraction(sum((x - y) ** 2 for x, y in combinations(values, 2)), 2)
    return float(mean), float(mean**2), float(gamma2)


def rotated_cases():
    """Return checked tensors and references indexed by rotation and spectrum."""
    rotations = Rotation.from_rotvec(ROTATION_VECTORS).as_matrix()
    transposed = rotations.swapaxes(-1, -2)
    np.testing.assert_allclose(transposed @ rotations, np.broadcast_to(np.eye(3), rotations.shape), atol=1e-14, rtol=0)
    np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-14, rtol=0)

    spectra = np.array(list(SPECTRA.values()))
    tensors = (rotations[:, None] * spectra[:, None, :]) @ transposed[:, None]
    expected = np.broadcast_to(np.sort(spectra), tensors.shape[:-1])
    np.testing.assert_allclose(np.linalg.eigvalsh(tensors), expected, atol=ATOL, rtol=0, equal_nan=False)
    pins = np.array([principal_invariants(values) for values in SPECTRA.values()])
    return tensors, np.broadcast_to(pins, expected.shape)


if __name__ == "__main__":
    _, references = rotated_cases()
    for case, (a, a2, gamma2) in zip(SPECTRA, references[0], strict=True):
        record = {"case": case, "principal": SPECTRA[case], "a": a, "a2": a2, "gamma2": gamma2, "atol": ATOL, "rtol": 0}
        print(json.dumps(record, allow_nan=False))
