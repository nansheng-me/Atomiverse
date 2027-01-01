"""Independent two-momentum inverse Weiss pin from a Hermitian cavity spectrum."""

import json

import numpy as np

HK = np.array(
    [
        [[0.4, 0.3 + 0.2j], [0.3 - 0.2j, -0.5]],
        [[-0.2, -0.1 + 0.35j], [-0.1 - 0.35j, 0.6]],
    ]
)
WEIGHTS = [1, 3]
POLES = np.array([-0.7, 0.9])
V = np.array([[0.5, 0.15j], [0.2 + 0.1j, 0.4]])
MU = 0.2
BETA = 12.0
INDICES = np.array([0, 1, 3, 7])
Z = MU + 1j * (2 * INDICES + 1) * np.pi / BETA


def spectral_weiss(z, hk, poles, v):
    """Return W in eV for two momenta of relative weight 1 to 3."""
    h1, h2 = hk
    p, q = 0.25, 0.75
    a = p * h1 + q * h2
    b = q * h1 + p * h2
    t = np.sqrt(p * q) * (h1 - h2)
    cavity = np.block([[b, v], [v.conj().T, np.diag(poles)]])
    levels, modes = np.linalg.eigh(cavity)
    d = t @ modes[: len(a)]
    delta = (d / (z[:, None, None] - levels)) @ d.conj().T
    return z[:, None, None] * np.eye(len(a)) - a - delta


def pairs(values):
    """Keep real and imaginary parts on the last JSON axis."""
    return np.stack((values.real, values.imag), axis=-1).tolist()


INPUTS = {
    "hk_eV": pairs(HK),
    "weights": WEIGHTS,
    "poles_eV": POLES.tolist(),
    "v_eV": pairs(V),
    "mu_eV": MU,
    "beta_per_eV": BETA,
    "indices": INDICES.tolist(),
    "z_eV": pairs(Z),
}

if __name__ == "__main__":
    pin = {"inputs": INPUTS, "weiss_inverse_eV": pairs(spectral_weiss(Z, HK, POLES, V))}
    print(json.dumps(pin, allow_nan=False, indent=2))
