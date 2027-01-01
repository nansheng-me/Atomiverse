"""Static insulating dielectric blocks along a signed, dimensionless q axis."""

from typing import NamedTuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve


class Screening(NamedTuple):
    """Heads and lower wings in input order, with one shared raw body."""

    raw_head: np.ndarray
    raw_wing: np.ndarray
    raw_body: np.ndarray
    head: np.ndarray
    wing: np.ndarray
    macroscopic: np.ndarray
    inverse_head: np.ndarray
    inverse_wing: np.ndarray

    @property
    def upper_wing(self):
        return self.wing.conj()

    @property
    def inverse_upper_wing(self):
        return self.inverse_wing.conj()


def solve(q):
    """Screen a nonempty vector of real momenta. Zero selects the right limit."""
    q = np.asarray(q)
    if q.ndim != 1 or not q.size:
        raise ValueError("expected a nonempty vector of momenta")
    if np.iscomplexobj(q) or (q.dtype == object and any(not np.isscalar(x) or np.iscomplexobj(x) for x in q)):
        raise ValueError("expected real momenta")
    try:
        # A negative momentum can round to -0.0, which by itself selects 0+.
        sign = np.where(q < 0, -1.0, 1.0)
        with np.errstate(under="ignore", over="raise"):
            q = np.asarray_chkfinite(q, dtype=np.float64)
    except (TypeError, ArithmeticError) as exc:
        raise ValueError("expected finite real momenta") from exc

    with np.errstate(all="raise"):
        transitions = np.array([[0.5, 0.25], [0.25j, 0.5]], dtype=np.complex128)
        # Subnormal q² cannot change 1 + q² at float64 precision.
        with np.errstate(under="ignore"):
            scaled = np.column_stack((sign * (1 + q * q), sign / 2))
        strength = np.einsum("qt,qt->q", scaled, scaled).astype(np.complex128)
        head = 1 + strength
        wing = scaled @ transitions.T
        # Only the raw blocks can round to zero. Weight one q before the
        # second multiplication so a rounded q² cannot erase a nonzero head.
        with np.errstate(under="ignore"):
            raw_head = -q * (q * strength)
            raw_wing = -np.abs(q[:, None]) * wing
        raw_body = -(transitions @ transitions.conj().T)

        body = np.asfortranarray(np.eye(len(transitions)) - raw_body)
        rhs = np.asfortranarray(wing.T)
        x = cho_solve(cho_factor(body, lower=True), rhs)
        macroscopic = head - np.einsum("iq,iq->q", rhs.conj(), x)
        inverse_head = 1 / macroscopic
        inverse_wing = (-x * inverse_head).T
        return Screening(raw_head, raw_wing, raw_body, head, wing, macroscopic, inverse_head, inverse_wing)
