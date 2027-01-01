"""Unsymmetrized longitudinal spin spectrum of an antiferromagnetic dimer on CPU."""

from decimal import Decimal, InvalidOperation
from fractions import Fraction

import numpy as np


def _real_scalar(value, name):
    # Object arrays hide their scalar's dtype from iscomplexobj.
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, (str, bytes)):
        try:
            value = Decimal(value.decode() if isinstance(value, bytes) else value)
        except InvalidOperation as error:
            raise ValueError(f"values for {name} must be real scalars") from error
    if isinstance(value, np.generic) and value.dtype.kind in "biu":
        return int(value)
    if not isinstance(value, (int, float, np.floating, Decimal, Fraction)):
        raise ValueError(f"values for {name} must be real scalars")
    return value


def _ratio(value, name):
    try:
        # Fraction can retain fixed-width NumPy integers.
        numerator, denominator = value.as_integer_ratio()
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} must be finite") from error
    return int(numerator), int(denominator)


def spectrum(exchange, beta, q):
    """Return frequencies, integrated weights[beta, q, line] and static traces[beta, q].

    Exchange is an energy that must stay finite and positive in float64.
    Frequencies use longdouble for longdouble or subnormal exchange.
    Supply real vectors of inverse temperatures in reciprocal energy units
    and momenta in radians for unit site separation.
    Inverse temperatures may exceed float64 range. Only beta times exchange
    enters the Boltzmann factor. Weights and static traces use longdouble
    to retain small thermal populations where extended range is available.
    Complex scalars raise ValueError.
    Pass large integer momenta as integers to preserve one-radian differences.
    Use longdouble, Fraction or Decimal for offsets below float64 resolution.
    Exact momenta can span the exponent range of longdouble.
    Positive frequency denotes energy absorbed by the dimer.
    """
    exchange = _real_scalar(exchange, "exchange")
    j_num, j_den = _ratio(exchange, "exchange")
    try:
        frequency = j_num / j_den
    except OverflowError as error:
        raise ValueError("exchange exceeds the float64 frequency range") from error
    if frequency <= 0:
        raise ValueError("exchange must be finite and positive")

    if isinstance(exchange, np.longdouble):
        frequency = exchange
    elif frequency < np.finfo(float).tiny:
        # Divide in the normal range, then restore the exponent in extended precision.
        shift = -np.finfo(float).minexp
        scaled = (j_num << shift) / j_den
        frequency = np.ldexp(np.longdouble(scaled), -shift)
    j_num, j_den = _ratio(frequency, "exchange")

    # Preserve mixed scalar types until each element passes the real-input check.
    beta = np.asarray(beta, dtype=object)
    q = np.asarray(q, dtype=object)
    if beta.ndim != 1 or not beta.size:
        raise ValueError("beta must be a nonempty vector of finite nonnegative inverse temperatures")
    if q.ndim != 1 or not q.size:
        raise ValueError("q must be a nonempty vector of finite momenta")

    beta_j = np.empty(beta.size, dtype=np.longdouble)
    for i, value in enumerate(beta):
        inverse_temperature = _real_scalar(value, "beta")
        numerator, denominator = _ratio(inverse_temperature, "beta")
        if numerator < 0:
            raise ValueError("beta must be nonnegative")
        # Form beta J before rounding. Beyond float64 range exp(-beta J) is zero.
        try:
            beta_j[i] = (numerator * j_num) / (denominator * j_den)
        except OverflowError:
            beta_j[i] = np.inf
    boltzmann = np.exp(-beta_j)

    sz = np.diag([0.5, -0.5])
    raising = np.array([[0.0, 1.0], [0.0, 0.0]])
    flip = np.kron(raising, raising.T)
    # Diagonalize H/J so even a subnormal exchange preserves the singlet-triplet gap.
    h_over_j = np.kron(sz, sz) + 0.5 * (flip + flip.T)
    energies, vectors = np.linalg.eigh(h_over_j)

    # Rows label final states, columns label initial states, including degenerate pairs.
    lines = np.array([-1.0, 0.0, 1.0])
    gaps = energies[:, None] - energies
    matches = np.abs(gaps[..., None] - lines) <= 1e-12
    if not np.all(matches.sum(axis=-1) == 1):
        raise ArithmeticError("unmatched dimer energy gap")
    omega = frequency * lines

    # Column zero starts in the ground state. The middle bin selects zero gaps.
    populations = np.where(matches[:, 0, 1], 1.0, boltzmann[:, None])
    populations /= populations.sum(axis=1, keepdims=True)

    z1 = np.kron(sz.diagonal(), np.ones(2))
    z2 = np.kron(np.ones(2), sz.diagonal())
    phase = np.ones(q.size, dtype=np.complex128)
    precision = np.finfo(np.longdouble)
    for j, momentum in enumerate(q):
        value = _real_scalar(momentum, "q")
        if isinstance(value, (int, Fraction, Decimal)):
            numerator, denominator = _ratio(value, "q")
            whole, residue = divmod(abs(numerator), denominator)
            if residue:
                phase[j] = np.exp(1j * (residue / denominator))
        else:
            angle = np.longdouble(value)
            if not np.isfinite(angle):
                raise ValueError("q must contain finite momenta")
            phase[j] = np.exp(1j * angle)
            continue

        # Evaluate each exactly representable block of integer radians separately.
        if whole.bit_length() > precision.maxexp:
            raise ValueError("q exceeds the longdouble exponent range")
        while whole:
            shift = max(0, whole.bit_length() - (precision.nmant + 1))
            block = whole >> shift
            part = np.ldexp(np.longdouble(block), shift)
            phase[j] *= np.exp(1j * part)
            whole -= block << shift
        if numerator < 0:
            phase[j] = phase[j].conjugate()
    operator = (z1 + phase[:, None] * z2) / np.sqrt(2.0)
    amplitudes = vectors.T @ (operator[:, :, None] * vectors)
    strengths = np.abs(amplitudes) ** 2
    # Sum over final and initial states without narrowing the thermal weights to float64.
    weights = np.einsum("bi,qfi,fil->bql", populations, strengths, matches)

    # A†A is diagonal in the product basis, so only the diagonal of rho contributes.
    rho = (vectors * populations[:, None, :]) @ vectors.T
    static = rho.diagonal(axis1=1, axis2=2) @ (np.abs(operator) ** 2).T
    return omega, weights, static
