"""Spin-component scaling of canonical closed-shell MP2 energies on CPU."""

from math import isfinite


def scaled_energy(
    e_hf: float,
    e_corr_os: float,
    e_corr_ss: float,
    *,
    os_scale: float = 1.0,
    ss_scale: float = 1.0,
) -> tuple[float, float]:
    """Return (correlation, total) in Ha from HF and the two unscaled channels in Ha.

    Both scales are dimensionless. Unit weights recover plain MP2, and a zero
    weight removes its channel. All inputs must be finite.
    """
    if not all(map(isfinite, (e_hf, e_corr_os, e_corr_ss, os_scale, ss_scale))):
        raise ValueError("MP2 energies and spin scales must be finite")
    e_corr = os_scale * e_corr_os + ss_scale * e_corr_ss
    return e_corr, e_hf + e_corr
