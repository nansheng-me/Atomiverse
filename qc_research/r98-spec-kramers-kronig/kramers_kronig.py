"""Static Kramers–Kronig reconstruction for a passive Lorentz oscillator on CPU."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Lorentz:
    """Dimensionless oscillator with time dependence exp(-iωt)."""

    strength: float
    omega: float
    gamma: float

    def __post_init__(self):
        if not all(math.isfinite(x) and float(x) > 0 for x in (self.strength, self.omega, self.gamma)):
            raise ValueError("Oscillator parameters must be finite and positive")
        # Keep NumPy scalar precision from carrying into the prefactor and damping ratio.
        object.__setattr__(self, "strength", float(self.strength))
        object.__setattr__(self, "omega", float(self.omega))
        object.__setattr__(self, "gamma", float(self.gamma))
        if self.gamma >= 2 * self.omega:
            raise ValueError("Underdamping requires gamma < 2 omega")

    @property
    def _static(self) -> float:
        return self.strength / self.omega / self.omega

    def _scaled_loss(self, x: np.ndarray) -> np.ndarray:
        """Loss kernel in x = ω/Ω, with the static prefactor removed."""
        g = self.gamma / self.omega
        magnitude = np.hypot((1 - x) * (1 + x), g * x)
        return g / magnitude / magnitude

    def loss_over_frequency(self, w: np.ndarray) -> np.ndarray:
        """Return Im χ(ω)/ω on a real frequency grid, including its limit at zero."""
        frequency = np.abs(np.asarray(w, dtype=np.float64))
        scale = np.maximum(self.omega, frequency)
        y = frequency / scale
        # Compute sqrt(D) / scale without squaring either frequency.
        magnitude = np.hypot((self.omega - frequency) * (self.omega / scale + y), self.gamma * y)
        # Include the numerator before squaring so a tiny kernel cannot round to zero.
        return ((math.sqrt(self.strength) / scale) * (math.sqrt(self.gamma) / magnitude)) ** 2

    def reconstruct(self, cutoff: float, intervals: tuple[int, ...]) -> tuple[dict[int, float], float]:
        """Return band integrals by interval count and the shared exact tail above cutoff."""
        cutoff = float(cutoff)
        if not math.isfinite(cutoff) or cutoff <= self.omega:
            raise ValueError("Use a finite cutoff above resonance")
        if not intervals or any(type(n) is not int or n <= 0 for n in intervals):
            raise ValueError("Supply positive integer interval counts")
        finest = max(intervals)
        if any(finest % n for n in intervals):
            raise ValueError("Each interval count must divide the finest count")

        limit = cutoff / self.omega
        prefactor = self._static / math.pi
        samples = self._scaled_loss(np.linspace(0.0, limit, finest + 1))
        bands = {n: float(2 * prefactor * np.trapezoid(samples[:: finest // n], dx=limit / n)) for n in intervals}

        b = (self.gamma / self.omega) / 2
        a = math.sqrt((1 - b) * (1 + b))
        # Use log(D+/D-) to keep the log1p argument positive even near a narrow pole.
        log_ratio = math.log1p(4 * limit * a / ((limit - a) ** 2 + b**2))
        tail = prefactor * (math.atan2(b, limit - a) + math.atan2(b, limit + a) - b / (2 * a) * log_ratio)
        return bands, tail
