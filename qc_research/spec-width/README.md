# Finite-window spectral line areas

Use `line_area(profile, center, width, strength, lower, upper)` to integrate
one isolated line on the CPU. Give the center, width and bounds in the same
units, for example eV. The return value has the units of the total strength
$S$. A finite window retains only the part of the line it contains.

Run from the worktree root with the research interpreter.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/spec-width "$py" -B - <<'PY'
from line_area import line_area

# The window spans one half-width on each side of the center.
print(line_area("lorentzian", 3, 0.5, 2, 2.5, 3.5))  # 1.0
print(line_area("gaussian", 3, 0.5, 2, [2.5, 3], [3, 3.5]))
PY
"$py" -B qc_research/spec-width/pin.py
bash qc_research/check.sh spec-width
```

## Width and normalization

For a Gaussian, width is the standard deviation $\sigma$. For a Lorentzian,
width is the half-width at half maximum $\gamma$. The densities are

$$
G(x)=\frac{S}{\sigma\sqrt{2\pi}}e^{-(x-\mu)^2/(2\sigma^2)},\qquad
L(x)=\frac{S\gamma}{\pi((x-\mu)^2+\gamma^2)}.
$$

With $t=(x-\mu)/w$ and the corresponding width $w$, the normalized
primitives are $F_G(t)=\Phi(t)$ and $F_L(t)=1/2+\arctan(t)/\pi$.
Differentiating $S F(t)$ with respect to $x$ recovers the line density.
The area over $[a,b]$ is $S[F(t_b)-F(t_a)]$. Thus a Lorentzian between
$\mu-\gamma$ and $\mu+\gamma$ contains half its total strength.

The CPU implementation uses SciPy's `norm` and `cauchy` distributions.
If $x-\mu$ overflows, the finite inputs have opposite signs. Computing
$x/w-\mu/w$ for that endpoint avoids overflow whenever the standardized
coordinate fits in float64. For $a\ge\mu$, symmetry gives
$F(-t_a)-F(-t_b)$ for the probability in the window. This reflection
preserves right tails when both original CDFs would round to one.
Work and temporary storage are linear in the number of windows.

The calculation converts Python and NumPy scalar line parameters, including
`np.longdouble`, to float64. The center, width and strength must be finite
after conversion, and the width must be positive. Each bound must be finite
even when the broadcast result is empty. Equal bounds give zero.

If the bounds broadcast to shape `()`, `line_area` returns a Python `float`.
This includes scalar bounds and pairs of zero-dimensional NumPy arrays.
For any other broadcast shape, it returns a `float64` array of that shape.

Unknown profiles, nonfinite values and reversed bounds raise `ValueError`.
Very close endpoints can lose relative accuracy and extreme tails can
underflow. This model excludes instrument response and interactions between
lines.

## Independent check

The pin script prints one JSON record per case. It integrates the densities
directly using Python's `statistics.NormalDist.pdf` and the Lorentzian formula
above. It splits at an interior center. On each piece SciPy's
`integrate.quad` uses QUADPACK QAGSE with adaptive 21-point Gauss–Kronrod
quadrature and absolute and relative tolerances of $10^{-13}$. Work depends
on the number of subdivisions. The script rejects integration warnings,
nonfinite results and summed absolute error estimates above $10^{-12}$.
The selected windows resolve the peak or a specified tail. This check does
not guarantee quadrature accuracy for arbitrarily narrow peaks.

For a reference area $R$, the tests require
$|A-R|\le 2\times10^{-12}+2\times10^{-12}|R|$. A separate Gaussian
tail check from nine to ten standard deviations uses only the relative
term. Windows from one to two widths on either side of the center at
scale $10^{308}$ use the unit-scale quadrature reference. For each
profile the centered window must pass first. Doubling the
width while holding the reference fixed must then fail the same assertion.

Source pointers for the offline environment are Python 3.12
`statistics.py` (`NormalDist.pdf`) and SciPy 1.18.1
`integrate/_quadpack_py.py` (`quad`, `_quad`), `stats/_distn_infrastructure.py`
(`rv_continuous.cdf`) and `stats/_continuous_distns.py`
(`norm_gen`, `cauchy_gen`).
