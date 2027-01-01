# Static susceptibility from positive frequencies

This CPU research example reconstructs the static response of one dimensionless
Lorentz oscillator. It separates the error from sampling a finite band from the
spectral weight beyond that band.

## Run from the worktree root

Use the offline environment and the interpreter selected by the research runner.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-spec-kramers-kronig
d=qc_research/$slug
"$py" -B "$d/pin.py"
PYTHONPATH="$d" "$py" -B - <<'PY'
from kramers_kronig import Lorentz

bands, tail = Lorentz(3.0, 2.0, 1.0).reconstruct(6.0, (128, 256, 512, 1024))
for n, band in bands.items():
    print(n, band, tail, band + tail)
PY
bash qc_research/check.sh "$slug"
```

## Model and static reference

With time dependence $e^{-i\omega t}$ and $\chi_\infty=0$,

$$
\chi(z)=\frac{F}{\Omega^2-z^2-i\gamma z},
\qquad (F,\Omega,\gamma)=(3,2,1).
$$

Write $b=\gamma/2$ and $a=\sqrt{\Omega^2-b^2}$. The poles
$\pm a-ib$ lie below the real axis. The imaginary part is positive at positive
frequency, and the zero-frequency Kramers–Kronig relation gives

$$
\operatorname{Re}\chi(0)=\frac{2}{\pi}\int_0^\infty
\frac{\operatorname{Im}\chi(\omega)}{\omega}\,d\omega.
$$

Independently, force balance in a constant field gives $\Omega^2 x=FE$,
so $x/E=F/\Omega^2=0.75$. The pin script also computes two integrals from
scalar complex division. It uses SciPy 1.18.1 `integrate/_quadpack_py.py`
(`quad` and `_quad`), with QUADPACK finite and semi-infinite rules on
$[0,W]$ and $[W,\infty)$. Both quadrature tolerances are $10^{-13}$.
Integration warnings, nonfinite results, estimated errors above $10^{-12}$
or a sum differing from force balance by more than $10^{-12}$ fail the pin.
The JSON record lists the band first and the tail second for each cutoff.

| $W$ | Adaptive band | Adaptive tail |
| --- | ---: | ---: |
| 6 | 0.7466740165532559 | 0.003325983446744115 |
| 12 | 0.7496205841248665 | 0.0003794158751335012 |

## Reconstruction

Cancel the frequency before sampling. With
$D=(\Omega^2-\omega^2)^2+\gamma^2\omega^2$, the sampled ratio is
$F\gamma/D$, including the limit $F\gamma/\Omega^4$ at zero.
For pointwise values, convert the grid to float64 and set
$u=|\omega|$, $s=\max(\Omega,u)$ and $y=u/s$. Compute

$$
M=\operatorname{hypot}((\Omega-u)(\Omega/s+y),\gamma y)=\sqrt{D}/s,
\qquad
\frac{F\gamma}{D}=\left(\frac{\sqrt{F}}{s}\frac{\sqrt{\gamma}}{M}\right)^2.
$$

This keeps $y$ bounded and includes the numerator before squaring. Far
from resonance the dimensionless kernel alone can round to zero even
when the physical ratio is representable.

For integration, set $x=\omega/\Omega$ and $g=\gamma/\Omega$. Then

$$
\frac{\operatorname{Im}\chi(\omega)}{\omega}\,d\omega
=\frac{F}{\Omega^2}\frac{g\,dx}{(1-x^2)^2+(gx)^2}.
$$

Compute the denominator's square root with `hypot` and divide twice to
avoid forming fourth powers. The pointwise ratio retains a factor
$1/\Omega$ that cancels against $d\omega$ in the integral. Scaling
$(\Omega,\gamma,W)$ by $s$ and $F$ by $s^2$ leaves both integrals unchanged.

`Lorentz` converts strength, resonance frequency and damping to Python
`float` before calculating the static prefactor and damping ratio. This
keeps the arithmetic in double precision even for NumPy float32 inputs.
Conversion preserves any rounding already present in the input.

`reconstruct` converts the cutoff to Python `float` before checking
$W>\Omega$. For example, a NumPy float32 cutoff of 2 lies above
$\Omega=1.99999999$, even though both round to 2 in float32.
The grid, spacing and tail use the same upper limit $W/\Omega$.
NumPy 2.6.0 `linspace` and
`trapezoid` use a uniform float64 grid
with spacing $W/(\Omega N)$. Every positive integer count must divide the largest
count so each coarser grid can use a strided view of the same samples.
The cost is linear in the sum of the interval counts, with storage linear
in the finest count.

For $D_\pm=(\omega\pm a)^2+b^2$, factor $D=D_-D_+$ and split

$$
\frac{1}{D}=\frac{1}{4a\Omega^2}
\left(\frac{2a-\omega}{D_-}+\frac{2a+\omega}{D_+}\right).
$$

The terms proportional to $\omega\pm a$ integrate to logarithms and the
remaining constants to arctangents. The log ratio vanishes at infinity.
The missing contribution is therefore

$$
T(W)=\frac{F}{\pi\Omega^2}\left[
\operatorname{atan2}(b,W-a)+\operatorname{atan2}(b,W+a)
-\frac{b}{2a}\log\left(1+\frac{4Wa}{D_-(W)}\right)\right].
$$

Evaluate the bracket using $W/\Omega$, $a/\Omega$ and $b/\Omega$.
Computing the logarithm with `log1p` keeps its argument positive near
a narrow resonance. The tail takes constant work and uses no static pin.

The formula assumes positive finite parameters, $0<\gamma<2\Omega$ and
finite $W>\Omega$. Choose spacing small enough to resolve the linewidth.
Very large cutoffs can lose precision through cancellation of the angular
and logarithmic terms. This tail is specific to the oscillator and cannot
be inferred from arbitrary measured spectra.

## Error checks

- **Grid type and scale.** At $\omega=16$, int16 and float64 grids must
  both give $3/63760$ within $10^{-19}$. For $W=6$ and $N=2048$, rescale
  by $10^{80}$ and $10^{-80}$. Each band and tail must stay within
  $10^{-15}$ of its original value and the sum within $5\times10^{-9}$ of 0.75.
- **Pointwise loss.** For $(F,\Omega,\gamma)=(3,2\times10^{-120},10^{-120})$
  at $\omega=10^{-30}$, direct complex division gives a ratio near 3.
  The absolute tolerance is $2\times10^{-15}$.
- **Grid refinement.** At $W=6$ supplied as an integer, Python float or
  NumPy float32, double $N$ from 128 through 2048. Absolute errors against
  the adaptive band fall from about $2.43\times10^{-7}$ to $9.48\times10^{-10}$.
  Repeat with each oscillator parameter supplied individually as NumPy
  float32 and $W=6.0$. Each ratio must lie between 3.8 and 4.2.
  At 1024 intervals the corrected static tolerance is $5\times10^{-9}$.
- **Cutoff.** Compare $(W,N)=(6,512)$ and $(12,1024)$ at the same spacing.
  Both the positive tail and the uncorrected deficit must decrease. Each
  tail must agree with quadrature within $10^{-12}$. The corrected error
  at $W=12$ must be below $10^{-9}$.
- **Negative control.** At $(6,1024)$ omit only the tail. The deficit must
  exceed $0.003$ and the same static assertion that passed with the tail
  must fail without it. All numerical acceptance tolerances are absolute.
