# Detailed balance in a thermal spin dimer

This offline CPU example computes the unsymmetrized longitudinal structure factor
of two spin-½ sites with isotropic antiferromagnetic exchange \(J>0\). Set
\(\hbar=k_B=1\) and the site separation to one. Momentum \(q\) is in radians,
\(\beta\) is inverse energy and positive \(\omega\) means the dimer absorbs
energy. Each weight is the area of a delta line, with no factor of \(2\pi\).
The model has no broadening, external field or coupling to a lattice.

## Run from the worktree root

Use the Python environment selected by the research runner. The calculation
requires NumPy. The analytic pin uses only the standard library.

```bash
slug=r98-spec-detailed-balance
source <(grep '^py=' qc_research/check.sh)
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from math import log, pi

import numpy as np
from spectrum import spectrum

omega, weights, static = spectrum(1.5, [log(4) / 1.5], [pi])
print(omega, weights[0, 0], static[0, 0])

if np.finfo(np.longdouble).maxexp > np.finfo(float).maxexp:
    omega, weights, _ = spectrum(np.longdouble(1), [740], [pi, -pi])
    print(weights[0, 1, 2] - np.exp(-740 * omega[0]) * weights[0, 0, 0])
PY
```

For the first calculation the frequencies are \((-1.5,0,1.5)\), the weights are
\((1/14,0,2/7)\) and the static value is \(5/14\) up to roundoff.
`spectrum(exchange, beta, q)` accepts a positive exchange that stays finite
and positive in float64, and two nonempty real vectors of finite inverse
temperatures (nonnegative) and momenta. A complex argument raises `ValueError`,
even in a mixed list or a zero-dimensional object array and even when its
imaginary part is zero. For lengths \(B,Q\) the result shapes are `(3,)`,
`(B,Q,3)` and `(B,Q)`, respectively.

The returned lines and the thermal populations use the same exchange.
The frequency array uses NumPy's `longdouble` if the exchange has that
type or is subnormal in float64. On platforms with extended exponent range,
\(J=0.75\times 2^{-1074}\) and \(\beta=2^{1074}\) give
\(\beta\omega_+=\beta J=0.75\). For exact subnormal inputs the calculation
scales the ratio into the normal float64 range before division and restores
the exponent in `longdouble`.

The inverse temperature itself can exceed float64 range. For example,
`spectrum(2.0**-1024, [2**1024], [pi])` gives \(\beta J=1\). The calculation
checks the sign of each inverse temperature and multiplies the integer
ratios for \(\beta\) and the returned \(\omega_+\) before rounding the product to float64.
If the product overflows, the excited-state Boltzmann factor rounds to
zero and the ground-state factor remains one.

The exponential, populations, line weights and static trace use NumPy's
`longdouble`. At \(\beta J=740\) and \(q=\pm\pi\), the emission line has
weight \(\simeq e^{-740}/2\), subnormal in float64. On platforms with
extended exponent range, the second calculation prints the residual
when recovering the absorption weight by multiplying the emission weight
by \(e^{740}\). This reverse check also requires an extended-range
exponential because \(e^{740}\) overflows float64.

Pass large integer momenta as integers, for example `[2**53, 2**53 + 1]`.
Both values round to the same float64. For fractional offsets, construct the
angle in a type that can resolve them. For example, `np.longdouble(2**50) + 0.125`
keeps the eighth of a radian on platforms with extended precision. On any
platform, `Fraction(2**53 + 1, 8)` from Python's `fractions` module represents
the same angle exactly. At \(J=1.5\) and \(\beta J=\ln 4\), this gives
\(W_+=0.02865219595021407\) and a static trace of \(0.1643462898198034\).

The calculation evaluates floating-point angles in NumPy's `longdouble`
precision and stores the phase as `complex128`. Exact integer, `Fraction`
and `Decimal` angles can use the full exponent range of `longdouble`.
For example, on a host with extended range, `Fraction(2**1024, 1)` and
`Decimal(2**1024)` give the same spectrum as `2**1024`.

For exact inputs, Python integer division splits the angle into whole
radians and a fractional remainder, even when the numerator and denominator
are NumPy integers. Each block of whole radians fits the significand of
`longdouble`. With \(q=f+\sum_k b_k 2^{s_k}\), the phase is
\(e^{if}\prod_k e^{i b_k 2^{s_k}}\). Only the bounded fraction \(f\)
passes through float64. For a whole part with \(n\) bits and a significand
with \(p\) bits, at most \(\lceil n/p\rceil\) integer phase factors are needed.
A difference lost before calling `spectrum` cannot be recovered.

## Dense calculation

In the product basis, form the Hamiltonian and the diagonal spin operator

\[
H=J\left[S_1^z S_2^z+\tfrac12(S_1^+S_2^-+S_1^-S_2^+)\right],
\qquad A_q=(S_1^z+e^{iq}S_2^z)/\sqrt2.
\]

Diagonalize \(H/J\) once with NumPy 2.6
(`numpy/linalg/_linalg.py`, `eigh`). For eigenvector columns \(V\), rotate
each operator once to \(M=V^\dagger A_q V\). Normalize the populations
\(p_i\propto e^{-\beta(E_i-E_{\min})}\) and evaluate the Lehmann sum

\[
S(q,\omega)=\sum_{i,f}p_i |M_{fi}|^2
\delta\bigl(\omega-(E_f-E_i)\bigr).
\]

Match each of the 16 dimensionless gaps to exactly one of \((-1,0,+1)\)
within \(10^{-12}\). This keeps the lines distinct even when \(J/4\) rounds
to zero. Multiply the matched lines by \(J\) for the returned frequencies
and use the gaps from the ground state for the Boltzmann factors.
Contract the populations, squared amplitudes and gap masks with
`numpy.einsum`, including transitions between distinct degenerate states.
Both signs use the population of the initial state.
Independently evaluate \(\mathrm{Tr}(\rho A_q^\dagger A_q)\) in the product
basis with \(\rho=V\,\mathrm{diag}(p)V^\dagger\). Only its diagonal enters
because \(A_q^\dagger A_q\) is diagonal there.

For Hilbert dimension \(D=4\), the eigensolve, operator rotations and density
matrices cost \(O((1+Q+B)D^3)\). Accumulation costs \(O(BQD^2)\).
Storage is \(O((1+B+Q)D^2+BQ)\).

## Independent analytic check

Total spin gives a singlet at \(-3J/4\) and three triplets at \(J/4\).
After shifting the ground energy to zero, write \(r=e^{-\beta J}\),
\(Z=1+3r\) and \(c=\cos q\). Acting on the symmetric and antisymmetric
combinations of antiparallel spins gives squared singlet–triplet amplitude
\((1-c)/4\). Each polarized triplet has diagonal strength \((1+c)/4\).
The three areas in increasing frequency order are

\[
(W_-,W_0,W_+)=\frac{1}{Z}\left(\frac{r(1-c)}{4},
\frac{r(1+c)}{2},\frac{1-c}{4}\right).
\]

Rotational symmetry gives \(\langle S_1^z S_2^z\rangle=\langle H\rangle/(3J)
=(r-1)/(4Z)\). With \((S^z)^2=1/4\), the independent static reference is
\(1/4+c(r-1)/(4Z)\). The pin uses exact fractions for \(r,c\) and the
observables before emitting one JSON record per case. It covers \(J=1.5\),
\(\beta J\in\{\ln 2,\ln 4\}\) and \(q=0,\pm\pi/3,\pm\pi\).

Interchanging initial and final states gives \(p_f/p_i=e^{-\beta\omega}\).
Since \(A_q^\dagger=A_{-q}\), detailed balance requires
\(S(-q,-\omega)=e^{-\beta\omega}S(q,\omega)\). Tests compare every line,
the trace and the sum against the analytic values, and check balance and
the trace sum rule with absolute tolerance \(10^{-12}\) and zero relative
tolerance. Reversing the frequency assignments preserves the sum but leaves
a positive-frequency balance residual of \(15/56\) in the example above.
Removing the elastic line at \(\pi/3\) breaks the sum rule.
