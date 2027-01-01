# Two-level GW by contour deformation

This CPU research example evaluates the **real diagonal correlation self-energy**
at zero broadening. Frequencies and self-energies are in Hartree (Ha). It uses
one doubly occupied orbital, one empty orbital and a single direct RPA mode.
It excludes exchange, quasiparticle root finding and material predictions.

## Run from the worktree root

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/r98-gw-contour "$py" -B - <<'PY'
from contour import contour

terms = contour([0.0, -2 + 2**-20], nodes=64)
print(terms.sigma[0])       # [-0.0546875  0.0234375]
print(terms.sigma[1, 0])    # about 21845.30078124 Ha
PY
"$py" -B qc_research/r98-gw-contour/pin.py
bash qc_research/check.sh r98-gw-contour
```

`contour(omega, nodes=64)` accepts finite real frequencies. Each output has
the input shape followed by an orbital axis of length two. The real contributions
`imaginary_axis` and `crossing` add to `sigma`. A frequency within or at
$10^{-12}$ Ha of either self-energy pole raises `ValueError` for the batch.
The exclusion applies both to the supplied value and to the float64 value
used in the integral. For example, `2 + Fraction(1, 10**12)` from Python's
`fractions` module lies on the boundary even though it rounds outside it.
The pole check uses Python integers for exact ratios, including fractions
whose numerator and denominator are NumPy integers. In mixed batches it
unwraps zero-dimensional arrays before checking the supplied values. A
complex entry rejects the batch before conversion, even when its imaginary
part is zero.

## Model and independent reference

The [two-level fixture](../fixtures/gw/test_gw.py) defines orbital energies
$\epsilon=(-1/2,1/2)$ and transition couplings $V_{pm}=(pm|01)$ in Ha.
The gap is $D=1$ Ha and $K=V_{01}=5/16$ Ha. The scalar direct RPA problem
gives $\Omega=\sqrt{D^2+4DK}=3/2$ Ha and $X+Y=\sqrt{D/\Omega}$.
Spin summation gives $R_{pm}=2V_{pm}^2 D/\Omega$ in Ha².

$$
V=\begin{pmatrix}1/8&5/16\\5/16&-1/4\end{pmatrix},
\qquad R=\begin{pmatrix}1/48&25/192\\25/192&1/12\end{pmatrix}.
$$

With $s=(-1,+1)$ the poles $\epsilon_m+s_m\Omega$ are $-2,+2$ Ha.
[pin.py](pin.py) evaluates $R_{p0}/(\omega+2)+R_{p1}/(\omega-2)$ with
exact fractions, rounding only the final sum. It prints one JSON array
`[p, omega, sigma]` per line, first for orbital 0 and then orbital 1.
The [fixture](../fixtures/gw/gw.py) independently obtains these values from
`two_levels()`, `modes`, `poles` and `correlation` at each requested frequency.
PySCF 2.15.1 `gw_exact.get_sigma_element` gives the same denominator signs
at zero broadening. Its `gw_cd.get_sigma_diag` and `get_sigmaR_diag` separate
the imaginary-axis contraction and signed crossings.

## Numerical integral and residues

For each intermediate orbital write $x=\omega-\epsilon_m$, $s=s_m$,
$R=R_{pm}$ and $W_c(z)=2\Omega R/[(z-\Omega)(z+\Omega)]$. Integrate

$$
I=-\frac{1}{\pi}\int_0^\infty\frac{x W_c(i\nu)}{x^2+\nu^2}\,d\nu .
$$

Map a Gauss–Legendre grid with $u=(1+t)/2$, $\nu=\Omega u/(1-u)$
and $d\nu/du=\Omega/(1-u)^2$. Combining the Jacobian with
$-W_c(i\nu)/(\pi R)$ gives $2/[\pi(u^2+(1-u)^2)]$.
The validation grid needs one panel. For widely separated scales the code
subdivides near zero or one by factors of four to resolve widths
$0<|x|<\Omega/4$ or $|x|>4\Omega$. Each panel uses the requested order.
All frequencies share the grid and weights. For $F$ frequencies, $M$ orbitals
and $Q$ total nodes, the node reduction costs $O(FMQ)$ work and temporary
storage. Contracting both terms with the residue matrix costs $O(FM^2)$.

Add $s W_c(x)$ for $sx>0$, half that value at $x=0$ and zero for $sx<0$.
For $|x|>1$ Ha the integrand uses $(1/x)/(1+(\nu/x)^2)$ in place of
$x/(x^2+\nu^2)$. The crossing divides by $x-\Omega$ and $x+\Omega$ in
turn. Both forms avoid overflow and preserve the $1/\omega$ tail.
Only crossed states need the factored real denominator. Partial fractions
give $I=\operatorname{sign}(x)R/(\Omega+|x|)$ away from zero. The corrected
value is $R/(x-s\Omega)$ on either side. At zero the symmetric integral
vanishes and the half residue supplies $-sR/\Omega$.

## Validation limits

The 26 reference values cover both orbitals at $0$, $\pm1/8$, $\pm1/2$
and on both sides of both poles at distances $2^{-10}$ and $2^{-20}$ Ha.
At orders 32 and 64 the allowed error is $10^{-12}$ Ha plus $10^{-12}$
times the reference magnitude. Near the poles the absolute error can grow
with that magnitude. The imaginary term against its closed form and the
differences between orders are checked separately to $10^{-12}$ Ha absolute.
Omitting the crossing must fail the total tolerance near each pole.
A separate check at $\pm 10^{155}$ Ha and both signs of the largest finite
float64 value requires relative error at most $10^{-12}$ with no absolute
allowance, so a zero tail fails.
The quadrature is deterministic. These checks bound numerical error on this
grid only. They do not estimate errors from the finite model or changing
the zero-broadening convention.
