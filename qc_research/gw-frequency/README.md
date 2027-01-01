# GW imaginary-frequency quadrature

`frequency.sigma_c` computes one diagonal correlation self-energy per target
orbital at a common probe energy. This CPU example uses a finite, real,
closed-shell Γ model with one screening pole and zero broadening. All energies,
couplings, the frequency scale and the result are in Hartree (Ha).

Run from the checkout root in Bash with the research environment.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/gw-frequency "$py" -B - <<'PY'
from frequency import sigma_c

print(sigma_c([-0.5, 0.5], 1, [[1/8, 5/16], [5/16, -1/4]], 1/8,
              gap=1, pole=1.5, order=64, scale=0.5))
PY
"$py" -B qc_research/gw-frequency/pin.py
bash qc_research/check.sh gw-frequency
```

Supply a vector of $M$ energies with the first `nocc` occupied, a real
$P \times M$ coupling matrix $V$ and a probe $E$ strictly above all occupied
levels and below all empty levels. The bare transition energy `gap` ($D$)
and screened frequency `pole` ($\Omega$) specify the response. Both must
be positive and finite. The optional positive integer `order` defaults to
64 and positive finite `scale` defaults to 0.5 Ha. Inputs must be finite.
The output is a length-$P$ float64 array in row order.

## Imaginary axis

In the [two-level fixture](../fixtures/gw/test_gw.py#L7-L41),
$\epsilon=(-1/2,1/2)$, $D=1$, $K=(01|01)=5/16$ and $V_{pm}=(pm|01)$.
The scalar Dyson equation gives

$$
\chi_0(iu)=\frac{-4D}{u^2+D^2},\qquad
\chi(iu)=\frac{\chi_0}{1-K\chi_0}=\frac{-4D}{u^2+\Omega^2},\qquad
\Omega=\sqrt{D^2+4DK}=3/2.
$$

The screened correlation interaction is $W^c_{pm}=V_{pm}^2\chi$.
There is no orbital between the probe and the chemical potential in the
gap, so the contour residue vanishes. With $\Delta_m=E-\epsilon_m$,

$$
\Sigma^c_p(E)=-\frac{1}{\pi}\sum_m V_{pm}^2\int_0^\infty
\chi(iu)\frac{\Delta_m}{\Delta_m^2+u^2}\,du .
$$

For the contour convention see PySCF 2.15.1, `pyscf/pbc/gw/krgw_cd.py`,
`get_sigma_diag`, `get_rho_response`, `get_WmnI_diag`, `get_sigmaI_diag`
and `_get_scaled_legendre_roots`. Here SciPy's `roots_legendre` supplies
$N$ nodes $x$ and weights $w$. Use $u=s(1+x)/(1-x)$ and the transformed
weight $2sw/(1-x)^2$. Contract the $M\times N$ propagator with the
weighted response first, then multiply by the elementwise squared couplings.
After grid construction, work and storage are $O(MN+PM)$ without a
three-dimensional screened interaction array.

## Independent check

For $a,b>0$, partial fractions (or continuity at $a=b$) give

$$
\int_0^\infty \frac{du}{(u^2+a^2)(u^2+b^2)}
=\frac{\pi}{2ab(a+b)}.
$$

Taking $a=|\Delta_m|$ and $b=\Omega$ gives the term
$(2D/\Omega)V_{pm}^2\operatorname{sgn}(\Delta_m)/(|\Delta_m|+\Omega)$.
For the fixture, [pin.py](pin.py) evaluates the equivalent real-axis sum
$\tfrac43[V_{p0}^2/(E+2)+V_{p1}^2/(E-2)]$ with exact fractions at
$E=1/8$. The occupied and empty contributions have opposite signs and
unequal magnitudes. The expected values are $-73/1224$ and $103/6120$ Ha.

Both rows must agree to absolute error $10^{-12}$ Ha with zero relative
tolerance at $(N,s)=(32,0.5),(64,0.5),(64,1)$. The negative control keeps
the same model and uses one node at $s=0.5$. It must return finite values,
miss orbital 0 by more than $10^{-3}$ Ha and fail the identical comparison.

This tolerance applies to the stated fixture. Probes close to a level may
require a finer grid or a different scale. The model excludes metals,
out-of-gap residues, multiple screening poles and finite momentum transfer.
It supplies neither exchange nor a quasiparticle solve.
