# Fixed-node bias in a one-dimensional oscillator

Moving the left wall from zero to \(1/\sqrt{2}\) raises the ground energy
of the **right pocket** by exactly one oscillator quantum. The potential
\(V(x)=x^2/2\) stays centered at zero. This deterministic CPU example
isolates a boundary error in imaginary-time projection. It samples no walkers
and makes no claim about other pockets or many-fermion nodal surfaces.

## Reproduce the calculation

Run from the checkout root in Bash with the research environment available.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
d=qc_research/r98-qmc-fixed-node
"$py" -B "$d/pin.py"
bash qc_research/check.sh r98-qmc-fixed-node
PYTHONPATH="$d" "$py" -B - <<'PY'
from math import sqrt
from fixed_node import project

origin = project(0.0)
shifted = project(1 / sqrt(2))
for state in (origin, shifted):
    print(state.x[0], state.energy, state.residual)
print("bias", shifted.energy - origin.energy)
PY
```

The pin prints the Hermite degree, wall, exact energy, sine mode count and
Ritz energy. The example prints the wall, projected energy and residual for
each pocket, then the energy difference.

## Independent references

With \(\hbar=m=\omega=1\), substituting
\(\psi_n=e^{-x^2/2}H_n(x)\) into the Schrödinger equation gives
\(H_n''-2xH_n'+(2E-1)H_n=0\). The physicists' Hermite equation thus gives
\(E=n+1/2\). At the largest root of \(H_n\) the wavefunction vanishes,
and it has no zeros further right. By Sturm oscillation this is the
Dirichlet ground state on that half-line. For \(H_1=2x\), the wall
\(a=0\) gives \(E=1.5\) and the continuation is odd. For \(H_2=4x^2-2\),
the largest root \(a=1/\sqrt{2}\) gives \(E=2.5\).

As a second check, use normalized sines
\(\sqrt{2/L}\sin(i\pi y/L)\) with \(y=x-a\) in \((0,L)\).
Product-to-sum and integration of the quadratic potential give

\[
H_{ij}=\tfrac12(i\pi/L)^2\delta_{ij}+C_{|i-j|}-C_{i+j},\qquad
C_0=a^2/2+aL/2+L^2/6,
\]
\[
C_r=\frac{aL[(-1)^r-1]+L^2(-1)^r}{(\pi r)^2}\quad(r>0).
\]

The standalone pin uses SciPy 1.18.1 `special.hermite`
(`special/_orthogonal.py`) and `linalg.eigh` (`linalg/_decomp.py`).
It requests only the lowest eigenvalue. At \(L=8\), 64 and 128 modes must
each agree with the analytic result within \(10^{-9}\). The dense reference
takes quadratic storage and cubic work in the mode count.

## Projection and error checks

`project(wall, *, length=8, h=1/128, dt=0.1, steps=120)` uses
\(N=L/h-1\) interior points. Choose a positive time step and step count,
and at least two whole grid intervals. The endpoints stay zero. The
centered difference Hamiltonian has diagonal \(h^{-2}+(a+jh)^2/2\) and
neighbors \(-1/(2h^2)\). Start with normalized \(y e^{-y^2}\).
Solve \((I+\Delta\tau H)v=u\) and set \(u=v/\|v\|_2\) at every step.
The factor \((1+\Delta\tau E)^{-1}\) suppresses excited modes relative
to the ground state. SciPy's `cholesky_banded` and `cho_solve_banded`
(`linalg/_decomp_cholesky.py`) factor the two bands once per call and
reuse them for all solves. Storage is \(O(N)\) and work is \(O(NK)\)
for \(K\) steps.

The result holds the full grid and Euclidean unit profile, initial and
final Rayleigh energies and \(\|Hu-Eu\|_2\). The default grid gives

| Wall | Exact | Projected | Absolute error |
| --- | ---: | ---: | ---: |
| 0 | 1.5 | 1.4999904632 | 0.000009537 |
| \(1/\sqrt{2}\) | 2.5 | 2.4999844204 | 0.000015580 |
| Difference | 1 | 0.9999939572 | 0.000006043 |

Both energies must decrease from their trial values and lie within
\(2\times10^{-5}\) of the exact energies. The bias tolerance is
\(3\times10^{-5}\). The tests require positive interiors, zero endpoints,
absolute Hermite overlap above 0.99999999 and odd continuation at zero.
Halving \(h\) from 1/64 must reduce each error by a factor between 3.5 and
4.5, consistent with second-order spatial error. At fine spacing, extending
\(L\) to 9 or using 240 steps of 0.05 must change each energy by less than
\(10^{-8}\). The final residual must be below \(10^{-7}\).

For a negative control, run this separately in the same shell. Comparing
the displaced pocket to the origin energy must exit with `AssertionError`.

```bash
PYTHONPATH="$d" "$py" -B - <<'PY'
from math import sqrt
from fixed_node import project
from test_fixed_node import assert_energy

assert_energy(project(1 / sqrt(2)).energy, 1.5)
PY
```
