# Forward walking for a harmonic oscillator

For a one-dimensional oscillator in units $\hbar=m=1$, take
$H=(-d^2/dx^2+\omega^2x^2)/2$ and finite $\alpha,\omega>0$.
The ground and trial wavefunctions are proportional to
$e^{-\omega x^2/2}$ and $e^{-\alpha x^2/2}$, respectively.
The CPU function `moments(alpha, omega)` returns the mixed moment of
$x^2$, its forward-walking estimate and their signed difference, all in
units of length squared.

The mixed density $\psi_T\psi_0$ has exponent $q=(\alpha+\omega)/2$.
In the infinite-projection limit the expected descendant weight is
proportional to $\psi_0/\psi_T\propto e^{(\alpha-\omega)x^2/2}$.
After normalization the weighted density is $\psi_0^2$.

With $z=\sqrt q\,x$, the mixed measure becomes proportional to
$e^{-z^2}dz$. For the physicists' Gauss–Hermite nodes and weights $(z_i,w_i)$,
set $v_i=w_i \exp\left(\frac{\alpha-\omega}{2q}z_i^2\right)$. The CPU calculation uses
$M=(\sum w_i z_i^2/\sum w_i)/q$ and $F=(\sum v_i z_i^2/\sum v_i)/q$.
Halving each width before adding and scaling only the final averages
avoids overflow in the width sum and in individual squared positions.
SciPy's `roots_hermite` supplies the rule once. The mixed average of $z^2$
is constant. Each case takes linear work and storage in the number of nodes.

## Independent check

PySCF 2.15.1 (`pyscf/gto/mole.py`, `gaussian_int`) evaluates the half-line
integral $I_n(c)=\Gamma((n+1)/2)/(2c^{(n+1)/2})$. Evenness cancels the
factor of two in $I_2/I_0$. Using $c=q$ and $c=\omega$ gives
$M=1/(\alpha+\omega)$, $P=1/(2\omega)$ and
$M-P=(\omega-\alpha)/(2\omega(\alpha+\omega))$.

| $\alpha$ | $\omega$ | Mixed $M$ | Pure $P$ | Bias $M-P$ |
| --- | --- | --- | --- | --- |
| 1/2 | 1 | 2/3 | 1/2 | +1/6 |
| 1 | 1 | 1/2 | 1/2 | 0 |
| 2 | 1 | 1/3 | 1/2 | −1/6 |
| 3/4 | 3/2 | 4/9 | 1/3 | +1/9 |

The tests compare $(M,F,M-F)$ with the independently pinned values above
at absolute tolerance `1e-12` and zero relative tolerance. For equal widths
$a=10^{-307}$ and $10^{308}$ the tests require $aM=aF=1/2$ within
`1e-15` absolute error and exactly zero bias. Omitting the
descendant weight leaves $M$ and misses $P$ by more than 0.1 in every
mismatched case. The fixed 64-node float64 rule is validated for these
cases. The moments must fit in float64. Extreme width ratios can underresolve
the pure density. This deterministic limit excludes finite projection times,
stochastic branching and population errors.

From the checkout root in the offline research environment, run the pin
in its own process, evaluate one example and run the scoped tests.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-qmc-forward-walking
d=qc_research/$slug
"$py" -B "$d/pin.py"
PYTHONPATH="$d" "$py" -B -c 'from forward_walking import moments; print(moments(0.5, 1))'
bash qc_research/check.sh "$slug"
```
