# Dielectric loss and Kramers–Kronig dispersion

This CPU research example checks a single, linear, scalar Lorentz oscillator
with the time convention $e^{-i\omega t}$. It assumes finite positive
background $\epsilon_\infty$, natural frequency $\Omega$, damping $\gamma$
and strength $F$. Use the same angular-frequency unit for $\omega$, $\Omega$
and $\gamma$, and its square for $F$. Permittivity and loss are dimensionless.

## Run from the worktree root

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/spec-dielectric "$py" -B - <<'PY'
from dielectric import Lorentz, kk_real

model = Lorentz(background=1.0, natural=1.0, damping=0.25, strength=1.25)
epsilon, loss = model.response([-1.0, 0.0, 1.0])
real, error = kk_real(lambda x: model.epsilon(x).imag, 1.0, model.background, 8 * model.natural)
print(epsilon, loss, real, error)
assert epsilon[2] == 1 + 5j and abs(loss[2] - 5 / 26) <= 1e-12
assert abs(real - 1) <= 1e-9 and error <= 1e-10
PY
"$py" -B qc_research/spec-dielectric/pin.py
bash qc_research/check.sh spec-dielectric
```

The second Python command emits one JSON object per probe. The last command
runs the scoped unit tests, the dispersion regression and the negative controls.

## Response and independent reference

For a unit field, $\ddot P+\gamma\dot P+\Omega^2P=F E$. Eliminating the
velocity gives the response used by [dielectric.py](dielectric.py).

$$
\epsilon(\omega)=\epsilon_\infty+\frac{F}{\Omega^2-\omega^2-i\gamma\omega},
\qquad L(\omega)=-\operatorname{Im}(1/\epsilon).
$$

`Lorentz.epsilon` accepts finite signed real scalars or arrays.
It evaluates $\Omega^2-\omega^2$ as $(\Omega-\omega)(\Omega+\omega)$
so that the real part equals the background exactly at $\omega=\pm\Omega$.
`Lorentz.response` returns the pair $(\epsilon,L)$ with the probe shape.
The absorption $\operatorname{Im}\epsilon$ and longitudinal loss $L$
are odd and positive for positive frequencies. The vector path uses
float64 probes and complex128 arithmetic, with linear work and storage
in the probe count.

[pin.py](pin.py) independently solves for $P$ and $V=\dot P$ at each probe.

$$
\begin{pmatrix}-i\omega&-1\\\Omega^2&\gamma-i\omega\end{pmatrix}
\begin{pmatrix}P\\V\end{pmatrix}
=\begin{pmatrix}0\\F\end{pmatrix}.
$$

NumPy 2.6.0 `numpy.linalg.solve`
(`numpy/linalg/_linalg.py`, LAPACK gesv) uses a stack of complex two-by-two
matrices and one right-hand side. This also takes linear work and storage.
Friction dissipates the cycle-averaged power $\gamma |V|^2/(2F)$.
Equating it to $\omega\operatorname{Im}P/2$ gives an independent absorption
$A=\gamma |V|^2/(F\omega)$ for nonzero frequencies, with $A(0)=0$.
The oracle checks $A$ against $\operatorname{Im}P$ before emitting
$\epsilon_\infty+P$ and $L=A/|\epsilon|^2$.

## Dispersion regression

The poles lie in the lower half-plane, and the response above the background
decays as $1/\omega^2$. Causality therefore implies

$$
\operatorname{Re}\epsilon(\omega)=\epsilon_\infty+
\frac{1}{\pi}\operatorname{PV}\int_{-\infty}^{\infty}
\frac{\operatorname{Im}\epsilon(x)}{x-\omega}\,dx.
$$

`kk_real(imaginary, omega, background, radius)` needs a scalar callback over
the whole real axis. It returns the real part and estimated absolute error.
Choose a split radius $R>|\omega|$. A single adaptive interval may miss
the absorption peak entirely when $R$ and $\Omega$ differ by many orders
of magnitude. The resulting error estimate can be small even when the
reconstruction returns only the background.

For a single Lorentz oscillator, $|\operatorname{Im}\epsilon(x)|$ has one
maximum for $x>0$. Starting at $R$, compare the callback magnitude at
successive halvings and doublings while it increases, even across the
probe frequency. Reflect the resulting boundaries about zero. Omit a
boundary at $\pm s$ when $0.75s < |\omega| < 1.5s$ to keep the pole
inside one band and away from its endpoints. If this removes the outer
boundary, extend the finite region to $2R$.

On each piece, $x=su$ gives $dx/(x-\omega)=du/(u-\omega/s)$.
SciPy 1.18.1 `scipy/integrate/_quadpack_py.py` uses `quad` with Cauchy
weight (QAWCE) only on the band containing $\omega$, passing
$\operatorname{Im}\epsilon(su)$ as the numerator. Each finite band uses
the larger absolute endpoint as its scale $s$. Ordinary quadrature covers
the other bands and two improper integrals (QAGIE) cover the tails
at the outermost scale. The number of bands grows logarithmically with the
ratio of the outer and inner radii. Work per probe scales with the total
adaptive sample count. Each piece
uses absolute and relative tolerances of $10^{-11}$ and at most 200
subintervals. Integration warnings, nonfinite results and summed error
estimates divided by $\pi$ above $10^{-10}$ fail the check.

As a resolution check, SciPy's bounded `minimize_scalar` searches for the
maximum absorption magnitude between half and twice the best trial scale.
On each half-axis the quadrature must sample both flanks of the peak at
or above half height. An unresolved peak raises `ArithmeticError`, including
when absorption underflows throughout the search. This check detects a
missed line but cannot certify accuracy for arbitrarily narrow lines.

[Test cases](test_dielectric.py) use $(\epsilon_\infty,\Omega,\gamma,F)$
equal to $(1,1,0.25,1.25)$ and $(2,1.5,0.5,0.75)$ at
$\omega/\Omega=0,\pm0.5,\pm0.95,\pm1,\pm1.05,\pm2$.
The first case has the undamped limit of the
[two-level screening example](../fixtures/gw/test_gw.py).
The second checks restoration of a non-unit background.
The absolute tolerance is $10^{-12}$ for the offline pins, power, real
and imaginary components, loss, parity and DC zeros. At every nonnegative
probe, both $R=8\Omega$ and $16\Omega$ must reproduce the dense and direct
real parts and agree with each other within $10^{-9}$ absolute.
For the first case, probes at $\pm 10^4$ must also match the dense result
within $10^{-9}$ at $R=20000$ and $30000$. These exercise a pole on an
original band boundary and one inside a band.
The dispersion test repeats the first oscillator at $\Omega=10^{15}$ rad/s,
keeping $\gamma/\Omega$ and $F/\Omega^2$ fixed. Both radii must recover
$\epsilon(0)=2.25$. For all three cases, splits at $R=10^{-15}$ in the
chosen frequency unit and $R=10^{15}\Omega$ must also recover the dense
DC result and $\epsilon_\infty+F/\Omega^2$ within $10^{-9}$.
A separate direct check uses $\Omega=95.97$ and
$\gamma=\Omega/10^4$ at both resonances for scalar and array probes.

Conjugating the resonant response must fail the absorption sign check.
Reversing only the loss must also fail. Halving the complete imaginary
spectrum preserves its sign but misses the DC real part by $F/(2\Omega^2)$.
These tests cover finite damping in a scalar model. They do not establish
accuracy for unresolved narrow lines, multiple peaks, sampled spectra,
anisotropic media or material-specific screening. The scale search assumes
that the callback magnitude is representable at the trial frequencies.
