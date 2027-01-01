# Spin stiffness from a twisted XX ring

This CPU research example computes the response of the **total** ground
energy to a twist of the closing bond. It uses a spin-½ ring of even length
$L \ge 4$, zero magnetic field, exchange $J=1$ and lattice spacing 1.
The twist $\phi$ is in radians. The stiffness convention is
$\rho=L E_0''(0)$.

## Run from the worktree root

```bash
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -B qc_research/r98-spin-spin-stiffness/pin.py
bash qc_research/check.sh r98-spin-spin-stiffness
PYTHONPATH=qc_research/r98-spin-spin-stiffness "$py" -B - <<'PY'
from xx_ring import ground_states, stiffness

states = ground_states(6, [0, 0.1, -0.1, 0.05, -0.05])
print(states[0])
print((4 * stiffness(6, states, 0.05) - stiffness(6, states, 0.1)) / 3)
PY
```

The pin command writes one JSON object per size and twist. The example
returns an energy near −2 with three up spins and a stiffness near 1/3.
A solver supplies a mapping from each twist to its (energy, up-spin count)
pair. Use the same length and supply both signs of every positive step
and zero for the finite differences.

## Spin calculation

On bond $(j,j+1)$ the Hamiltonian term is

$$
\frac{J}{2}\left(e^{i\theta_j} S_j^+ S_{j+1}^- +
e^{-i\theta_j} S_j^- S_{j+1}^+\right).
$$

Only $\theta_{L-1}=\phi$ is nonzero, with site $L$ identified with 0.
For each up-spin count $N=0,\ldots,L$, the basis consists of bit masks
with $N$ set bits. A pair of unlike bits can exchange. Each directed
exchange enters the matrix once, with conjugate amplitudes across the seam.
The basis, bulk matrix and seam indices are reused for every twist in the
sector. Both signs are solved independently.

Each block must be Hermitian before SciPy's
`scipy.linalg.eigvalsh(block, subset_by_index=(0, 0))` extracts its lowest
eigenvalue. The minimum over sectors gives $E_0$.
For $D_N=\binom{L}{N}$, dense diagonalization costs
$O(\sum_N D_N^3)$ per twist and storage is $O(\max_N D_N^2)$.
This limits the example to small rings.

## Independent reference

In the Jordan–Wigner representation a closing hop crosses $N-1$ fermions.
The sign $(-1)^{N-1}$ gives a boundary shift $\delta=0$ for odd $N$
and $\pi$ for even $N$. The spin calculation has no such sign.
In a separate process, `pin.py` sorts the levels
$J\cos[(2\pi m+\delta+\phi)/L]$ for $0\le m<L$ once per parity.
It extends each occupied sum by two levels, minimizes over all fillings
including the empty and full ring, and sums the winning prefix with
`math.fsum`. The two sorts cost $O(L\log L)$ per twist.

For $|\phi|<\pi$ the occupied momenta are consecutive and centered on
$\pi$ at zero twist. Summing their geometric series gives

$$
E_N(\phi)=-J\frac{\sin(\pi N/L)}{\sin(\pi/L)}\cos(\phi/L).
$$

This checks the sector sums and predicts half filling. Differentiating there
gives $\rho=J/[L\sin(\pi/L)]$. The centered estimate is

$$
\rho_h=\frac{L}{h^2}\big[(E_0(h)-E_0(0))+(E_0(-h)-E_0(0))\big]
=\rho\left(\frac{\sin(h/(2L))}{h/(2L)}\right)^2 .
$$

## Regression

At zero and both signs of 0.20, 0.10 and 0.05 radians, require half filling,
even energy and agreement with the reference within $10^{-12}$.
The finite-step formula must agree within $2\times10^{-10}$.
All tolerances are absolute. The positive errors $\rho-\rho_h$ must
decrease with both successive ratios in [3.99, 4.01]. The extrapolation
$(4\rho_{0.05}-\rho_{0.10})/3$ must miss the exact value by less than
$10^{-9}$.

Rounded errors from the CPU run follow. The last column is absolute.
The final digits can vary with the eigensolver.

| L | Exact stiffness (rounded) | h = 0.20 | h = 0.10 | h = 0.05 | Extrapolated error |
|---|---|---|---|---|---|
| 4 | 0.3535533905932738 | 7.3651e-5 | 1.8414e-5 | 4.6035e-6 | 9.73e-11 |
| 6 | 0.3333333333333333 | 3.0863e-5 | 7.7160e-6 | 1.9290e-6 | 1.99e-11 |
| 8 | 0.3266407412190942 | 1.7012e-5 | 4.2531e-6 | 1.0633e-6 | 5.67e-12 |

At fixed half filling the wrong boundary shift must fail the same energy
check by more than 0.1. At zero twist it gives −1 for four sites and
$-\sqrt{3}$ for six, covering both parities.
