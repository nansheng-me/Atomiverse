# Periodic BSE exciton radius

This CPU research example measures the RMS electron–hole separation about
zero displacement for a supplied Tamm–Dancoff (TDA) state. It assumes zero
total momentum, one conduction and one valence orbital per cell, and a full
uniform mesh on a finite orthogonal 2D lattice. The radius depends on the
periodic cell. It excludes intra-cell orbital extent and does not extrapolate
to an infinite crystal or solve a BSE Hamiltonian.

## Run from the worktree root

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-bse-exciton-radius
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
import pin
from test_exciton_radius import exciton_radius

a, c, v = pin.states()["base"]
norm, probability, moment, rms = exciton_radius(a, c, v, pin.SPACING)
print(norm, moment, rms)
PY
```

The pin prints one JSON record with complex inputs as real/imaginary pairs
and the raw norm, normalized histogram, second moment and RMS for each case.
The CPU function takes complex coefficients with shape `(..., nx, ny)`,
unit-modulus conduction and valence phases on that mesh, and positive
spacings in bohr. Both calculations convert spacings to float64 before
scaling the grid so squared distances cannot overflow integer arithmetic.
Each phase array must broadcast to the coefficient shape.
A shared `(nx, ny)` mesh works for a batch. Expanding a mesh or state axis
raises `ValueError`, as does a zero or nonfinite raw norm in any state.
The coefficients use complex128 in C order with the y index fastest.

## Observable and independent check

For $N=n_x n_y$, let $U_{rk}=\exp(2\pi i\sum_j r_j k_j/n_j)/\sqrt N$
and $B_k=A_k c_k v_k^*$. The pair amplitude is

$$
\Psi_{eh}=\sum_k U_{ek}B_k U_{hk}^*
         =\operatorname{ifftn}_{\rm ortho}(B)_{(e-h)\bmod n}/\sqrt N .
$$

Each displacement $d$ occurs $N$ times. Let $f_d$ be the modulus of the
unitary inverse FFT. To preserve probabilities when the raw norm is
subnormal, the CPU path chooses a binary exponent $e$ per nonzero state
so that $1/2 \le 2^{-e}\max_d f_d < 1$. It forms $H_d=(2^{-e}f_d)^2$
and $P_d=H_d/\sum_d H_d$. Applying the doubled exponent to the sum
restores the raw norm $S=2^{2e}\sum_d H_d=\sum_k |A_k|^2$ by unitarity.
For spacings $a_j$ the reported quantities are

$$
M_2=\sum_d P_d\sum_j a_j^2\min(d_j,n_j-d_j)^2,\qquad R=\sqrt{M_2}.
$$

The FFT takes $O(N\log N)$ work and $O(N)$ storage per state. The dense
pin builds $U$ as a Kronecker product of conjugated unitary DFT matrices,
scales its columns by $B$, multiplies by $U^\dagger$ and bins all
$|\Psi_{eh}|^2$ by displacement. It searches nine periodic images for
each shortest distance. This costs $O(N^3)$ work and $O(N^2)$ storage.

On a 5 × 4 grid with spacings (2, 3) bohr, the prescribed amplitudes
$(1,2i,-3)/\sqrt{14}$ at (0, 0), (4, 1), (2, 2) give the inputs by an
explicit negative-sign unitary Fourier sum with $c=v=1$. The probabilities
$(1,4,9)/14$ weight squared distances (0, 13, 52) bohr². Thus
$M_2=260/7$ bohr² and $R=6.09449400220044$ bohr.

- Multiplying $c,v$ by distinct nonlinear phases $e^{i\theta_c},e^{i\theta_v}$
  and $A$ by $e^{i(\theta_v-\theta_c)}$ preserves $B$. A global phase on
  $A$ also preserves the density. Scaling by $2+3i$ gives $S=13$ with
  unchanged normalized results.
- Multiplying only $A$ by $e^{-2\pi i k_y/4}$ translates the density by
  +1 in y. Squared distances become (9, 40, 25) bohr², giving
  $M_2=197/7$ bohr² and $R=5.30498417932204$ bohr.

The checks use zero relative tolerance and absolute tolerance $10^{-12}$
for each probability, mass and norm, $10^{-12}$ bohr² for the moment and
$10^{-12}$ bohr for the RMS on this grid.

## Conventions and sources

- PySCF 2.15.1 `pyscf/pbc/tools/k2gamma.py` uses a positive unitary phase
  in `get_phase` and conjugates the second index in `to_supercell_ao_integrals`.
  Its `pyscf/gw/bse.py` function `bse_full_diagonalization` supplies TDA
  transition vectors. The local `qc_research/fixtures/bse/bse.py` function
  `solve` assumes real Γ-point inputs. Neither computes this radius.
- The dense pin uses SciPy 1.18.1 `scipy/linalg/_special_matrices.py`
  (`dft` with `scale="sqrtn"`) and NumPy `kron`. The CPU calculation uses
  NumPy 2.6.0 `numpy/fft/_pocketfft.py` (`ifftn` with `norm="ortho"`).
