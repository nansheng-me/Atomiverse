# Uniform Dzyaloshinskii–Moriya exchange on a spin chain

This CPU example checks when a site rotation can remove the axial
Dzyaloshinskii–Moriya (DM) interaction. An open chain retains only the
transverse magnitude. A ring also retains a twist on its closing bond.

## Run locally

From the research worktree root with the offline environment active, run

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
bash qc_research/check.sh r98-spin-dm-chain
"$py" -B qc_research/r98-spin-dm-chain/pin.py
PYTHONPATH=qc_research/r98-spin-dm-chain "$py" -B - <<'PY'
import numpy as np
from chain import hamiltonian

h = hamiltonian(length=5, j=0.8, jz=0.7, d=0.6, ring=True)
print(np.linalg.eigvalsh(h))
PY
```

The pin prints a JSON array with inputs, boundary, all sorted energies
including degeneracies, and analytic residuals where available. The last
command prints the 32 energies of the rotated five-site ring.

## Rotation and implementation

Use spin ½ with ℏ = 1, real couplings in a common energy unit and sites
$0,\ldots,L-1$. Each bond points from $a$ to $b=a+1$. Only a ring adds
$L-1\to 0$. With $X,Y,Z=\sigma_{x,y,z}/2$ the bond is

$$
H_{ab}=J(X_aX_b+Y_aY_b)+J_z Z_aZ_b+D(X_aY_b-Y_aX_b).
$$

The coefficient of $S^+_a S^-_b$ is $(J+iD)/2=R e^{i\phi}/2$, with
$R=\mathrm{hypot}(J,D)$ and $\phi=\mathrm{atan2}(D,J)$. Its adjoint has
the conjugate coefficient. For $U=\exp(i\phi\sum_a a Z_a)$, conjugation
by $U$ multiplies the forward coefficient by $e^{i(a-b)\phi}$. Thus
$UHU^\dagger$ has exchange $R/2$ on interior bonds and
$R e^{iL\phi}/2$ on the closing bond. The longitudinal coupling is unchanged.

In `chain.py`, `hamiltonian` returns this rotated complex matrix. Site zero
is the most significant bit and a set bit means down. Parallel spins add
$J_z/4$ and antiparallel spins add $-J_z/4$ to the diagonal. XOR flips
each down-up pair and the reverse entry receives the conjugate amplitude.
`gauge(length, j, d)` returns the diagonal of $U$ for broadcasting over
the rows and columns of the independent matrix.

These are small dense finite chains with $L\ge 2$. Both implementations
convert integer lengths to Python integers and use double precision for
real couplings, including unsigned NumPy inputs. For $N=2^L$, filling
the nonzero terms costs $O(LN)$ after allocating the $O(N^2)$ matrix.
Exact diagonalization costs $O(N^3)$. No thermodynamic limit is inferred.

## Independent checks

`pin.py` embeds each Cartesian product with identity factors using
PySCF 2.15.1 `pyscf/lib/numpy_helper.py` (`PauliMatrices`) and NumPy 2.6.0
`numpy/lib/_shape_base_impl.py` (`kron`). It checks Hermiticity before
SciPy 1.18.1 `scipy/linalg/_decomp.py` (`eigvalsh`, driver `evr`).
The candidate uses NumPy `numpy/linalg/_linalg.py` (`eigvalsh`).

- The open dimer has two levels at $J_z/4$ and two at $-J_z/4\pm R/2$.
- For an open three-site chain with only $D=1$, the one-down-spin
  sector has hopping $1/2$ and energies $0,\pm1/\sqrt{2}$. The two-down-spin
  sector has the same spectrum and the polarized states have zero energy.
- A down spin on the ring reverses two longitudinal bonds. Hopping to
  either neighbor gives a plane wave $e^{ika}/\sqrt L$ the energy
  $J_z(L-4)/4+J\cos k+D\sin k$, with $k=2\pi m/L$. Checking every
  component of $H\psi-E\psi$ fixes the sign of $D$ even when reversing
  it only permutes energies.

The tests use $J_z=0.7$, $(J,D)=(1,0),(0.8,\pm0.6)$ and, for open and
closed chains of four and five sites, an additional shift of $2\pi/L$
from the positive DM angle at fixed $R=1$. The ring flux then changes by
one full turn. Absolute limits are `1e-13` for Hermiticity and rotated
matrix entries and `1e-12` for spectra and analytic residuals, with zero
relative tolerance. The 19 cases gave maximum matrix and spectral errors
below `1.2e-16` and `2.5e-15` respectively. Forcing zero flux at positive
DM must fail the same spectral test by more than `0.1`. The observed
maximum level errors were `0.6000` and `0.7437` for four and five sites.
