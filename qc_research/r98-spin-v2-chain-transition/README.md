# Longitudinal transitions of an open six-spin chain

This CPU research example computes the zero-temperature response of six
spin-1/2 sites with five antiferromagnetic bonds. It uses the isotropic
Heisenberg Hamiltonian with free ends, exchange $J=1$, and $\hbar=a=1$.

$$
H=J\sum_{j=0}^{4}\mathbf S_j\cdot\mathbf S_{j+1},\qquad
\mathbf S=\boldsymbol\sigma/2,\qquad
A_q=\frac{1}{\sqrt{6}}\sum_{j=0}^{5}e^{-iqj} S_j^z.
$$

The six probes $q=2\pi k/6$ for $k=0,\ldots,5$ are Fourier samples.
There is no bond between sites 5 and 0. Each spectral line has gap
$\Delta_n=E_n-E_0$ and weight $w_{nq}=|\langle n|A_q|0\rangle|^2$.

$$
S^{zz}(q,\omega)=\sum_n w_{nq}\,\delta(\omega-\Delta_n),\qquad
M_p(q)=\sum_n \Delta_n^p w_{nq}\quad(p=0,1).
$$

Deltas have unit area with no broadening, extra $2\pi$ or spin multiplier.
Energies and $M_1$ are in $J$, weights and $M_0$ are dimensionless, and
the density has units $J^{-1}$. The example covers only this finite chain
and the longitudinal channel.

## Run from the worktree root

Use the local interpreter selected by the research runner in Bash.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-spin-v2-chain-transition
d=qc_research/$slug
PYTHONPATH="$d" "$py" -B - <<'PY'
from sector import solve

s = solve()
print(s.ground_energy, s.gaps[1], s.weights[1, 3])
print(s.m0.sum())
PY
"$py" -B "$d/pin.py"
bash qc_research/check.sh "$slug"
```

The first excited line is near $0.491581777J$ with weight $0.545628832$
at $q=\pi$. The total weight is $1.5$. The CPU entry point `sector.solve()`
returns a `Spectrum` with `ground_energy`, `q_indices`, sorted `gaps`, a
`weights` matrix indexed by gap then Fourier index, and vectors `m0` and
`m1` in the same Fourier order. The standalone pin prints one JSON object
with those fields, conventions, versions and direct moment checks.

## Two independent calculations

- **Full space.** The pin builds the bond from three Pauli tensor products
  divided by four and embeds it between identities with NumPy `kron`.
  NumPy `linalg.eigh` diagonalizes all 64 states. The pin checks that the
  ground state is unique and annihilated by total $S^z$. It applies each
  embedded $S_j^z$ to that state, then combines the six columns with explicit
  complex phases and projects onto every eigenvector.
- **Three spins up.** Both $H$ and $A_q$ conserve total $S^z$, so all
  longitudinal weight lies in the 20 configurations with three up spins.
  In this basis $S_j^z S_{j+1}^z$ contributes $+1/4$ for equal bits and
  $-1/4$ for unequal bits. The ladder terms exchange unequal bits with
  amplitude $1/2$. XOR flips the pair and a dictionary locates the row.
  SciPy `linalg.eigh(driver="evr")` solves this real block. NumPy
  `fft.fft(norm="ortho")` transforms the six local spin values per row.
  Multiplication by the ground amplitude gives the probe columns.
  One projection gives all transition amplitudes.

For dimension $D$ and $N$ sites, dense diagonalization costs $O(D^3)$
time and $O(D^2)$ storage. The projections cost $O(ND^2)$. The sector
uses $O(ND)$ bit operations for bonds and $O(DN\log N)$ for the transforms.
Both calculations form moments before grouping. Each group starts at its
lowest gap and includes gaps within $10^{-10}J$ of that first value.
Summing intensities with `numpy.add.reduceat` removes the dependence on
eigenvectors chosen inside a degenerate subspace. All 20 rows remain,
including the elastic line and dark states.

## Independent checks

The tests run the pin in a separate process and compare all gaps, weights,
the ground energy and both moments with absolute tolerance $10^{-12}$ in
the units above and zero relative tolerance. Fixed values come from the
pin's JSON output with NumPy 2.6.0. For $v_q=A_q|0\rangle$, completeness gives
$M_0=v_q^\dagger v_q$ and $M_1=v_q^\dagger(H-E_0)v_q$.

Opposite wavevectors have equal weights by complex conjugation. Thus
$M_1$ equals half the expectation of $[A_q^\dagger,[H,A_q]]$. Each bond
contributes $-(1-\cos q)/6$ times its transverse exchange energy. In a
singlet the transverse part is two thirds of the bond energy, giving
$M_1=-(1-\cos q)2E_0/(3\cdot6)$. Total $S^z=0$ kills the uniform probe,
and the singlet has zero local magnetization, so the elastic line vanishes.
Fourier orthogonality gives $\sum_q M_0=\sum_j\langle(S_j^z)^2\rangle=6/4$.
A test omits the Fourier normalization and confirms that the same check
rejects the resulting total of 9.
