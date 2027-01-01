# Triplet exchange cancellation in static Γ-point BSE

Run this CPU research check from the repository root with the environment
selected by the [scoped runner](../check.sh).

```bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/bse-triplet/pin.py
bash qc_research/check.sh bse-triplet
```

The [analytic pin](pin.py) emits one JSON line per λ with inputs, spatial
spectra, triplet multiplicities, projectors and tolerances. The [five tests](test_triplet.py)
cover the eigenpairs, spin sectors, response to changing λ and two negative
controls. They use real float64 orbitals, a closed shell, static screening and
the Tamm–Dancoff approximation (TDA). This finite Γ model excludes spin–orbit
coupling, finite momentum, quasiparticle shifts and coupling to de-excitations.
It makes no claim about a material, a GPU or the product API.

## What changes when exchange changes

One occupied orbital at 0 Ha and three virtuals at gap $g=0.5$ Ha give three
spatial transitions. The symmetric factors $L_{P,pq}$ in $\sqrt{\mathrm{Ha}}$
have occupied–virtual rows $0.04r$, $\lambda s$ and $0.02t$, with
$r=(1,1,1)$, $s=(1,-1,0)$ and $t=(1,1,-2)$. Only the first factor has nonzero
occupied–occupied and virtual–virtual blocks, $0.2$ and $0.30I+0.02rr^T$.

The rows are mutually orthogonal, so the auxiliary dielectric
$I+4L_{ov}L_{ov}^T/g$ is diagonal. Only its first entry contributes to
$W(00,ab)$. Set $c=0.2/(1+4\cdot0.04^2\cdot3/g)$. The triplet matrix is
$A=gI-c(0.30I+0.02rr^T)$. Its eigenvalues are $g-0.36c$ along $r$ and
$g-0.30c$ on the perpendicular plane. The projectors are $rr^T/3$ and
$I-rr^T/3$. The singlet adds twice the bare exchange, so the three shifts
along $r,s,t$ are $6(0.04)^2$, $4\lambda^2$ and $12(0.02)^2$ Ha.

The two lines of the offline pin give these energies in Ha.

| λ | Triplet along r | Triplet on s,t | Singlet along r | Singlet along t | Singlet along s |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 0.4306625577812019 | 0.4422187981510015 | 0.4402625577812019 | 0.44701879815100154 | 0.4522187981510015 |
| 0.07 | 0.4306625577812019 | 0.4422187981510015 | 0.4402625577812019 | 0.44701879815100154 | 0.4618187981510015 |

The regression requires a 0.0096 Ha increase for the singlet along $s$.
Both triplet levels and the entire triplet matrix stay fixed. Other entries
of $W$ can change.

## Independent spin check

The [CPU fixture](../fixtures/bse/bse.py) takes `solve(eps, eri, nocc)`.
The tests form chemist's integrals $V(pq,rs)=\sum_P L_{P,pq}L_{P,rs}$ with
contiguous orbital pairs. Transitions $(i,a)$ have virtual index fastest.
The same orbital energies give the screening gaps and the diagonal
$\Delta_{ia}=\epsilon_a-\epsilon_i$. With $K_{ia,jb}=V(ia,jb)$, the fixture
factors $CC^T=\mathrm{diag}(\Delta/4)+K$, solves $CB=V[ov,:]$ and forms
$W=V-B^TB$. It returns one root per spatial transition and eigenvectors
in columns for each channel.

Independently, [screen](../fixtures/bse/iterative.py) solves
$(I-V\,\mathrm{diag}(p))W=V$ in ordered pairs, with
$p_{ia}=p_{ai}=-2/\Delta_{ia}$ and zero elsewhere. The test constructs
$A_{ia,jb}=\Delta_{ia}\delta_{ij}\delta_{ab}-W(ij,ab)$ from that solution.
For hole/electron spins in order αα, ββ, αβ, βα it assembles

$$
H_{\sigma\tau,\rho\upsilon}
=\delta_{\sigma\rho}\delta_{\tau\upsilon}A
+\delta_{\sigma\tau}\delta_{\rho\upsilon}K.
$$

Only the normalized sum of αα and ββ sees $2K$. The normalized difference
and both spin flips each give $A$. The tests require zero cross terms,
all four projected spectra, all twelve spin roots and the cluster projectors.
Spatial ranks 1 and 2 become spin ranks 3 and 6, independent of rotations
within a degenerate eigenspace. For $n$ orbitals and $m$ transitions the
dense reference costs $O(n^6+(4m)^3)$ work and $O(n^4+(4m)^2)$ storage.
Only the check expands the spin space.

Absolute tolerance is $10^{-12}$ Ha for matrix entries, energies, splittings
and column residual norms, and $10^{-12}$ for orthogonality and projector
entries. Shapes and multiplicities must match exactly. Relative tolerance
is zero and nonfinite values fail. After checking clean inputs the tests
add $K$ to the triplet matrix and recompute its roots, then separately shift
the αβ block by $10^{-5}$ Ha. Each must fail its specific block comparison.

The screening and BSE conventions follow equations 11 and 1 of
[doi:10.1002/jcc.24688](https://doi.org/10.1002/jcc.24688) and PySCF 2.15.1
`pyscf/gw/bse.py` functions `_get_lpq_bar` and `bse_full_diagonalization`
(restricted `'t'` and `'s'`, `TDA=True`). The pin uses only the closed forms
above. Neither command invokes an external electronic structure engine.
