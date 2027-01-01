# Projected silicon Green matrix

This CPU replay checks all 16 complex entries of the single-shot, noninteracting
local Green matrix for four silicon bond orbitals at eight equally weighted k points.
The self-energy is zero. There is no impurity solve or self-consistency loop.

## Run offline

From the checkout root, with the research Python environment available, run

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-dmft-v2-projected-replay
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
```

The [pin](pin.py) prints one JSON line in the original orbital basis. Each
complex number is a `[real, imaginary]` pair. The six `z` values index the six
4 × 4 `green` matrices. The three `moments` matrices are ordered by increasing
power from 0 through 2. The record includes units.

## Independent checks

The [projection script](../fixtures/project.py) takes the unitary polar factor
$U_k$ of each overlap between Bloch states and normalized trial orbitals by SVD.
The replay reads [the archive](../fixtures/projected.npz) directly. Running
the projection script would overwrite it.
For energies $E = 27.211386\,\mathrm{bands\_ha}$ in eV, the archived matrix is
$H_k = U_k^\dagger \operatorname{diag}(E_k) U_k$. The
[replay tests](test_projected_replay.py) check this convention with
`wannier_h(2 * bands_ha, gauge)`, whose input is in Ry.

The [dense CPU routines](../fixtures/dmft/dmft.py) normalize weights in
`local_matrix(z, h, weights, sigma)`. With unit weights and zero self-energy,
the first return value is $G(z)=\frac18\sum_k(zI-H_k)^{-1}$. The tests also
rescale every weight by 3.7. The second return value is unused.

The pin reads only the bands and gauge. For a common unitary $Q$, set
$V_k=U_k Q$. By the spectral theorem,

$$
R_{kb,ij}=\overline{V_{kbi}} V_{kbj}/8,\qquad
G_{ij}(z)=\sum_{kb}\frac{R_{kb,ij}}{z-E_{kb}},\qquad
(M_p)_{ij}=\sum_{kb}E_{kb}^p R_{kb,ij}.
$$

The 32 rows of the residue matrix each hold 16 entries. Multiplying by the
reciprocal and power tables costs $O((N_z+3)N_k N_b N_{orb}^2)$ without
diagonalization or inversion. Summing the scalar band resolvents with weight
1/8 provides a separate trace check.

Use $z=\mu+i\omega$ with $\mu=\max(E)+0.2=6.766480323599033$ eV.
The new frequencies are 0.19, 1.37 and 5.23 eV and $(2n+1)\pi/\beta$ for
$n=64,93,127$ at $\beta=40$ eV⁻¹. The 64 archived values already include
$\mu$ and serve only to check provenance.

The tests rotate the dense input as $Q^\dagger H_k Q$ and check that each
matrix transforms as $Q^\dagger X Q$ with unchanged trace. They use $I$,
$D=\operatorname{diag}(\exp(i[0,0.3,-0.8,1.4]))$ and $D F_4$, where
$(F_4)_{ab}=\exp(2\pi i a b/4)/2$ with indices starting at zero.
Reversing the rotation to $D H_k D^\dagger$ preserves the trace but must
change a Green matrix entry by more than 0.1 eV⁻¹.

## Moment extraction and accuracy

In the expansion $G(z)=\sum_{p\ge0}M_p/z^{p+1}$, the first coefficients are
$I$, the mean of $H_k$ and the mean of $H_k^2$. To measure each coefficient
from the dense solver, average $z_j^{p+1}G(z_j)$ over
$z_j=R\exp(2\pi i j/64)$ at both 16 and 32 eV. The roots of unity leave
only aliases $M_{p+64l}/R^{64l}$ for positive integers $l$. With
$A=6.56649$ eV bounding every absolute band energy and $r=(A/R)^{64}$,
the entrywise alias bound $A^p r/(1-r)$ is below $8\times10^{-24}$ eV²
for $p=2$ even at 16 eV.

All comparisons use maximum absolute entry errors with zero relative tolerance
and reject NaNs. The limits are 1e-12 for unitarity, normalization and
$\operatorname{tr} M_0=4$, 1e-12 eV⁻¹ for $G$ and its trace, 1e-12 eV
for $z$, $H$ and $M_1$, and 1e-11 eV² for $M_2$. Moment traces use the
same limits as their matrices.
