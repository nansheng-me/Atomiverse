# Finite-bath hybridization and its first three moments

This CPU research example uses orthonormal impurity orbitals, a finite
noninteracting bath and chemical potential zero. It takes real pole energies
in eV (integer or floating dtype) and complex Hermitian positive semidefinite residues in eV². It does
no fitting, interacting impurity solve or DMFT iteration. Real-axis probes
are excluded. Near a pole, roundoff in the residue can be amplified by the
inverse distance to the pole.

## Run from the research checkout root

```bash
slug=r98-dmft-v2-bath-moments
source <(grep '^py=' qc_research/check.sh)
bash qc_research/check.sh "$slug"
"$py" -B "qc_research/$slug/pin.py"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from bath import Bath
from pin import A, B, ENERGIES, PROBES

bath = Bath(ENERGIES, [A, B])
print(bath.rank)
print(bath.hybridization(PROBES)[0])
print(bath.projected_hybridization(PROBES, [[0.25, 0.125], [0.125, -0.5]])[0])
print(bath.moments())
PY
```

Both evaluations return one complex matrix per frequency. For poles at
−1 and 2 eV, the noncommuting blocks
`A = [[1, -i], [i, 1]]` and `B = [[2, 1], [1, 1]]` have ranks 1 and 2.
The first probe, $z=i$ eV, gives
`[[-0.3-0.9i, -0.9-0.7i], [0.1+0.3i, 0.1-0.7i]]` eV.

## Reference and construction

[The scalar pin](pin.py) evaluates each entry independently and emits one
JSON record with row-major real/imaginary pairs. Expansion about infinity
for $|z|>\max_j|\epsilon_j|$ gives

$$
\Delta(z)=\sum_j\frac{R_j}{z-\epsilon_j}
=\sum_{k\ge0}\frac{M_k}{z^{k+1}},\qquad
M_k=\sum_j\epsilon_j^kR_j=(-1)^kA+2^kB
$$

where the last equality uses the example's poles in eV. The first three
coefficients have units eV², eV³ and eV⁴.

[Bath](bath.py) factors each block once. For
$\tau=64\epsilon_{\rm float64}\max(1\,\mathrm{eV}^2,\|R_j\|_F)$,
it rejects $\|R_j-R_j^\dagger\|_F>\tau$ or any eigenvalue below
$-\tau$. It retains only $\lambda>\tau$, forms
$V_j=U_j\sqrt{\Lambda_j}$ on that subspace and checks each entry of
$V_jV_j^\dagger$ against $R_j$ to absolute tolerance $\tau$.
Zero blocks contribute no columns. Concatenating the factors gives $V$,
with each pole repeated for its retained columns on the diagonal of $E$.
Scaling those columns computes $V(zI-E)^{-1}V^\dagger$ and
$VE^kV^\dagger$ directly.

For a separate check, assemble the Hermitian extension and solve for all
impurity columns together,

$$
H=\begin{pmatrix}h&V\\V^\dagger&E\end{pmatrix},\qquad
(zI-H)\begin{pmatrix}G\\X\end{pmatrix}=\begin{pmatrix}I\\0\end{pmatrix}.
$$

The lower block gives $(zI-E)X=V^\dagger G$, so $VX=\Delta(z)G$.
Keep both blocks and solve $G^T\Delta^T=(VX)^T$ for each probe.
This avoids subtracting $G^{-1}$ from $zI-h$, where two terms of order
$|z|$ cancel to leave a result of order $1/|z|$ at high frequency.

For $p$ blocks of dimension $d$, total retained rank $r$ and $f$ probes,
factorization costs $O(pd^3)$ and stores $O(dr+r)$ numbers after setup.
The grid costs $O(fd^2r)$ with bounded batches of weighted columns.
The projected check costs $O(f(d+r)^3)$.

## Regression and sources

[The tests](test_bath.py) compare every entry at $i$, $0.5\pm0.75i$ and
$-1+0.25i$ eV and all three moments with zero relative tolerance and
absolute tolerance $10^{-12}$ in each observable's units. Reflection gives
$\Delta(\bar z)=\Delta(z)^\dagger$. The signed imaginary part obeys

$$
\operatorname{sgn}(\Im z)\frac{\Delta-\Delta^\dagger}{2i}
=-|\Im z|\sum_j\frac{R_j}{|z-\epsilon_j|^2}\preceq0 .
$$

The maximum allowed eigenvalue is $10^{-12}$ eV. For a single pole at
zero with a two-by-two residue of all ones and $h=0$, the imaginary part
at $z=i\omega$ has eigenvalues $-2/\omega$ and zero in eV units.
The projected result must satisfy the same bound and match the scalar
pin at $\omega=15000$ and $10^9$ eV.

For the original two-pole example, holding the upper-plane
sign fixed while conjugating the probe reverses the inequality for this
bath. Doubling the off-diagonal entries of $A$ gives eigenvalues −1 and 3
eV². The constructor rejects that block. The raw pole sum at $-1+0.25i$
eV has a largest imaginary-part eigenvalue above 3 eV.

- [DMFT fixture](../fixtures/dmft/dmft.py), lines 25–38, 58–67, 75–104 and
  116–120. The conventions follow `local_matrix`, `fk_half`, `anderson_ed`
  and the scalar hybridization in `two_site_dmft`.
- PySCF 2.15.1, `pyscf/agf2/aux_space.py`, lines 45–56, 94–130, 176–229
  and 311–326. See `AuxiliarySpace.sort`, `get_array`, `eig`, `moment`
  and `SelfEnergy.get_greens_function` for coupling conventions and
  projection. The traced spectrum at lines 389–417 drops matrix entries.
  The example runs without PySCF.
- NumPy 2.6.0, `numpy/linalg/_linalg.py`, lines 375–465, 1246–1336 and
  1489–1632. The CPU routines use `solve`, `eigvalsh` and `eigh`.
