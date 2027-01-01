# Polarized oscillator strengths of a degenerate singlet pair

Run from the worktree root in Bash. The first command checks the CPU result.
The last command prints one JSON record with the inputs and exact reference
strengths in direction order. It needs Python 3.12 for `math.sumprod`.

```bash
bash qc_research/check.sh bse-oscillator
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/bse-oscillator/pin.py
```

## Observable

In [the CPU check](test_oscillator.py), call
`oscillator_strengths(energy, vectors, dipoles, directions)` with one common
excitation energy in Ha, the orthonormal columns of a complete singlet
manifold, spatial transition dipoles in bohr in the same transition order,
and one finite, nonzero real Cartesian direction per row. Each row is divided
by its largest absolute component before Euclidean normalization. This keeps
the squared norm between 1 and 3 even for very small or large directions.
The result contains a dimensionless total per direction and a
root-by-direction array of weights.

For unit polarization $e$, a restricted Tamm–Dancoff (TDA) singlet has
transition amplitude $\sqrt{2}\,C^\dagger D e$. The two spin contributions
add coherently. The oscillator strength summed over roots is

$$
f(e)=4\omega\lVert C^\dagger D e\rVert^2.
$$

Replacing $C$ by $CU$ for unitary $U$ preserves this norm even when individual
weights change. The mean over three orthogonal axes is the sum of the
isotropic strengths $(2/3)\omega |\mu|^2$ per root. This normalization follows
PySCF 2.15.1, `pyscf/gw/bse.py`, `_get_oscillator_strength`, with $Y=0$.

For $t$ transitions, $m$ roots and $k$ directions the CPU computes
$C^\dagger D$ once, then multiplies by all normalized directions together.
The two products cost $O(3tm+3mk)$ and avoid a $t\times t$ projector.
The fixture diagonalizes each spin sector once for the whole check.

## Independent reference and regression

[The fixture solver](../fixtures/bse/bse.py) uses one occupied orbital at
−0.3 Ha and three empty orbitals at 0.2 Ha in this example. Set
$g=(1,2,3)^T$, $B_{0a}=B_{a0}=g_a/10$ for $a=1,2,3$, all other entries zero,
and $V_{pqrs}=B_{pq}B_{rs}$. The zero $00$ pair row survives static screening,
so $W_{00,ab}=0$. The singlet matrix is
$H=\Delta I+2gg^T/100$ with $\Delta=1/2$ Ha. Its roots are 0.50, 0.50 and
0.78 Ha. The isolated root is parallel to $g$.

[The exact pin](pin.py) uses integer dot products and rational arithmetic.
For dipole rows $(1,0,0),(0,2,0),(1,1,1)$ and integer direction $p$, let
$b=Dp$. Subtracting the isolated component from closure gives

$$
f(p/\lVert p\rVert)=4\Delta
\frac{(b\cdot b)(g\cdot g)-(b\cdot g)^2}{(g\cdot g)(p\cdot p)}.
$$

The regression checks $x,y,z,x+y,x+z,y+z,x+y+z$ before and after a 45°
rotation, column exchange and complex unitary mixing. The last direction
is dark because $Dp=g$. Rescaling alternate rows by $2\times10^{-162}$
and $-1.5\times10^{308}$ must preserve both totals and per-root weights.
The checks use absolute tolerance $10^{-12}$ Ha for
energies and residuals, $10^{-12}$ for orthonormality, unitarity and
strengths, zero relative tolerance and no NaN matches. At least one root
weight must change by more than $10^{-6}$. Swapping the dipole columns
for $x$ and $y$ must preserve the Cartesian mean while shifting the $x$
strength by more than $10^{-3}$ and failing the directional comparison.

This finite Γ-point model uses supplied length-gauge dipoles and real spatial
orbitals. It assumes exact degeneracy and includes only the resonant block.
It gives no material spectrum, periodic velocity matrix elements, or
convergence evidence for a band or wave-vector grid. The silicon fixture
lacks dipoles. PySCF's periodic `pbc/tdscf/rhf.py` uses the velocity gauge.
