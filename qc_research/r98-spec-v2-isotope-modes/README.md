# Isotope shifts of bent water

This CPU research example changes the nuclear masses of one equilibrium
harmonic model. It predicts the following shifts for isolated modes. The
values come from the analytic calculation in [pin.py](pin.py).

| Mode | H₂O (cm⁻¹) | D₂O (cm⁻¹) | H − D (cm⁻¹) | D / H |
| --- | ---: | ---: | ---: | ---: |
| Bend | 1838.426981 | 1339.624025 | 498.802955 | 0.728679485 |
| Symmetric stretch | 3887.959183 | 2815.082150 | 1072.877033 | 0.724051364 |
| Antisymmetric stretch | 3944.214838 | 2889.987445 | 1054.227393 | 0.732715525 |

The prescribed force constants describe a local model with no electronic
solve, anharmonicity, intensities or isotope-dependent geometry. The
[isotope fixture](../fixtures/isotopes.csv) supplies labels and arithmetic
conventions only. It gives no geometry or Hessian to reproduce or fit.

## Run offline

From the worktree root with the offline environment active, run the pin for
one JSON record with full precision, versions, SI constants and PySCF checks.
The scoped test command also exercises HDO and the crossing controls.

```bash
source <(grep '^py=' qc_research/check.sh)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
slug=r98-spec-v2-isotope-modes
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
```

In the same shell, compute the matched redshifts and ratios directly.

```bash
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from modes import D, H, OXYGEN, solve, track, water

xyz, b, k = water()
h = solve(xyz, (OXYGEN, H, H), k)
d = solve(xyz, (OXYGEN, D, D), k)
for i, j in track(h, d, b):
    if len(i) == 1:
        print(i.item(), (h.cm[i] - d.cm[j]).item(), (d.cm[j] / h.cm[i]).item())
    else:
        print("unresolved", sorted(h.cm[i]), sorted(d.cm[j]))
PY
```

## Model and CPU calculation

Oxygen sits at the origin. The two terminal positions in bohr are
$r(\pm\sin(\theta/2),0,\cos(\theta/2))$ with $r=1.81$ and
$\theta=104.5^\circ$. The ¹⁶O, ¹H and ²H masses are 15.99491461957,
1.00782503223 and 2.01410177812 u. Use radians for the angle displacement.

$$
q=((\delta r_1+\delta r_2)/\sqrt2,(\delta r_1-\delta r_2)/\sqrt2,r\delta\theta),
\qquad F=\mathrm{diag}(0.55,0.55,0.06)\ E_h/a_0^2.
$$

For bond directions $u,v$ and $c=\cos\theta$, $s=\sin\theta$, each bond
length has its direction as terminal gradient. The bend has terminal gradients
$(cu-v)/s$ and $(cv-u)/s$. Oxygen carries the negative sum. At equilibrium
the energy $q^T F q/2$ gives $K=B^T F B$ for $B=\partial q/\partial x$.
Build this Hessian once per field and keep it fixed across substitutions.

[solve](modes.py) takes positions (3 by 3), three masses and the 9 by 9
Hessian in atom-major xyz order. It returns ascending squared frequencies
and Cartesian mode columns. Let $D$ repeat each mass on three diagonal
entries. For each isotope, form the six columns of $R$ from translations
and rotations about the new mass center. SciPy's `null_space` (GESDD)
gives $Z=\mathrm{null}(R^TD)$ with three columns. SciPy's `eigh` (type 1,
GVD) solves

$$
(Z^T K Z)y=\lambda(Z^T D Z)y,\qquad U=Zy.
$$

This enforces $R^TDU=0$ and $U^TDU=I$ without constructing a projector or
inverting the metric. For Cartesian dimension $n$ the dense solve takes
$O(n^3)$ work and $O(n^2)$ storage. The implementation assumes a nonlinear
triatomic molecule with three positive vibrations.

Restore a common atom order before calling `track`. Within each spectrum,
group connected roots with
$|\lambda_i-\lambda_j|/\max(\lambda_i,\lambda_j)\le 10^{-6}$.
For each group $A$, SciPy's `orth` gives an orthonormal basis $Q_A$ of the
internal displacements $BU_A$. Each member receives the same matrix
$P_A=Q_AQ_A^T/|A|$. The score for pairing a member of $A$ with one of $C$ is

$$
\mathrm{tr}(P_A P_C)=\frac{\|Q_A^TQ_C\|_F^2}{|A|\,|C|}.
$$

This averages squared overlaps over the two bases. It preserves the
squared cosine for isolated modes and depends only on the spans for close
groups. For the three vibrations, evaluate all six assignments and retain
every pairing within $10^{-12}$ of the best total score. Merge modes that
share possible partners, including chains. This exhaustive search costs
$O(m!\,m)$ after scoring for $m=3$ and is specific to this triatomic model.
Compare each unresolved set by its unordered spectrum and, at the same
masses, the span of $D^{1/2}U$ with `check_span`. Individual labels and
shifts inside the set remain unresolved.

## Independent checks

For equal terminal mass $m$ and oxygen mass $M$, the analytic pin evaluates
$G$ from geometry alone. Its diagonal is
$(1/m+(1+c)/M,1/m+(1-c)/M,2/m+2(1-c)/M)$ and its only off-diagonal
entries are $G_{13}=G_{31}=-\sqrt2 s/M$. For $X=\sqrt F B D^{-1/2}$,
$A=\sqrt F G\sqrt F=XX^T$ has the same nonzero roots as $X^TX$.
The antisymmetric root is $A_{22}$. The other two are
$(A_{11}+A_{33}\pm\mathrm{hypot}(A_{11}-A_{33},2A_{13}))/2$.
This constant-cost calculation uses no Cartesian modes or matching.
Convert each root to cm⁻¹ with
$\sqrt{\lambda E_{h,\mathrm J}/(u_{\mathrm{kg}} a_{0,\mathrm m}^2)}/(200\pi c_{\mathrm{m/s}})$
using PySCF 2.15.1 values from `pyscf/data/nist.py`.

For H₂O, D₂O and HDO, PySCF's `pyscf/hessian/thermo.py` function
`harmonic_analysis` takes explicit masses and the same Hessian in
atom, atom, xyz, xyz order. It uses QR and the mass-weighted rigid-motion
projector, then solves a standard symmetric eigenproblem. Require zero
frequency errors and three real positive frequencies. Across all six atom
orders compare mass-weighted projectors after restoring rows. Absolute limits
are 10⁻⁷ cm⁻¹ for frequencies and redshifts, 10⁻¹⁰ for ratios and 10⁻¹¹ for
projectors, mass Gram entries, normalized rigid overlaps and relative
eigenpair residuals. All numerical comparisons use zero relative tolerance.

The crossing test sets $F_{22}=\lambda_+(1+\epsilon)/G_{22}$ for H₂O with
$\epsilon=0,\pm10^{-7}$. The ordered stretches exchange character across
zero. Sorted roots must agree within 10⁻¹² in $E_h/(u a_0^2)$ and the
largest principal angle must stay within 10⁻⁹ rad under sign changes,
swaps and 45° rotations. Residuals apply only to original eigenvectors.
Mixing in the bend must fail the span check. A separate field with
$F_{22}=0.53$ reverses the isolated stretches between isotopes.
With $F=\mathrm{diag}(0.55,0.5381394997431062,0.19)$ the H₂O stretches
coincide. The isolated mode pairs with the lowest HDO root even after
rotating the stretch basis by 45° or exchanging the hydrogens and restoring
Cartesian row order. A tie between isolated assignments leaves only the
affected labels unresolved.

Adding $10^{-3}DR(R^TDR)^{-1}R^TD$ leaves the projected roots unchanged
while the three lowest unprojected roots are rigid motions.
