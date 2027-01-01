# Static charge response of a Hubbard dimer

This CPU research example checks a coupled-cluster sum over excited states
against the curvature of an independently constructed full-CI ground state.
It covers a two-site system with one up and one down electron at zero
temperature. The singles and doubles parametrization is exact here. The
calculation uses dense diagonalization and assumes a nonzero reference
overlap and resolved singlet energies.

## Run from the checkout root

Use the offline research environment with NumPy, SciPy and PySCF.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-cc-v2-response-sum
d=qc_research/$slug
PYTHONPATH="$d" "$py" -B - <<'PY'
from response import solve
spectrum = solve(t=1, u=4, b=0.6)
terms = spectrum.contributions()
print(terms, terms.sum(), "1/eV")
PY
"$py" -B "$d/pin.py"
bash qc_research/check.sh "$slug"
```

The two terms for this biased dimer are about 0.268044 and 0.029064 eV⁻¹.
Their sum is about 0.297108 eV⁻¹. The pin script prints one JSON record per
case with the input, versions, seven energies and both curvature estimates.

## Field and response

Let $Q=n_1-n_2$ count the charge imbalance, with both spins included.
For hopping $t>0$, interaction $U$, bias $b$ and field $F$, all in eV,

$$
H(F)=-t\sum_\sigma(c^\dagger_{1\sigma}c_{2\sigma}
+c^\dagger_{2\sigma}c_{1\sigma})
+U\sum_i n_{i\uparrow}n_{i\downarrow}+(b-F)Q.
$$

The sign of the field gives $\chi=\partial_F\langle Q\rangle|_0=-E_0''(0)$
in eV⁻¹. The spin-independent field preserves the singlet ground state's spin,
so the triplet contributes zero. In the even and odd orbital basis ordered
as $g^2,(gu+ug)/\sqrt{2},u^2$, the singlet matrices are

$$
Q=\sqrt{2}\begin{pmatrix}0&1&0\\1&0&1\\0&1&0\end{pmatrix},
\quad H(0)=\begin{pmatrix}
U/2-2t&0&U/2\\0&U&0\\U/2&0&U/2+2t
\end{pmatrix}+bQ.
$$

For the lowest eigenvector $c$ from NumPy `eigh`, set $x=c_1/c_0$ and
$y=c_2/c_0$. The only allowed entries of $T$ are $T_{10}=T_{21}=x$
and $T_{20}=y-x^2/2$. Since $T^3=0$, the exponentials
$S_\pm=I\pm T+T^2/2$ are exact and $S_+|g^2\rangle=c/c_0$.

Transform both operators with $\bar A=S_-AS_+$. Keep the orthonormal
eigenvectors $V$ of $H(0)$ in increasing energy order from the same solve.
The kets $R=S_-V$ and bras $L^\dagger=V^\dagger S_+$ of $\bar H$ satisfy
$L^\dagger R=V^\dagger S_+S_-V=I$ even for closely spaced, resolved roots.
The inverse transforms cancel between operators. Second-order perturbation
theory for $-FQ$ therefore gives

$$
M=L^\dagger\bar Q R,\qquad
\chi=2\sum_{n>0}\frac{M_{0n}M_{n0}}{E_n-E_0}.
$$

Only the ground row and column are needed. The two factors can differ,
and reciprocal rescaling of a ket and its bra leaves every product unchanged.
For singlet dimension $D=3$, the dense solve and transforms cost $O(D^3)$,
with $O(D^2)$ storage and $O(D^2)$ work for the transition elements.

## Independent reference and checks

The site-basis pin uses $h_{11}=-h_{22}=b-F$, $h_{12}=h_{21}=-t$
and only $(ii|ii)=U$ in chemist notation. PySCF 2.15.1
`pyscf/fci/direct_spin1.py` functions `make_hdiag` and `pspace` use
`FCImake_hdiag_uhf` and `FCIpspace_h0tril` in `pyscf/lib/mcscf/fci_contract.c`.
The script checks all four determinant addresses and matrix symmetry.
NumPy 2.6.0 `linalg.eigvalsh` finds the lowest energy at each field in a
single stack. With $K=7$ fields and $N=4$ determinants this costs
$O(KN^3)$ time and $O(KN^2)$ space. Both stencils share the same energies.

$$
\chi_h=\frac{E(-2h)-16E(-h)+30E(0)-16E(h)+E(2h)}{12h^2}.
$$

Truncation scales as $O(h^4)$ and roundoff as $O(\epsilon |E|/h^2)$.
The curvature pins use $t=1$ and $(U,b)=(0,0),(4,0),(4,0.6)$ in eV.
All tolerances are absolute.

- The estimates at 0.005 and 0.010 eV must agree within 2×10⁻⁸ eV⁻¹.
  The response must match the regenerated and fixed fine-step pins within
  5×10⁻⁹ eV⁻¹. At $U=b=0$, $E(F)=-2\sqrt{t^2+F^2}$ gives $2/t$
  within 10⁻¹² eV⁻¹ for the response sum.
- The inverse transform, reference state, left and right eigen-equations,
  overlap, closure, zero-field energy and rescaling checks use 10⁻¹²
  in the corresponding units. Both biased excitations must contribute.
  The eigenvector and transform checks also cover weak hopping at
  $(t,U,b)=(0.001,12,6)$ eV.
- As a negative control, substituting $R^\dagger$ for $L^\dagger$ at
  $U=4,b=0$ must produce a maximum overlap error above 0.1 and a
  susceptibility error above 0.1 eV⁻¹.
