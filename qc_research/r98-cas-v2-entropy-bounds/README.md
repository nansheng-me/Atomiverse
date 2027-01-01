# Orbital entropy and mutual information in a fixed spin sector

This CPU example takes a normalized pure state over orthonormal spatial
orbitals. Supply a mapping from equal-length tuples of integer occupations
to complex amplitudes. Python and NumPy integers can be mixed, including
signed and unsigned values. Floating-point occupations are invalid even
when integral. Use creation operators in increasing site order,
α before β within a site. The local indices 0, 1, 2 and 3 mean empty, α, β
and doubly occupied (D). All keys must have the same counts of α and β.
Convert any spin-block ordering, including its permutation signs, before
calling. The example does no orbital optimization or mixed-state analysis.

Run from the checkout root with the research interpreter.

```bash
slug=r98-cas-v2-entropy-bounds
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from entropy import orbital_entropies

state = {(1, 2, 0, 0): 0.5, (1, 0, 0, 2): 0.5,
         (0, 2, 1, 0): 0.5, (0, 0, 1, 2): 0.5}
result = orbital_entropies(state)
print(result.pairs[0, 2][4, 1])          # 0j
print(result.mutual_information[0, 2])  # ln(2) nats
PY
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
```

## Reading the result

`singles[i]` and `pairs[i, j]` are the 4 × 4 and 16 × 16 reduced density
matrices. Pair keys use zero-based indices with i < j and basis index
$4u_i+u_j$. The corresponding entropies are `single_entropies[i]` and
`pair_entropies[i, j]`. With eigenvalues $λ$, entropy in nats is
$S=-\sum_{λ>0} λ\ln λ$. The symmetric array `mutual_information` has
zero diagonal and $I(i,j)=S(i)+S(j)-S(ij)$ off diagonal, with no factor
of one half.

A fixed spin population makes the one-site matrix diagonal. The environment
determines both missing spin counts, so each diagonal entry is the sum of
squared amplitude magnitudes for that local state. Each sum uses NumPy’s
pairwise reduction over the selected weights so that many tiny terms
still contribute when the largest amplitude comes first.

For two sites, let $p_k$
be the occupation parity and $P(k)=\sum_{l<k}p_l$. Bringing sites i and j
to the front in order multiplies each determinant by

$$
(-1)^{p_i P(i)+p_j(P(j)-p_i)}.
$$

Only crossings between two odd sites change the sign. The code groups
identical remaining base-4 occupation strings into columns of $C$ and
stores the signed amplitudes in their pair rows. Then $CC^\dagger$ sums over
identical environments, preserving complex coherences. For M sites and K
determinants, grouping uses a lexicographic sort per pair, typically
$O(M K \log K)$ work per pair. The contraction costs $O(16^2 E)$ per
pair for E distinct environments. Scratch space scales as $O(MK+16E)$
and the returned pair matrices occupy $O(16^2 M^2)$ entries.

## Independent checks

The executable pin emits one JSON object with the basis, coefficient
triples `[occupations, real, imaginary]`, spectra, entropies and information.
It expands the full state and swaps adjacent axes, applying
$(-1)^{n(u)n(v)}$ for each crossing. NumPy 2.6.0 `outer`
(`numpy/_core/numeric.py`) forms the projector. After reshaping to
$(d,E,d,E)$ with E now the full environment dimension, `trace`
(`numpy/_core/fromnumeric.py`) contracts axes 1 and 3. The pin checks
Hermiticity and trace before `eigvalsh` (`numpy/linalg/_linalg.py`),
then checks positivity. Its $16^M$ projector entries limit this reference
to five sites. PySCF 2.15.1 `fci/direct_spin1.py` function `make_rdm12s`
returns particle densities, which generally cannot determine a two-site
density matrix.

Tests compare every reduction, including the complex (2, 2) spin sector
on four sites, and replay the serialized coefficients. A product has zero
information. The state $(|0,D⟩+|α,β⟩+|β,α⟩+|D,0⟩)/2$ gives $2\ln 4$.
In the example above, swapping sites 1 and 2 changes one sign. The two
contributions to the (4, 1) coherence cancel. Omitting that sign leaves
coherence 1/2 and changes the information from $\ln 2$ to $2\ln 2$.

The bounds are $0≤S(i)≤\ln 4$ and $0≤I(i,j)≤2\min(S(i),S(j))$.
Absolute tolerance is `1e-12` for squared norm, matrix entries, trace,
spectra and positivity, and `1e-12` nats for entropy and information.
Relative tolerance is zero. Only negative eigenvalues within tolerance
are treated as zero. Invalid occupations, mixed sectors, nonfinite
amplitudes and out-of-tolerance norms raise `ValueError`.
