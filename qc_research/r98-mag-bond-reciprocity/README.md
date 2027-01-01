# Periodic exchange bond reciprocity

This CPU research example checks a list with one record per physical bond.
Each endpoint is an integer site label and a triple of integer lattice indices.
A masked label or cell component raises `ValueError` during construction and
directed lookup. Its hidden value cannot select a bond or trigger a duplicate.

The exchange tensor must be a finite real 3 × 3 matrix in one consistent
model energy unit. The validator checks for masks before converting the
input to an array. A masked matrix entry, row element or scalar in a nested
list such as `np.ma.array(12, mask=True)` raises `ValueError` before storage
or comparison, regardless of its hidden value. A masked array with all nine
entries present is valid. The spins are dimensionless. Identical endpoints are
onsite terms and are excluded. A site can couple to a different image of itself.

## Run offline

From the worktree root with the local research environment available, run

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-mag-bond-reciprocity
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from reciprocity import ExchangeBonds

a, b = (2, (3, -5, 2)), (7, (4, -7, 5))
J = [[4, 2.25, -1.25], [-0.25, 5, 3.5], [-2.75, 2.5, 6]]
bonds = ExchangeBonds([(a, b, J)])
# Reverse the endpoints and translate both cells by (7, 5, -3).
back = (7, (11, -2, 2)), (2, (10, 0, -1))
print(bonds.tensor(*back))  # transpose of J
print(bonds.dm(*back))      # [-0.5, 0.75, -1.25]
PY
```

## Convention and independent check

For endpoints \((i,a),(j,b)\), let \(R=b-a\). A common translation
cancels. Reversal changes \((i,j,R)\) to \((j,i,-R)\). Swapping only
the labels at nonzero \(R\) gives a different bond for distinct sites.
The pin checks this directly by trying both endpoint orders and requiring
one translation to align both cells with matching labels. It converts each
cell component to a Python integer before subtraction so that a shift of
−1 stays distinct from 255 even with unsigned 8-bit indices.

For symmetric \(S\) and a Dzyaloshinskii–Moriya vector \(D\), use

\[
E(u,v) = u^T J_{ij}(R) v = u^T S v + D\cdot(u\times v).
\]

Exchanging the spins reverses the cross product. Preserving the energy for
every pair therefore requires \(J_{ji}(-R)=J_{ij}(R)^T\) and reverses
\(D=(J_{yz}-J_{zy},J_{zx}-J_{xz},J_{xy}-J_{yx})/2\).
The nine ordered Cartesian basis pairs select all nine entries. The standalone
pin evaluates them separately for both signs of \(D\) using NumPy
`cross` and `dot`. Its JSON includes the inputs and both tables. The maximum
transpose residual is zero and rises to 2.5 if the reverse keeps the forward
sign. This checks a bilinear spin model with supplied coefficients. It does
not estimate exchange from electronic structure.

## Validation and cost

The index uses Python integer differences and the lexicographically smaller
of the two directed triples. It transposes the block when reversal wins.
A dictionary stores the first orientation, zero-based record index and a
`numpy.longdouble` copy made directly from the input. A 64-bit significand
preserves every signed or unsigned 64-bit integer, even in mixed lists.
For example, \(J_{xy}=2^{53}+1\) and \(J_{yx}=2^{53}\) give \(D_z=0.5\)
and \(-0.5\) on reversal. On platforms with narrower significands, integer
entries that would round raise `ValueError`. Precision already lost in a
caller-supplied array cannot be recovered.

Each repeated key triggers an entrywise comparison in this common
orientation. The absolute tolerance is \(10^{-12}\) in model energy units,
parsed directly in `numpy.longdouble` precision. The comparison includes
the limit and uses zero relative tolerance. A consistent repeat raises a
same-direction or reverse duplicate error to prevent double counting.
A conflicting repeat raises a same-direction tensor mismatch or reverse
reciprocity failure.
All four raise `ValueError` with both indices. No blocks are averaged.

For \(N\) records the expected construction cost and storage are \(O(N)\).
Each directed query takes expected constant time and returns an independent
array. A missing bond raises `KeyError`. No lattice wrapping, cutoff, or
space-group equivalence is assumed.
