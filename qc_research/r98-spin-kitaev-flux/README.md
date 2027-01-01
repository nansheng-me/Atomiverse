# Flux of one Kitaev hexagon

This CPU research example checks whether a local field preserves the flux of
one isolated plaquette. It includes only the six edges of the hexagon. It
makes no prediction for a bulk lattice or for couplings to adjacent hexagons.

## Run from the worktree root

Use the offline Python environment selected by the research runner (NumPy 2
or later for `bitwise_count`). The three norms below should be 0, 0 and 2.

```bash
source <(grep '^py=' qc_research/check.sh)
slug=r98-spin-kitaev-flux
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from functools import partial
import numpy as np
import kitaev

basis = np.eye(64, dtype=complex)
for field in (None, "Y", "X"):
    action = partial(kitaev.hamiltonian, field=field)
    residual = kitaev.commutator(action, basis)
    print(field, np.linalg.norm(residual, ord="fro"))
PY
```

Each `BONDS[i]`, `flux` and `hamiltonian` maps a state of shape `(64,)` or a
batch of columns `(64, n)` to the same shape. The optional `field` adds
`+Y₀/8` or `+X₀/8` in model energy units. The commutator accepts any such
one-argument action and applies it before and after the flux.

## Model and sign

Sites 0 through 5 run around the hexagon, with site 0 the leftmost tensor
factor. Edge i connects i to i+1 modulo 6. Its Pauli axis follows
`XYZXYZ`, including Z on edge 5–0. Use Pauli eigenvalues ±1 and model energies

```text
Bᵢ = σᵢᵅ σᵢ₊₁ᵅ
H  = −Σᵢ Jᵅ Bᵢ,    (Jˣ, Jʸ, Jᶻ) = (1, 0.75, 1.25).
```

At each site take the axis absent from the two incident edges. This gives
`W = Y ⊗ Z ⊗ X ⊗ Y ⊗ Z ⊗ X`. In the ordered product `B₀ B₁ B₂ B₃ B₄ B₅`,
the factors at site 0 give XZ = −iY. Sites 1 through 5 give XY, YZ, ZX, XY,
YZ, each with phase +i. The net phase (−i)i⁵ is +1, so the product equals W.
Acting on a ket starts with B₅.

W is Hermitian, squares to the identity and has zero trace. Its two
eigenvalues ±1 therefore have multiplicity 32 each. Each edge anticommutes
locally with W at both ends, so the edge and hence H commute with W.
Y₀ commutes with W. X₀ anticommutes, giving
`[H + hX₀, W] = 2h X₀W`. Since X₀W is unitary, its Frobenius norm is √64.
At h = 1/8 the commutator norm is exactly 2.

## Independent checks

The CPU action uses bit 5−i for site i. For each Pauli word, F marks X or Y
sites and S marks Y or Z sites. An input index b moves to `b XOR F` with
phase `i^(number of Y) × (−1)^popcount(b AND S)`. XOR is its own inverse,
so each output row gathers a cached input row with the phase of that input.
For D = 64 states and m terms, the cached indices and phases take O(mD)
space. Applying the sum to n columns takes O(mDn) time and O(Dn) working
space. The test supplies all D basis columns to check every matrix entry.

The independent [dense pin](pin.py) builds literal complex Pauli tensors
once with NumPy's `kron` (`numpy/lib/_shape_base_impl.py`). It uses matrix
multiplication and `numpy.linalg.norm` (`numpy/linalg/_linalg.py`) for
each commutator, with O(D³) time per dense product and O(D²) space per
matrix. Running the pin with NumPy 2.6.0 gives

```text
ordered product 0.0
Hermiticity 0.0
involution 0.0
trace 0j
bond commutators [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
H, H + Y0/8, H + X0/8 [0.0, 0.0, 2.0]
```

The [tests](test_flux.py) require finite values, zero relative tolerance
and absolute tolerance 1e−12 for entries and scalar pins. Zero matrix
identities must have Frobenius norm at most 1e−12. The X field must fail
the same conservation assertion that passes for the Y field.
