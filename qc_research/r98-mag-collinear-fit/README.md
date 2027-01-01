# Fitting two collinear exchange constants

This CPU research example fits **total periodic cell energies in meV**.
For spins +1 or −1 on a square lattice, the convention is

    E = E0 + J1 B1 + J2 B2
    Bk = sum of s_i s_j over unordered shell-k bonds

Positive exchange favors antiparallel spins. The offset and both couplings
are in meV. There is no factor of one half or division by the number of sites.

## Run from the worktree root

```bash
source <(grep '^py=' qc_research/check.sh)
d=qc_research/r98-mag-collinear-fit
"$py" -B "$d/pin.py"
bash qc_research/check.sh r98-mag-collinear-fit
PYTHONPATH="$d" "$py" -B - <<'PY'
import numpy as np
from collinear import fit

i, j = np.indices((4, 4))
fm = np.ones_like(i)
neel = (-1) ** (i + j)
cells = [fm, fm, neel, neel, (-1) ** i, (-1) ** j]
model = fit(cells, [21.03, 20.99, -59.02, -59.04, 5.02, 5.06])
print(model.parameters, model.rank, model.sse)
unseen = np.array([fm, fm])
unseen[:, 0, 0] = unseen[0, 0, 1] = unseen[1, 1, 1] = -1
print(model.predict(unseen))
PY
```

Use a nonempty batch shaped (cells, rows, columns) of real unit spins and
a one-dimensional vector of finite real energies. Each periodic extent
must be at least three so opposite neighbors are distinct. Prediction
requires the training cell shape. Any configurations giving rank three
are valid. A deficient design raises `ValueError` with its numerical rank.

## Counting and fitting

`collinear.py` uses NumPy's `roll` on the spatial axes, with displacements
(1, 0) and (0, 1) for nearest neighbors and (1, 1) and (1, −1) for
diagonals. One direction per opposite pair counts each bond once. Each
shell has 2N bonds for N sites, so parallel and antiparallel counts are
(2N + Bk)/2 and (2N − Bk)/2. Global reversal leaves the products unchanged.

For M cells, the contiguous signed-byte spins and temporary products take
O(MN) space. The four shifts and int64 reductions take O(MN) work.

For nearly aligned cells, large common bond counts can hide the intercept
at the numerical rank cutoff. Let R be the first cell's bond sums.
We fit all M energies with rows [1, B1 − R1, B2 − R2] using
`numpy.linalg.lstsq` with `rcond=None`. This column operation preserves
rank and leaves both couplings unchanged. The shifted intercept is the
fitted energy of the first cell, which can differ from its observation.

To limit roundoff when recovering E0, we fit the residual (evaluated in
`numpy.longdouble`) once with the same float64 design and add the correction
to the coefficients. The training SSE is the squared norm of the resulting
residual in meV². Subtracting R1 J1 + R2 J2 from the shifted intercept
restores E0. With three columns the fit takes O(M) work and storage.

## Independent 4 × 4 reference

`pin.py` visits all unordered site pairs and wraps each separation to its
minimum absolute image. Squared distances 1 and 2 identify the shells
in O(N²) work per cell. Each has 32 bonds. The generating parameters
(E0, J1, J2) are (−7, 1.25, −0.375) meV. Integer hundredths of a meV
set the fixed perturbations. The pin uses `fractions.Fraction` and
`statistics.mean` until JSON serialization.

| Cell | B1 | B2 | Clean meV | Added hundredths | Observed meV |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ferromagnet (FM) | 32 | 32 | 21 | +3, −1 | 21.03, 20.99 |
| Néel | −32 | 32 | −59 | −2, −4 | −59.02, −59.04 |
| Row and column stripes | 0 | −32 | 5 | +2, +6 | 5.02, 5.06 |
| Axial holdout | 20 | 16 | 12 | +1 | 12.01 |
| Diagonal holdout | 16 | 20 | 5.5 | −2 | 5.48 |

For each training class the squared error equals its within-class scatter
plus the repeat count times the squared difference from its mean. The
three distinct rows are invertible, so the fitted class energies equal
the FM, Néel and stripe means F, N and S exactly.

    E0 = (F + N + 2S)/4
    J1 = (F − N)/64
    J2 = (F + N − 2S)/128

The fit gives (−6.985, 1.250625, −0.37578125) meV and SSE 0.0018 meV²
from repeat scatter. Removing both stripes leaves rank two. Doubling
both bond columns halves the fitted couplings while preserving SSE,
which is why the negative control checks the coefficients independently.

Both holdouts flip (0, 0) in FM and one more site, (0, 1) or (1, 1).
Predictions are 12.015 and 5.509375 meV. Subtracting observed energies
gives +0.005 and +0.029375 meV. These errors combine shifts in fitted
parameters from training noise with separate holdout noise. The 0.03 meV
absolute bound applies only to these observations. Agreement with the
exact pin uses zero relative tolerance and absolute tolerance 1e−12 in
meV for energies and parameters or meV² for SSE.

The generating model omits no interactions by construction. This exercise
cannot estimate model bias in a real material or establish statistical
confidence.
