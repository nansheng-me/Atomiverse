# Static GW dielectric head and wings

This CPU example isolates the small-momentum limit of screening in a
dimensionless insulator with two transitions, two auxiliary functions and
one signed momentum axis. It uses a fixed body at zero frequency. It
does not predict a material dielectric constant or a quasiparticle energy.

Run from the checkout root in the offline research environment.

```bash
source <(grep '^py=' qc_research/check.sh)
folder=qc_research/r98-gw-dielectric-head
"$py" -B "$folder/pin.py"
PYTHONPATH="$folder" "$py" -B - <<'PY'
from dielectric import solve
s = solve([1/16, -1/16, 0])
print(s.macroscopic.real)
print(s.inverse_wing)
PY
bash qc_research/check.sh r98-gw-dielectric-head
```

`solve(q)` takes a nonempty vector of finite real momenta. Both signed
zeros select the right limit. The solver determines the direction before
conversion to float64, so a negative rational that rounds to zero still
selects the left limit. Object vectors must contain individual real scalars.
Nested arrays and complex entries raise `ValueError` before conversion
to float64. The complex128 results follow input order.
Each head and the macroscopic dielectric have shape
`(nq,)`. Each lower wing has shape `(nq, 2)`, with the auxiliary index last.
The upper wings are their conjugates. The raw response shares one
`(2, 2)` body across q.

## Model and calculation

The sign and Coulomb factors follow [equations 47–48 and 53–54](https://doi.org/10.1021/acs.jctc.0c00704)
and PySCF 2.15.1, `pyscf/pbc/gw/krgw_ac.py`. In `get_qij` the interband
density is linear to leading order in q for a positive gap Δ. The three
`get_rho_response`, `get_rho_response_head` and `get_rho_response_wing`
functions weight a transition by −4Δ / [Nk (ω² + Δ²)]. In `get_sigma`
the head and wings acquire factors 4π / |q|² and √(4π) / |q|, respectively.
Here the square roots of the positive weight magnitudes, √(4π) for the
head density and the auxiliary metric are absorbed into the amplitudes.

```text
F = [[q(1+q²), q/2], [1/2, 1/4], [i/4, 1/2]]
χ = −F F†
D = diag(1/|q|, 1, 1)
E = I − D χ D = [[h, b†], [b, B]]
```

For nonzero q the raw head scales as q² and the raw wings as q.
Writing a = 1 + q² gives h = 1 + a² + 1/4 and
b = sign(q) [a/2 + 1/8, 1/4 + ia/4]ᵀ. At zero the raw head and wings
vanish. The solver forms the first row of D F as sign(q) [a, 1/2],
taking sign(0) = +1 for the right limit. The squared norm of this row
gives h − 1. The raw head is −q²(h − 1) and the raw lower wing is −|q|b.
This avoids forming 1/q², which overflows at q = ±2⁻⁵¹⁵ even though
both q² and the raw head are representable in float64.

For tiny nonzero momenta, the solver multiplies q by the strength h − 1
before multiplying by −q. This preserves a representable raw head when
q² alone would round to zero. The raw head and wings can round to
subnormal values or zero in float64 without affecting the scaled blocks
or the sign of the wings. The tests compare subnormal heads with the
rational limit −5q²/4 rounded to float64, allowing one unit in the last
place for intermediate rounding.

Eliminating the body from E G[:,0] = e₀ for G = E⁻¹ gives

```text
B x = b
S = h − b† x = 1/G₀₀
G₀₀ = 1/S
G[1:,0] = −x/S
G[0,1:] = G[1:,0]†
```

S is the macroscopic dielectric including local fields. SciPy 1.18.1
`scipy/linalg/_decomp_cholesky.py` supplies `cho_factor` and `cho_solve`.
One Cholesky factorization serves all momenta in one solve with
Fortran-contiguous right-hand sides. For m auxiliary functions and n
momenta, elimination costs O(m³ + nm²) work and O(m² + nm) storage.

## Independent pins and checks

The standalone pin takes the sign before converting q to a Python float.
It evaluates the scaled first row directly, avoiding division by a
subnormal magnitude and float32 rounding in the amplitudes. It adds the
two column outer products to the identity and calls NumPy 2.6.0 `numpy/linalg/_linalg.py`
`inv`. Its output gives q, the first column of E, S, the first column
of G and the upper inverse wing. These are the real parts of S from
that command. Reversing q preserves both heads and S and negates both
sets of wings.

| q | S |
| --- | --- |
| ±2⁻⁴ | 1.9018594155961317 |
| 2⁻⁵ | 1.897518061049816 |
| 2⁻⁶ | 1.8964348037578767 |
| 2⁻¹² | 1.8960739911015565 |
| ±2⁻²⁰ | 1.8960739030036537 |
| 0⁺ | 821/433 |

At 0⁺ the exact first column of G is (433, −194, −64−64i)ᵀ/821,
verified by multiplying by E. Tests compare finite values at absolute
tolerance 10⁻¹³ with zero relative tolerance. They normalize the raw
head by q² and wings by q before comparison, check Hermiticity and
positive definiteness of E, and check both inverse residuals. For
successive halvings from 2⁻⁴ through 2⁻⁶, the ratios of absolute errors
in S relative to the exact limit must fall in [3.95, 4.05]. This is
deterministic O(q²) error. As a negative control, omitting local fields
at 1/16 gives h = 2.2578277587890625 and must fail the same comparison
against the dense S.
