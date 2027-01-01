# Signed Dzyaloshinskii–Moriya coupling from a planar spiral

This CPU example measures the signed +z component of the coupling on a
directed bond in a classical model. It assumes uniform couplings and
constrained unit spins. It does not calculate electronic energies or relax
the spins.

## Run from the worktree root

```bash
slug=r98-mag-dmi-chirality
source <(grep '^py=' qc_research/check.sh)
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from math import atan2
from spiral import spiral_energy, extract_dmi

q = atan2(4, 3)
ccw = spiral_energy(7, 2.5, 0.375, q)
cw = spiral_energy(7, 2.5, 0.375, -q)
print(f"{ccw:.3f} {cw:.3f} meV")
print(f"{extract_dmi(7, (q, ccw), (-q, cw)):.3f} meV per bond")
PY
```

The totals are −8.400 and −12.600 meV. The recovered coupling is
+0.375 meV per bond.

## Sign and normalization

An open chain has $B+1$ spins and $B$ bonds directed from $n$ to $n+1$.
With angles in radians and initial phase $\phi$ (default zero), set
$S_n=(\cos(\phi+nq),\sin(\phi+nq),0)$. Viewed from +z, a positive
principal twist $0<q<\pi$ turns counterclockwise (CCW) along the bond.
Count each bond once with $J$ and $D_{ij}$ in meV per bond.

$$
H_{ij}=-J S_i\cdot S_j+D_{ij}(S_i\times S_j)_z.
$$

The dot product is $c=\cos q$ and the oriented area is $s=\sin q$.
Opposite twists leave the exchange term unchanged, so it cancels in the
difference of chain totals.

$$
E(\pm q)=B(-Jc\pm D_{ij}s),\qquad
D_{ij}=\frac{E(q)-E(-q)}{2B\sin q}.
$$

Supply two (twist, total energy) pairs to `extract_dmi`. Swapping complete
pairs changes both signs in the quotient and preserves the result.
For accepted twists $q_1,q_2$ the implementation uses both signed sines,

$$
D_{\rm est}=\frac{E_1-E_2}{B(\sin q_1-\sin q_2)}.
$$

If subtracting finite totals overflows, `extract_dmi` halves each total
before subtraction and halves the denominator. This preserves the quotient
without scaling down small energies when the difference is finite.

If the twists are only approximately opposite, the exchange contribution
to this estimate is $-J(\cos q_1-\cos q_2)/(\sin q_1-\sin q_2)$.

Reversing traversal of the same spins starts at phase $\phi+Bq$, sends
$q$ to $-q$ and requires $D_{ji}=-D_{ij}$. Each physical energy stays fixed.
The CCW and CW labels exchange once in the new direction. Swapping only
the energies at fixed angles therefore flips the inferred sign.

## Numerical checks and limits

- Pairing uses the supplied binary64 angles. Exact opposites cancel
  directly. Otherwise `Decimal.remainder_near` reduces their sum to the
  nearest full turn at 362 digits of precision. The full turn is rounded
  to 360 decimal places using Machin's identity
  $2\pi=32\arctan(1/5)-8\arctan(1/239)$. This leaves over 50 decimal
  places for the gap even at the largest finite binary64 angle. Computing
  the gap from rounded sines and cosines can move it across the pairing
  limit. The coupling still uses the signed sines of the original angles.
- `spiral_energy` uses principal angles to construct complex unit spins
  $u_n=S_{nx}+i S_{ny}$. The real and imaginary parts of $u_n^*u_{n+1}$
  give the dot product and signed area. It reuses each interior spin and
  sums bond terms with `math.fsum`. It takes $O(B)$ time and
  constant spin storage. Inversion takes constant time and needs only the
  two pairs and a positive integer bond count.
- Use finite inputs. The wrapped sum of the twists must be within
  $10^{-12}$ rad of zero modulo $2\pi$. The extractor rejects either
  $|\sin q|\le 10^{-8}$ because the energy difference loses sensitivity
  to $D$. Roundoff in large totals and other terms odd in the twist can
  affect the inferred coupling.
- The independent `pin.py` uses exact fractions for the uniform bond
  identity above. Each row gives $B,D,c,s,E_{\rm CCW},E_{\rm CW}$.
  It uses $B\in\{3,7\}$, $J=5/2$, $D\in\{-3/8,0,3/8\}$ and
  $(c,s)\in\{(0,1),(3/5,4/5),(-5/13,12/13)\}$.
  The tests use zero relative tolerance and absolute tolerances of
  $10^{-12}$ meV for each total and $10^{-12}$ meV per bond for $D$
  on this grid. The energy-only swap at $D=3/8$ must fail the signed
  comparison by 0.75 meV per bond.
