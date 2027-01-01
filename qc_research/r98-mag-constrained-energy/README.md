# Recovering exchange energy from a constrained angle scan

This CPU research example measures how a harmonic restraint changes the slope
and curvature of a two-moment energy scan. Run these commands from the worktree
root in the supplied offline environment.

```bash
source <(grep '^py=' qc_research/check.sh)
slug=r98-mag-constrained-energy
"$py" -B "qc_research/$slug/pin.py"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from constrained_energy import scan

physical, raw = scan(0, 1)
for result in (physical, raw):
    print(result.value, result.slope, result.curvature)
PY
bash qc_research/check.sh "$slug"
```

At alignment the physical triple is approximately `(-1.5, 0, 1.5)`.
The raw triple is `(-1.4296875, -0.3125, 2.25)` to the precision shown.
The slope is the energy derivative. Its negative gives the generalized torque.

## Model and correction

Use unwrapped radians and model energy units. The planar unit moments
$m_i=(\cos\phi_i,\sin\phi_i)$ have angles $(\theta/2,-\theta/2)$.
Count the exchange bond once, with $E=-1.5\,m_1\cdot m_2$.
For positive scale $s$, set $\kappa=(2s,s)$ and targets $t=(1/4,-1/8)$.
Stiffnesses are in energy per radian squared and the restoring fields are
in energy per radian. With $d_i=\phi_i-t_i$, the measured quantities are

$$
T=E+\tfrac12\sum_i\kappa_i d_i^2,\qquad B_i=-\kappa_i d_i.
$$

Both `scan` and `measure` convert real scalar angles and scales to Python
`float` before arithmetic. This keeps scan offsets in double precision and
allows signed restoring fields even when the scale is an unsigned integer.

The default CPU sampler `measure(theta, scale)` returns
`Measurement(total, fields, stiffnesses)`. An alternative sampler passed to
`scan` must return the same record with two fields and two positive stiffnesses
in matching site order. At each sample the correction uses only this record.
Substituting the field law gives $P=\sum_i B_i^2/(2\kappa_i)$ and $E=T-P$.
Subtracting only the center penalty would leave both derivatives biased.

For offsets $(-2,-1,0,1,2)$ and $h=1/256$ rad, apply the weights
$(1,-8,0,8,-1)/(12h)$ and $(-1,16,-30,16,-1)/(12h^2)$ to the corrected
energies and separately to the raw totals. Both triples share five samples.
Scanning $N$ centers takes $5N$ sampler calls and constant working space
when results are consumed one at a time.

## Independent check and limits

The analytic pin uses the angle difference and the expanded quadratic,

$$
E=-1.5\cos\theta,\quad E'=1.5\sin\theta,\quad E''=1.5\cos\theta,
$$

$$
P=s(3\theta^2/8-5\theta/16+9/128),\quad
P'=s(3\theta/4-5/16),\quad P''=3s/4.
$$

Each JSON line gives the value, slope and curvature for the physical energy,
penalty and total. The ten rows cover $\theta=-1,-1/2,0,1/2,1$ and $s=1,3$.
The regression checks stiffness independence and verifies that the raw
derivative errors have the signs and magnitudes of $P'$ and $P''$.

Absolute tolerances are $10^{-13}$ for energies, $10^{-10}$ for slopes and
$10^{-9}$ for curvatures, in model energy units per corresponding power of
radians. At these scales energy errors come from floating-point rounding.
The fourth-order stencils add truncation errors bounded at leading order by
$1.5h^4/30$ and $1.5h^4/90$. Roundoff grows as $1/h$ and $1/h^2$.

The model prescribes both angles. It omits self-consistent spin relaxation,
electronic structure and periodic wrapping of the restraint. Very stiff
restraints can lose precision in the subtraction. The quoted tolerances
apply to the sampled range.
