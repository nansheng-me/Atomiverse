# Escaping an orbital saddle with two restarts

This CPU research example tests a decision in orbital optimization. Both
directions can lower the energy, so accepting the first improvement can
leave the calculation in a shallower minimum. The calculation uses one
doubly occupied active orbital, no core and no constant energy.

## Run offline

From the worktree root, use the interpreter selected by the research runner.
The pin needs PySCF. The restart itself uses NumPy and SciPy.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/cas-escape/pin.py
PYTHONPATH=qc_research/cas-escape "$py" -B - <<'PY'
import numpy as np
from escape import escape

h = np.diag([0., -1., 1.])
seed, tangent, stable = np.eye(3)
for sigma in (1, -1):
    b = np.array([[0, sigma / 2, 0], [sigma / 2, 1, 0], [0, 0, 0]])
    result = escape(h, b, seed, tangent)
    print(sigma, result.angle, result.energy, result.drop)
    print([trial.energy for trial in result.branches])
PY
bash qc_research/check.sh cas-escape
```

The signed angles are in radians and the energies in Hartree. The retained
orbital is `result.orbital`. Its energy decrease is `result.drop`.
The branches record each start angle, orbital and energy, then the relaxed
angle and energy, in positive then negative order. An empty tuple means
the direction did not qualify. If the decrease fails the acceptance test,
the result keeps both trials and returns the seed at angle zero with zero drop.

## Model and independent reference

Use three real orthonormal spatial orbitals and chemist's integrals
\((pq|rs)=B_{pq} B_{rs}\). With \(h=\mathrm{diag}(0,-1,1)\),
\(B_{01}=B_{10}=\sigma/2\), \(B_{11}=1\) and all other entries zero,
the single determinant has energy

\[
E(u)=2u^T h u+(u^T B u)^2.
\]

At the stationary seed \(e_0\), the curvatures toward \(e_1\) and \(e_2\)
are −2 and +4 Ha/rad². In the unstable plane, putting
\(u=(\cos\theta,\sin\theta,0)\) gives

\[
E_\sigma(\theta)=-\left(\frac{1-\cos 2\theta-\sigma\sin 2\theta}{2}\right)^2.
\]

The bracketed factor has extrema at \(\sigma\pi/8\) and
\(-3\sigma\pi/8\) within the two half intervals. Squaring and negating
gives minima of \(-(\sqrt{2}-1)^2/4\) and \(-(\sqrt{2}+1)^2/4\) Ha.
The second wins for either sign of σ. The accepted drop from zero is
about 1.4571067812 Ha. For σ = +1 the first positive branch also goes
downhill. The negative control passes this wrong energy through the same
assertion as the winner and requires the specific mismatch to be caught.

[The pin](pin.py) materializes the full ERIs once per sign. At the seed,
both starts and both analytic minima it projects the one-electron matrix
and uses PySCF 2.15.1 `ao2mo/incore.py` (`full`, `general`) for the ERIs.
In `fci/direct_spin1.py`, `kernel` and `kernel_ms1` use `make_hdiag`,
`pspace` and `FCISolver.eig` for the complete one-determinant space with
no CI guess. Every root must match the analytic energy within 1e−12 Ha.
The pin imports no restart code. The [tests](test_escape.py) use absolute
tolerances of 1e−10 Ha for energies and drops, 1e−7 rad for angles,
1e−6 Ha/rad² for curvature and 1e−12 for normalization, with zero relative
tolerance.

## Search and limits

[The CPU implementation](escape.py) accepts real symmetric matrices
and an orthonormal seed and tangent. Centered probes at ±1e−4 rad must give
an absolute slope at most 1e−7 Ha/rad and curvature below −1e−6 Ha/rad².
It evaluates the two starts at ±π/10 from the same seed, advances each
by its signed step to the first uphill sample by π/2, then applies SciPy's
bounded `minimize_scalar` to each bracket (1e−12 rad absolute solver
tolerance, 100 iterations). Both branches must succeed. A non-downhill
start, missing bracket or failed relaxation raises `RuntimeError`.
The lower branch wins only if recomputing its full orbital energy gives
a decrease strictly above `min_drop` (default 1e−10 Ha).

For a plane with rows \(P=(u_0,t)\), write \(m=P M P^T\) for each
matrix \(M=h,B\). With \(s=\sin\theta\) and \(c=\cos\theta\), the
change in its quadratic form is

\[
\Delta M = s[(m_{01}+m_{10})c+(m_{11}-m_{00})s].
\]

The probes, bracketing, refinement and branch comparison all use
\(\Delta E=2(\Delta h+b_{00}\Delta B)+(\Delta B)^2\). This follows from
\(c^2=1-s^2\) and the difference of squares. Combining the coefficients
inside the parentheses before multiplying by the trigonometric factors
preserves small differences when the seed interaction is large. A constant shift of \(h\)
cancels before the small probe energies are evaluated. The full energies
must still resolve the accepted decrease at floating-point precision.
For example, the regression with \(h=\mathrm{diag}(a,a-2^{-19},a+1)\)
and \(B=\mathrm{diag}(0,2^{-9},0)\) gives
\(E=2a-2^{-20}\sin^2(2\theta)\). At both \(a=0\) and \(a=-256\)
it checks curvature \(-2^{-17}\) Ha/rad² and a drop of \(2^{-20}\) Ha
to absolute tolerances of 1e−12 in those units.

For n basis functions and m trial evaluations the search costs
O(n² + m) work and O(n²) storage
including matrices. The dense reference uses O(n⁴) ERI storage.

The fixed step assumes a resolved first minimum on each side. A single
supplied direction cannot establish full orbital stability or guarantee a
global minimum. This example covers neither a multideterminant active
space nor a complete CASSCF cycle. It makes no device or performance claim.
