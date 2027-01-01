# Static GW screening at Γ

Run the CPU check from the worktree root with the local research environment.

```bash
bash qc_research/check.sh gw-screen
```

The four tests cover a rank-one interaction, six coupled transitions, the
12-orbital silicon fixture with four occupied bands, and a deliberately
incorrect spectral weight. The observable is the **full** screened Coulomb
interaction $W_{pq,rs}(0)$ in Hartree, including the bare interaction $V$.

This finite model assumes real, symmetric chemists' integrals, doubly occupied
spatial orbitals first, positive occupied-to-empty gaps and stable direct RPA
modes. It uses the original orbital energies. It covers one Γ point at zero
frequency and excludes finite momentum transfer, metals, quasiparticle shifts
and self-energies. The calculation is local to this research check.

## From GW modes to W

Let $D$ be diagonal with entries $d_{ia}=\epsilon_a-\epsilon_i$.
Use the pair index $pn+q$ for $n$ orbitals, with the virtual index
fastest in each transition. Set $K=V_{ia,jb}$ and $B=V_{pq,ia}$.
[The GW modes routine](../fixtures/gw/gw.py) supplies the frequencies and amplitudes

$$
D^2 + 4\sqrt D K\sqrt D = U\Omega^2 U^T,
\qquad X = \sqrt D U\Omega^{-1/2}.
$$

The zero-frequency response is
$-4X\Omega^{-1}X^T=-(D/4+K)^{-1}$, obtained by inverting the mode equation.
[The CPU check](test_gw_screen.py) projects the contiguous transition panel
once and scales its columns to form

$$
F=2BX\Omega^{-1/2}, \qquad W=V-FF^T.
$$

For $M=n^2$ ordered pairs and $t=n_{\rm occ}(n-n_{\rm occ})$ transitions,
the eigensolve, projection and Gram product cost
$O(t^3+Mt^2+M^2t)$ operations. Storage is $O(M^2+Mt+t^2)$ including
the full result. This limits the check to small orbital spaces.

## Independent reference

[The pin script](pin.py) calls [iterative.screen](../fixtures/bse/iterative.py).
In ordered pair space it sets $P_{ia,ia}=P_{ai,ai}=-2/d_{ia}$ and zero
elsewhere. Spin supplies the factor two. The equal pair densities for both
orderings give a combined weight of $-4/d_{ia}$. Solving
$(I-VP)W=V$ for all columns costs $O(M^3)$ and permits singular $V$.
Eliminating the transition rows gives $W=V-B(D/4+K)^{-1}B^T$, the same
observable as the GW contraction.

For the [two-level model](../fixtures/bse/test_bse.py), substituting
$V=yy^T$ and $W=cV$ gives $c=(1+4y_{01}^2/d)^{-1}$.
With $y_{01}=0.1$ and $d=0.5$ Ha, $W_{00,11}=0.06/1.08$ Ha.
Both calculations must reproduce the entire analytic tensor.

Regenerate the three JSON lines of independent pins offline from the root.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/fixtures/bse "$py" -B qc_research/gw-screen/pin.py
```

Each line reports two entries with $a=n_{\rm occ}$ the first empty orbital
(zero-based). The tests also compare every tensor element to a fresh Dyson
solve, requiring finite values and exact shapes. Absolute tolerances are
$10^{-13}$ Ha for the [models](../fixtures/bse/test_bse.py) and
$10^{-11}$ Ha for [silicon](../fixtures/bse/iterative.py), with zero relative
tolerance. The coupled negative control replaces $W$ by $V-FF^T/2$.
Its maximum error must exceed $10^{-8}$ Ha and the same tensor comparison
must raise an assertion.
