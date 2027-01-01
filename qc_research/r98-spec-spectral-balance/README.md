# Inelastic longitudinal moments of an XX ring

This CPU check fixes a periodic spin-½ ring at zero temperature in the sector
with four up spins on ten sites. The ground state is the lowest state **in
this sector**. The calculation uses $J = \hbar = a = 1$.

From the worktree root, run the independent reference and the regression.

```bash
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-spec-spectral-balance/pin.py
bash qc_research/check.sh r98-spec-spectral-balance
```

The first command prints one JSON record. Read `M0`, `M1` and `M2` in the order
given by `m`. The scalar `elastic` is the excluded zero-momentum weight.
The second command compares both a fresh reference process and a spin-basis
calculation with the recorded values in [the test](test_spectral_balance.py).

## Observable

For sites $j=0,\ldots,L-1$ with indices taken modulo $L$, use

$$
H=-\frac{J}{2}\sum_j(S^+_j S^-_{j+1}+S^-_j S^+_{j+1}),\qquad
A_m=\frac{1}{\sqrt L}\sum_j e^{-i q_m j}S^z_j,\qquad q_m=2\pi m/L.
$$

Each excited state contributes a unit-area delta function at
$\omega=E_n-E_0$ multiplied by $|\langle n|A_m|0\rangle|^2$.
With $Q=1-|0\rangle\langle0|$, completeness gives

$$
M_r(m)=\sum_{n>0}(E_n-E_0)^r|\langle n|A_m|0\rangle|^2
=\langle0|A_m^\dagger Q(H-E_0)^r Q A_m|0\rangle,
\qquad r=0,1,2.
$$

Since $A_0=(N-L/2)/\sqrt L$ is constant in this sector, all its weight
$(N-L/2)^2/L=0.1$ is elastic. The inelastic moments vanish at $m=0$.

## Two calculations

[The analytic pin](pin.py) uses the Jordan–Wigner transformation.
Here $S^z_j=n_j-1/2$ and the hopping is $-J/2$. Crossing the periodic
bond passes the other $N-1$ fermions, giving the sign $(-1)^{N-1}$.
For even $N=4$ the fermions are antiperiodic. Fill
$\ell=-2,-1,0,1$ modulo ten in the band
$\epsilon_\ell=-J\cos[2\pi(\ell+1/2)/L]$. The occupied energies sum to
$E_0$ and a positive gap separates the highest occupied and lowest empty modes.

With $c_j=L^{-1/2}\sum_\ell e^{i k_\ell j}c_\ell$, each occupied
$\ell$ moves to $t=(\ell-m)\bmod L$ if that mode is empty.
The resulting particle-hole states are orthogonal. Each contributes
$(\epsilon_t-\epsilon_\ell)^r/L$ to $M_r$. A cosine table and
`math.fsum` give all three moments in $O(LN)$ work and $O(L)$ space.

The spin calculation stays in $D=\binom{10}{4}=210$ states because both
operators conserve total spin along z. `spin_spectrum()` flips unlike neighbors
in the bit basis and calls NumPy `linalg.eigh` once on the real symmetric matrix.
For eigenvectors $V$ and site values $Z_{bj}=\pm 1/2$ on basis state $b$,
the columns of $V^T\operatorname{diag}(V_{:0})Z$ give the site amplitudes.
NumPy `fft.fft` with orthonormal scaling transforms their site axis.
The function returns sorted energies and squared amplitudes of shape
$(D,L)$. `inelastic_moments(energies, weights)` omits only row zero and
sums all degenerate lines without broadening. Dense diagonalization dominates
at $O(D^3)$ work and $O(D^2)$ storage, limiting this check to small rings.

## Checks

The regression requires finite values, exact shapes and absolute error at most
$10^{-12}$ with zero relative tolerance. It checks the sector gap, ground
energy, elastic row, all moments, inversion symmetry and positive inelastic
weight at every nonzero momentum. Counting each occupied-empty pair once gives
$\sum_m M_0(m)=N(L-N)/L=2.4$. In the first moment the occupied-to-occupied
terms cancel by inversion, and summing the shifted cosine band gives
$M_1(m)=-E_0(1-\cos q_m)/L$.

Restoring the elastic row must fail the zeroth-moment check at zero momentum.
Exchanging the spectra at $m=4,5$ preserves both zeroth moments and their
total weight, but must fail the first-moment check.
