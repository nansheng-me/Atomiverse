# Anderson impurity Green function in two exact limits

Run these commands in Bash from the repository root with the research Python environment available.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/dmft-ed/pin.py
bash qc_research/check.sh dmft-ed
```

The [independent reference](pin.py) prints one JSON line per case. Each complex value
is a pair of real and imaginary parts. The [tests](test_dmft_ed.py) report maximum
absolute errors and check that reversing the bath energies fails the comparison.

## Observable and CPU calculation

Call [anderson_ed(iw, beta, u, bath, hopping)](../fixtures/dmft/dmft.py#L75)
once per grid. It returns the spin-up impurity Green function in eV⁻¹, with no spin
factor. The grid is $z_n=i(2n+1)\pi/\beta$ for $n=0,\ldots,7$ and
$\beta=8$ eV⁻¹. Energies are in eV relative to $\mu=0$. The zero-energy impurity
has interaction $U(n_\uparrow-1/2)(n_\downarrow-1/2)$. Each spin-degenerate bath
level $\epsilon_j$ couples to it through real hopping $V_j$ in both directions.
Both the reference and the CPU calculation raise `ValueError` if the bath and
hopping lengths differ, even when all hopping amplitudes are zero.

The CPU fixture enumerates both spins at each site, starting with the impurity.
Annihilation contributes a minus sign for an odd number of occupied lower bits.
One dense diagonalization gives energies $E_m$ and normalized thermal weights
$p_m \propto \exp[-\beta(E_m-E_{\min})]$. The Lehmann sum is

$$
G_\uparrow(z)=\sum_{mn}
\frac{(p_m+p_n)|\langle m|d_\uparrow|n\rangle|^2}{z+E_m-E_n}.
$$

For $B$ bath sites, $D=4^{B+1}$ states and $F$ frequencies, the dense operator
products and diagonalization cost $O((B+1)D^3)$. Reusing transition strengths
costs a further $O(FD^2)$ with $O(D^2+F)$ total storage. The fixture supports
at most three bath sites. These CPU checks cover two limits only. They leave
the coupled interacting case, DMFT self-consistency and real-frequency spectra untested.

## Independent checks

- **Atomic limit.** Set $U=2$ with no bath, then add a disconnected level at
  $-0.5$ with $V=0$. Opposite-spin occupation is conserved and particle-hole
  symmetry gives equal probabilities for the two addition energies $\pm U/2$.
  The disconnected bath partition function cancels in the thermal average.
  Thus $G(z)=\tfrac{1}{2}/(z-U/2)+\tfrac{1}{2}/(z+U/2)$ in both cases.
- **Free limit.** Set $U=0$, $\epsilon=(-1,0.5,1.5)$ and $V=(0.25,-0.5,0.75)$.
  In the one-spin Hamiltonian $h$, the diagonal is $(0,\epsilon)$ and
  $h_{0j}=h_{j0}=V_j$ for bath indices $j$. Eliminating bath rows of
  $(zI-h)x=e_0$ gives $G(z)=x_0=[z-\sum_j V_j^2/(z-\epsilon_j)]^{-1}$.
  The formula costs $O(FB)$ and a separate batched NumPy solve for one column
  costs $O(F(B+1)^3)$.

The solve must agree with the free formula within $10^{-13}$ eV⁻¹. The full
complex ED result must agree with each formula within $10^{-12}$ eV⁻¹.
Both use zero relative tolerance. The larger allowance covers roundoff in the
256-state diagonalization and thermal sum. For the negative control, reflecting
only the ED bath energies gives $-G(z)^*$ on this imaginary grid. Its real part
changes sign. The test requires a first-point discrepancy above $10^{-3}$ eV⁻¹
and rejection by the same complex comparison.
