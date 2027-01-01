# Transverse spin spectra on a twisted ring

This CPU research example checks how a bond twist moves the spin-raising
and spin-lowering peaks in opposite directions. From the checkout root,
use the offline Python environment selected by the research runner.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-spin-spin-twist/pin.py
bash qc_research/check.sh r98-spin-spin-twist
```

The first command using Python prints one JSON object per momentum and channel.
The scoped check compares all 84 printed bins and 64 more near crossings
with a separate calculation. Both
`pin.spectrum(L, phi)` and `test_spin_spin_twist.sector_spectrum(L, phi)` return
the ground energy and a dictionary mapping `(sigma, m)` to increasing
`(gap, weight)` pairs. An empty list means the bin is dark.
Both calculations require a unique ground state and raise `ValueError`
when the two lowest energies differ by at most $10^{-10}J$.

## Observable

Use spin ½, zero temperature, antiferromagnetic exchange and $J=\hbar=1$.
Sites run from $0$ to $L-1$ modulo $L$. The angle $\phi$ in radians is
**per bond**, including the link from the last site to the first.
Both calculations convert the supplied real angle to double precision
before forming the complex phase. For a NumPy `float32` scalar this
preserves its stored value without rounding the phase to single precision.

$$
H(\phi)=\sum_j \left[S_j^zS_{j+1}^z+
\tfrac12(e^{i\phi}S_j^+S_{j+1}^-+e^{-i\phi}S_j^-S_{j+1}^+)\right].
$$

For $\sigma=+1$ (raising) or $-1$ (lowering), set $q_m=2\pi m/L$ and

$$
O_\sigma(q_m)=L^{-1/2}\sum_j e^{-iq_mj}S_j^\sigma,\qquad
(\omega_n,W_n)=(E_n-E_0,|\langle n|O_\sigma(q_m)|0\rangle|^2).
$$

The pin builds the full tensor Hamiltonian with NumPy `kron` and obtains
all energies with `numpy.linalg.eigvalsh`. It checks ground-state uniqueness
and $\|S^z_{\rm tot}|0\rangle\|=0$. An explicit Fourier matrix combines
the local flips before projection onto every eigenstate.

The second calculation uses one bit per spin. A twisted swap $P_j$ leaves
parallel spins unchanged, takes down-up to up-down with phase $e^{i\phi}$
and uses the conjugate for the reverse. Thus the bond term is
$h_j=P_j/2-I/4$. Exchange preserves the number of up spins. Each flip
changes it by $\sigma$, so only the blocks with $L/2$ and $L/2\pm1$ up
spins are needed. Projection of the site columns followed by NumPy
`fft(norm="ortho")` gives the same amplitudes by linearity.

## Resolving crossings

A small energy splitting can leave individual eigenvectors badly mixed
even when the energies are accurate. Both calculations resolve
translation momenta. For a configuration with period $p$, the vectors
$p^{-1/2}\sum_{r=0}^{p-1}e^{-iq_m r}T^r|s\rangle$ exist for $mp=0\bmod L$,
where $T$ translates by one site. The pin rotates tensor axes and locates
each orbit's smallest configuration. Translation preserves $S^z_{\rm tot}$,
so the pin reads its diagonal value at that configuration and splits each
momentum block by magnetization. This prevents nearly degenerate states
with different magnetizations from sharing transition weight. The sector
calculation already fixes magnetization before following bit rotations
and applying a normalized discrete Fourier transform to each cycle.

Two excited states can cross even at the same momentum. To distinguish
them we use the conserved energy current $Q=i\sum_j[h_j,h_{j+1}]$.
The twisted swaps square to the identity, commute on disjoint bonds and
obey the adjacent braid relation. In $[H,Q]$ the disjoint terms vanish,
the four-site terms cancel by the Jacobi identity and the adjacent terms
telescope because
$[P_j+P_{j+1},[P_j,P_{j+1}]]=2(P_{j+1}-P_j)$.

Within one momentum block all translated commutators project identically,
so only the first two bonds are needed. The pin projects their product
and the sector calculation uses $[P_0,P_1]/4$. Since $[H,Q]=0$, the
complex Schur forms of $H+iQ$ and $H-iQ$ are diagonal with orthonormal
eigenvectors. The real parts of the diagonal entries give the energies. Both paths check
$HV=V\,\mathrm{diag}(E)$ against the original Hamiltonian. The pin also
compares every level with the direct full-space energies.

Dense diagonalization costs $O(D^3)$ time and
$O(D^2)$ storage per matrix, with $D=2^L$ for the pin and
$D=\binom{L}{N_\uparrow}$ for each block. These small even rings probe
discrete levels only. They give no thermodynamic or finite-temperature limit.

## Checks and reference values

Group energies within $10^{-10}J$ of the first level in each cluster.
Sum the weights before dropping lines of weight at most $10^{-14}$.
All comparisons use zero relative tolerance and absolute tolerance
$10^{-10}$ in exchange units for energies or dimensionless for weights.
Both raw and retained sums must match $\|O_\sigma(q_m)|0\rangle\|^2$.
The retained channel sum must equal $L/2$ by Fourier orthogonality and
zero magnetization. Omitted weights share this error budget.

For four sites at zero twist, the two sublattice spins $A,B$ give
$H=A\cdot B=[(A+B)^2-A^2-B^2]/2$. Two triplets coupled to a singlet
give $E_0=-2$. Total spin annihilates it at $m=0$. At $m=2$,
$(A^\sigma-B^\sigma)/2$ acts as $A^\sigma$ on the singlet, creating
a triplet at energy $-1$. Isotropy gives weight
$A(A+1)-\langle A_z^2\rangle=2-2/3=4/3$ in each channel.

For four sites near zero twist, the translation-invariant sums of alternating
and adjacent up-spin pairs span the ground-state block. In this normalized
basis the diagonal entries are $-1,0$ and the coupling is $\sqrt{2}\cos\phi$.
We check $E_0=-1/2-\sqrt{1/4+2\cos^2\phi}$ at `phi = np.float32(0.23)`
and `float(phi)`, and compare both spectra with the one at `float(phi) + np.pi / 2`.

For $\delta=2\pi k/L$, $U=\exp(-i\delta\sum_j j S_j^z)$ obeys
$UH(\phi)U^\dagger=H(\phi+\delta)$ because $e^{iL\delta}=1$ on the
closing bond. Since $U^\dagger O_\sigma(q)U=O_\sigma(q-\sigma\delta)$,
every shifted bin matches the original at $(m-\sigma k)\bmod L$.
We check $k=\pm1$ from zero on both rings and $k=1$ from $0.23$ on six
sites. The $k=1$ check also covers $\pi/4+6\times10^{-11}$ on four sites
and $\pi/6+10^{-9}$ on six. The four-site raising peak must remain a single
line from $m=3$ to $m=0$ because each three-up momentum space has dimension
one. On six sites at $\phi=2\times10^{-10}$ the raising bin at $m=1$
must have exactly two bright lines with matching gaps and weights at
$m=2$ after the shift by $\pi/3$. The exact crossing at $\pi/6$ and its image at $\pi/2$
must both raise `ValueError`. Reversing the sign for $L=4$, $\phi=\pi/2$, $\sigma=+1$, $m=3$
selects the dark bin 0 and misses weight $4/3$ at gap 1.

Selected pin output from NumPy 2.6.0 and SciPy 1.18.1, rounded for display

| L | φ | σ | m | E₀ | (gap, weight) |
|---|---|---|---|---|---|
| 4 | 0 | +1 | 0 | −2 | [] |
| 4 | 0 | +1 | 2 | −2 | (1, 1.333333333333) |
| 4 | π/2 | +1 | 3 | −2 | (1, 1.333333333333) |
| 4 | π/2 | −1 | 1 | −2 | (1, 1.333333333333) |
| 6 | 0.23 | +1 | 3 | −2.754492947998 | (0.681060738331, 1.462424300888), (2.869944609676, 0.082272789270), (4.212473495986, 0.000001158519) |
| 6 | 0.23 + π/3 | +1 | 4 | −2.754492947998 | (0.681060738331, 1.462424300888), (2.869944609676, 0.082272789270), (4.212473495986, 0.000001158519) |
