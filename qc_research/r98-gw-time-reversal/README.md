# Time reversal in the GW density response

This CPU research example computes the spin-degenerate independent-particle
polarizability $\chi_0(q,iu)$ in a real two-site density basis. It assumes one
filled and one empty band, a uniform periodic mesh and unit density vertices.
It stops before dielectric inversion or a GW self-energy calculation.

From the repository root, use the offline Python environment selected by the
research runner. The pin prints one JSON record. The last
command runs the tests, including the pin in a separate process.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$py" -B qc_research/r98-gw-time-reversal/pin.py
bash qc_research/check.sh r98-gw-time-reversal
```

## Model and full-mesh reference

Take $N=6$, $k,q=0,\ldots,5$, $j=(k+q)\bmod N$ and $u=(0,0.3,1.2)$ Ha.
With $\theta_k=2\pi k/N$ and $\phi_k=\theta_k+0.4\sin\theta_k$, the energies
in Ha are $\epsilon_v=-0.5+0.1\cos\theta_k$ and
$\epsilon_c=0.75+0.2\cos\theta_k$. The normalized band columns are
$(1,\pm e^{i\phi_k})^T/\sqrt{2}$, with the plus sign for $v$.
The inputs have even energies and $U(-k)=U(k)^*$.

For $D_P=U_{Pn}(k)^*U_{Pm}(j)$ and $(f_v,f_c)=(1,0)$,
[pin.py](pin.py) evaluates the directed Lehmann sum

$$
\chi_0(q,iu)=\frac{2}{N}\sum_{k,n,m\, :\, f_n\ne f_m}
\frac{(f_n-f_m)DD^\dagger}{iu+\epsilon_n(k)-\epsilon_m(j)}.
$$

Skipping equal occupations avoids a static zero denominator. The factor two
counts spins. This reference remains valid after breaking time reversal.
JSON stores real and imaginary parts separately. Spinor axes are
`[k,site,band]` and both responses have axes `[q,u,site,site_prime]` in Ha⁻¹.

## Reduction and checks

For symmetric inputs the reverse transition starting at $-k-q$ has the same
residue as the forward one starting at $k$. With
$\Delta=\epsilon_c(j)-\epsilon_v(k)>0$, their combined factor before mesh
weighting is

$$
2\left(\frac{1}{iu-\Delta}-\frac{1}{iu+\Delta}\right)
=\frac{-4\Delta}{u^2+\Delta^2}.
$$

The pin cross-checks the symmetric sum with PySCF 2.15.1
`pyscf/pbc/gw/krgw_ac.py` by calling `get_rho_response`
([Zhu and Chan, Eq. 24](https://doi.org/10.1021/acs.jctc.0c00704)).
Following the momentum convention in `get_sigma`, it supplies
`kidx[k]=j` ($k_L=-q$) and `Lia[k,P,0,0]=D_P` on the full mesh.

In [test_time_reversal.py](test_time_reversal.py),
`reduced_response(energies, spinors, frequencies)` assumes this symmetry.
The pair $(k,q)\mapsto(-k,-q)$ has equal gap and conjugate residue.
For $q=1,2$ each $k$ carries weight $1/N$ and conjugation supplies the
opposite transfer. For $q=0,3$ keep $k=0,3$ once and combine each remaining
pair as twice the real part of its smaller representative. The 20
representatives cover all 36 ordered pairs once. Each transfer has unit total
weight. The code caches gaps and density columns per transfer and contracts
weighted columns against their adjoint one frequency at a time. For transfers
that are their own opposites, it zeros the imaginary part in place. For other
transfers, it writes the conjugate directly into the opposite block. With $F$
frequencies and $P$ density channels, the work is $O(FN^2P^2)$ and scratch
stays at $O(NP)$ beyond the $O(FNP^2)$ result.

Tests check every complex entry, conjugacy of opposite transfers and a
nonzero imaginary off-diagonal at $q=1$. Absolute response tolerance is
$10^{-12}$ Ha⁻¹ with zero relative tolerance. Nonfinite results fail.

## Broken-symmetry control

Raise only $\epsilon_c(5)$ by $0.25$ Ha. The directed sum retains this
shift and its complex finite-frequency response. Forcing the reduction at
$q=u=0$ uses $k=1$ for both partners and misses the change at $k=5$.
Since $|D_P|^2=1/4$, the full diagonal minus the forced result must be
$(1/1.30-1/1.55)/6=25/1209$ Ha⁻¹, above $10^{-2}$ Ha⁻¹. A phase change
cannot alter this gap. Use the directed sum whenever time reversal fails.
