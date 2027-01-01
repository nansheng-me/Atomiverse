# Longitudinal spin dynamics on an eight-site XXZ ring

This standalone CPU example computes the full unsymmetrized zero-temperature
spectrum of a finite spin-½ ring. It uses periodic boundaries, lattice spacing
one, $J=\hbar=1$, $L=8$, $\Delta=0.7$ and $S^a=\sigma^a/2$. The sum visits
each bond once, including the bond from site 7 to site 0.

$$
H=\sum_{j=0}^{L-1}
(S^x_jS^x_{j+1}+S^y_jS^y_{j+1}+\Delta S^z_jS^z_{j+1}),\qquad
O_q=L^{-1/2}\sum_j e^{-iqj}S^z_j .
$$

## Run locally

From the worktree root in the offline research environment, use the interpreter
chosen by the scoped runner. The first command with Python prints one JSON
reference record. The example reuses the ground state for two probes.

```bash
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -B qc_research/r98-spin-dynamics/pin.py
PYTHONPATH=qc_research/r98-spin-dynamics "$py" -B - <<'PY'
import numpy as np
from spin_dynamics import XXZRing

ring = XXZRing()
omega = np.linspace(0, 5, 251)
for q in (np.pi, 3 * np.pi / 4):
    response = ring.response(q)
    g = response.green(omega + 0.08j)
    spectrum = response.szz(omega, eta=0.08)
    print(q, response.moment, g[50], spectrum[50])
PY
bash qc_research/check.sh r98-spin-dynamics
```

At $\omega=1$, expect $S^{zz}$ near 0.104540 and 0.042886 respectively.
The broadening $\eta$ is a positive Lorentzian half-width in exchange units.
The spectrum uses complex128 frequencies so a float32 grid preserves the
supplied double-precision width.
The results describe this finite model only. The broadening does not measure
a physical lifetime.

## Independent reference

[pin.py](pin.py) uses NumPy `kron` to embed the local spin matrices directly
in the full $N=2^L=256$ dimensional space. It checks Hermiticity and imaginary
cancellation before real symmetric `eigh`, then checks that the ground state
is unique. For $b=O_q|0\rangle$, it includes every eigenvector in the sum,
including all members of degenerate subspaces.

$$
p_n=|\langle n|b\rangle|^2,\quad
G(z)=\sum_n\frac{p_n}{z-(E_n-E_0)},\quad
S^{zz}(q,\omega)=-\frac{1}{\pi}\operatorname{Im}G(\omega+i\eta).
$$

Completeness gives $M_0=\sum_n p_n=\langle b|b\rangle$. Each broadened
pole has unit area before weighting. Integrating over the whole real axis
includes the tails beyond the displayed grid. Dense diagonalization costs
$O(N^3)$ time. The local matrices use $O(LN^2)$ storage and the batched sum
uses $O(FN)$ space for $F$ frequencies.

## Sector projection

[spin_dynamics.py](spin_dynamics.py) encodes four up spins as set bits.
Parallel and antiparallel bonds contribute $+\Delta/4$ and $-\Delta/4$
to the diagonal. An antiparallel pair also flips with amplitude $1/2$.
Both operators conserve total $S^z$. The energy match to the unique full-space
ground state verifies that the $d=70$ zero-magnetization sector contains it,
so every state reached by the probe remains in this sector. At $q=0$ the
probe vanishes and the response is zero before any normalization.

SciPy `eigsh` starts from a Néel state and targets the smallest algebraic
eigenvalue with tolerance $10^{-13}$. The ring keeps $A=H-E_0 I$ in CSR.
Starting at $v_1=b/\|b\|$, Hermitian Lanczos computes
$\alpha_j=v_j^\dagger A v_j$ and subtracts $\alpha_j v_j$ and the previous
term $\beta_{j-1}v_{j-1}$ from $A v_j$. Two projections remove remaining
components in the current basis. The residual norm $\beta_j$ normalizes
the next vector. Stop at $\beta_j\le10^{-13}\max(1,\|A\|_\infty)$ or $d$
vectors. The optional keyword `max_steps` limits the projection to 1 through 70
vectors for truncation studies.

The projection onto the resulting tridiagonal matrix $T_m$ is exact on
$b$ at invariant-subspace closure. Schur complements give the backward
continued fraction, evaluated together for all frequencies.

$$
g_m=\frac{1}{z-\alpha_m},\quad
g_j=\frac{1}{z-\alpha_j-\beta_j^2g_{j+1}},\quad
G_m(z)=M_0[(zI-T_m)^{-1}]_{11}=M_0g_1 .
$$

An intermediate $g_j$ can have a pole where $G_m$ is finite. To defer
division until the last step, write $g_j=N_j/D_j$. Start with
$(N_m,D_m)=(1,z-\alpha_m)$. Divide each pair by $\max(|N_j|,|D_j|)$
before updating it to
$(N_{j-1},D_{j-1})=(D_j,(z-\alpha_{j-1})D_j-\beta_{j-1}^2N_j)$.
This common scale preserves the ratio and bounds the inputs to each step.
For two steps at $z=\alpha_2$, the numerator vanishes and the denominator
is $-\beta_1^2$, so the result is zero. True poles remain singular.

For $K$ stored entries each sparse product costs $O(K)$. After the ground
solve, each probe costs $O(Ld+mK+m^2d+mF)$ time. The implementation reserves
space for the requested basis depth (default $d$), using $O(K+Ld+d^2+F)$
space at the default.

## Checks

The tests pin the ground energy, gap, moments and samples and check the
ground residual, completeness and uniform probe to $10^{-12}$. For both
momenta they compare complex $G$ and real $S^{zz}$ at all 251 points from
0 through 5 with absolute tolerance $10^{-10}$ and zero relative tolerance.
Values must be finite, with $S^{zz}\ge-10^{-13}$ before any clipping.
SciPy `quad_vec` integrates the continued fraction over the real line with
zero relative tolerance. It must converge with estimated error at most
$10^{-11}$ and area within $10^{-10}$ of the dense weight.
The negative control `ring.response(np.pi, max_steps=1)` preserves the
weight but misses the spectrum by up to 2.679. The grid check must reject it.
