# Spin-summed MP2 densities in canonical orbitals

Run the offline check and print the independent reference from the checkout
root in the prepared research environment.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
bash qc_research/check.sh r98-mp2-density
"$py" -B qc_research/r98-mp2-density/pin.py
PYTHONPATH=qc_research/r98-mp2-density "$py" -B - <<'PY'
from density import densities
from pin import model

energies, eri, nocc = model()
u, d = densities(energies, eri, nocc)
print(u.trace(), d.trace(), abs(d[:nocc, nocc:]).max())
PY
```

The NumPy CPU function returns two real float64 matrices in orthonormal
spatial MOs, with the doubly occupied orbitals first. For either matrix the
convention is $D_{pq}=\sum_\sigma\langle a^\dagger_{q\sigma}a_{p\sigma}\rangle$.
The conventional unrelaxed RMP2 density $U$ has a zero occupied–virtual
block. The normalized Rayleigh–Schrödinger density $D$ through second order
also includes second-order singles. Both traces count four electrons here.

## Model and independent pin

The zero-based occupied indices are 0 and 1. The energies are
$(-1.1,-0.6,0.2,0.55,0.93)$ Ha. For $k=0,\ldots,3$ and $p,q=0,\ldots,4$,
set

$$
B_{kpq}=\frac{[(k+2)(p+q+1)+3pq+2k^2]\bmod 13-6}{60},\qquad
g_{pqrs}=(pq|rs)=\sum_k B_{kpq}B_{krs}.
$$

Both the chemist's integrals and
$h_{pq}=\delta_{pq}\epsilon_p-\sum_i(2g_{pqii}-g_{piiq})$ are in Hartree.
The pin checks the diagonal RHF Fock matrix and zero first-order singles.
It uses PySCF 2.15.1, specifically `pyscf/fci/cistring.py` functions
`make_strings` and `gen_linkstr_index` for the shared spin strings and links,
and `pyscf/fci/direct_spin1.py` functions `pspace` and `trans_rdm1` for the
entire $10\times10$ determinant space and spin-summed transition densities.

Let $E_I$ be the sum of occupied spin-orbital energies in determinant $I$,
$W=H-\mathrm{diag}(E)$ and $c_0$ the reference unit vector. The pin checks
address order and strictly positive excitation gaps before forming

$$
c_{1I}=\frac{W_{I0}}{E_0-E_I},\qquad
c_{2I}=\frac{[(W-W_{00}\mathbf{1})c_1]_I}{E_0-E_I}\quad(I\ne0).
$$

Both corrections have zero reference coefficient. With $S=c_1^T c_1$,
the normalized ket through order two is
$c_0+\lambda c_1+\lambda^2(c_2-Sc_0/2)$. Write $R_{mn}$ for the transition
density between $c_m$ and $c_n$. The linear term $R_{01}+R_{10}$ vanishes.
Keeping powers through $\lambda^2$ and setting $\lambda=1$ gives

$$
U=R_{00}+R_{11}-S R_{00},\qquad D=U+R_{02}+R_{20}.
$$

The two half-norm terms cancel the contribution from unchanged reference
occupations in $R_{11}$. Only singles in $c_2$ can connect to $c_0$ through
a one-body operator. A separate check uses `pyscf/mp/mp2.py` functions
`kernel` and `make_rdm1` on the same energies and $(ia|jb)$ block to verify
$U$. Dense Hamiltonian storage and its matrix-vector product scale as
$O(N_{\rm det}^2)$ and are confined to this small reference calculation.

## Spatial tensor calculation

For occupied indices $i,j,m,n$ and virtual indices $a,b,c,e,f$, define

$$
\Delta_{ia}=\epsilon_i-\epsilon_a,\qquad
t_{ijab}=\frac{g_{iajb}}{\Delta_{ia}+\Delta_{jb}},\qquad
L_{ijab}=2t_{ijab}-t_{ijba}.
$$

For a fixed spin the opposite-spin partner contributes the direct amplitude.
The same-spin partner contributes direct minus exchange. Their sum gives
$L$, and summing the two choices for the fixed spin gives the outer factor
of two. Depleting occupied orbitals and populating virtual ones changes the blocks with
opposite signs,

$$
U_{ij}=2\delta_{ij}-2\sum_{mab} L_{imab}t_{jmab},\qquad
U_{ab}=2\sum_{ijc} L_{ijac}t_{ijbc}.
$$

Projecting the interaction acting on doubles onto singles gives a particle
term minus a hole term. The only changed blocks in $D$ are

$$
D_{ia}=D_{ai}=\frac{2}{\Delta_{ia}}\left(
\sum_{mef}g_{aemf}L_{imef}-\sum_{mne}g_{mine}L_{mnae}\right).
$$

With $o$ occupied and $v$ virtual orbitals the contractions cost
$O(o^3v^2+o^2v^3)$ operations. Amplitudes and spin weights occupy
$O(o^2v^2)$ space, in addition to the dense input, outputs and any temporary
packing of integral slices by NumPy.

## Checks and limits

Every element of each matrix must agree within absolute tolerance $10^{-12}$
with zero relative tolerance. Tests check finiteness, symmetry, trace four,
zero trace correction, nonzero off-diagonals in both orbital spaces and
$\max |D_{ia}|>10^{-5}$. Omitting normalization must cause an error above
$10^{-4}$. Omitting the singles must also fail the full comparison.

The calculation assumes a real canonical closed shell with a positive
occupied–virtual gap. The deterministic model has no sampling error.
Model choice and perturbative truncation limit the result. This check
establishes second-order algebra only. It gives no exact correlated density
or orbital-relaxed gradient.
