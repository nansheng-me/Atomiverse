# Hubbard dimer by exact auxiliary-field enumeration

This CPU example computes the absolute grand partition function of a
two-site Hubbard model at a finite imaginary-time step. It sums every
field history, so the only systematic approximation here is time splitting.

From the research checkout root, run the independent pin, the field sum
and the regression with the scoped interpreter.

```bash
slug=r98-qmc-dqmc-dimer
source <(grep '^py=' qc_research/check.sh)
"$py" -B "qc_research/$slug/pin.py"
PYTHONPATH="qc_research/$slug" "$py" -B -c 'from dqmc import partition; print(partition(1, 2, 1, 8))'
bash qc_research/check.sh "$slug"
```

`partition(t, u, beta, slices)` returns the trace and the number of histories
visited. The example gives approximately `(31.109398237211, 65536)`.
Use the same energy unit for hopping $t$ and repulsion $U \ge 0$ and its
inverse for $\beta>0$. The test uses $t=1$, $U=2$ and $\beta=1$.

## Which trace?

There is one bond, with both hopping directions. The trace includes all
16 states. Particle-hole symmetry gives mean particle number two.

$$
K=-t\sum_\sigma(c^\dagger_{1\sigma}c_{2\sigma}+c^\dagger_{2\sigma}c_{1\sigma}),
\qquad V=U\sum_i(n_{i\uparrow}-1/2)(n_{i\downarrow}-1/2).
$$

The shift includes the constant $U/2$ in $H=H_{\rm unshifted}-(U/2)N+U/2$.
Dropping it changes the absolute trace by a factor $e^{\beta U/2}$.

[The pin](pin.py) orders each spin sector as empty, left, right, both.
The one-spin hopping $h$ connects only left and right. Each hopping term
has even parity, so $K=h\otimes I_4+I_4\otimes h$. The diagonal interaction
is the dot product of the two shifted occupation rows times $U$.
The spectrum has multiplicities 3, 4 and 1 at each sign of $U/2$, $t$
and $\sqrt{4t^2+U^2/4}$ respectively, giving

$$
Z_{\rm ED}=6\cosh(\beta U/2)+8\cosh(\beta t)
+2\cosh(\beta\sqrt{4t^2+U^2/4}).
$$

For $\delta=\beta/L$ and $A=e^{-\delta K/2}$ the independent finite-step
reference is $Z_L=\mathrm{Tr}[(A e^{-\delta V} A)^L]$. The pin diagonalizes
the real symmetric $16\times16$ kinetic matrix once and exponentiates its
eigenvalues for each step size. It scales columns of $A$ by the interaction
weights. It uses NumPy 2.6.0 `numpy/linalg/_linalg.py` (`eigvalsh`, `eigh`
and `matrix_power`). At $t=22$, $U=0$, $\beta=1$ and $L=3$ the split trace
must match the free spectrum within $10^{-13}$ relative error.

## Field sum and checks

[The enumerator](dqmc.py) uses the discrete Hubbard–Stratonovich identity

$$
e^{-\delta U(n_\uparrow-1/2)(n_\downarrow-1/2)}
=\frac{e^{-\delta U/4}}{2}\sum_{s=\pm1}e^{\lambda s(n_\uparrow-n_\downarrow)},
\qquad \cosh\lambda=e^{\delta U/2}.
$$

Empty and doubly occupied sites give a field average of one, singly
occupied sites give $\cosh\lambda$. For site hopping matrix $k$ with
off-diagonal entries $-t$ and zero diagonal, define
$B_{\sigma,j}=e^{-\delta k/2}\mathrm{diag}(e^{\sigma\lambda s_{ij}})e^{-\delta k/2}$.
The half step has diagonal $\cosh(\delta t/2)$ and off-diagonal
$\sinh(\delta t/2)$. Tracing each mode over empty and occupied states
contributes one plus the corresponding eigenvalue of the product. Hence

$$
Z_{\rm HS}=\frac{e^{-\beta U/2}}{4^L}\sum_{\{s\}}
\prod_{\sigma=\pm1}\det(I_2+B_{\sigma,L}\cdots B_{\sigma,1})=Z_L.
$$

Two bits select one of four precomputed field pairs per slice. The CPU
multiplies both spin products in batches and sums the fields as integers.
For each spin product $P_\sigma$, the kinetic factors have unit determinant,
so the two-site identity gives

$$
\det(I_2+P_\sigma)=1+\mathrm{Tr}(P_\sigma)
+\exp\left(\sigma\lambda\sum_{i,j}s_{ij}\right).
$$

This keeps the trace contribution even when adding one to a large diagonal
entry would round away. At $U=80$, $t=\beta=1$, the tests compare one and
four slices with the independent split trace to $10^{-14}$ relative error.

Work grows as $O(L4^L)$ and storage as $O(\min(4096,4^L))$ for this dimer.
Signed 64-bit history IDs allow 1 through 31 slices. Only small grids are
practical. Scalar inputs are promoted to float64 for the calculation.
The products have no low-temperature stabilization. Overflow of intermediate
weights or the final sum raises `FloatingPointError` even if a rescaled
calculation could recover a finite result.

[The tests](test_dqmc.py) require absolute agreement of ED with the formula
within $10^{-12}$ and of the field sum with the split trace within $10^{-10}$
at $L=1,2,4,8$. They reject a missing interaction prefactor and check
$U=0$ and $t=0$ against ED at $L=4$ within $10^{-10}$. The absolute bias
from ED must decrease, with a ratio between 3.8 and 4.1 from four to
eight slices and relative bias below 0.0015 at eight slices.
