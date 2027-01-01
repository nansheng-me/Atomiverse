# Bosonic normalization of two real BSE transitions

This CPU example checks a full Bethe–Salpeter response matrix with both forward
and backward amplitudes. It takes real symmetric float64 blocks in an orthonormal
transition basis. It does not build a material kernel or measure performance.

From the worktree root, in the offline research environment, run

```bash
source <(grep '^py=' qc_research/check.sh)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$py" -B qc_research/r98-bse-bosonic-norm/pin.py
bash qc_research/check.sh r98-bse-bosonic-norm
```

The pin prints one JSON object. The tests launch it in a separate process and
pass its blocks to `solve(a, b)` in [test_bosonic_norm.py](test_bosonic_norm.py).
The result is a vector of positive energies in ascending order followed by
their negatives in matching order (Ha), and a matrix of corresponding columns.

## Metric and analytic pin

For $H=\left(\begin{smallmatrix}A&B\\-B&-A\end{smallmatrix}\right)$ and
$J=\mathrm{diag}(I,-I)$, $H^\dagger J=JH$ makes distinct real modes
orthogonal in the $J$ metric. Write $M=A-B$, $N=A+B$, $p=X+Y$, $q=X-Y$.
Then $Mq=\omega p$ and $Np=\omega q$.

[pin.py](pin.py) constructs exact dyadic blocks from

$$
P=\begin{pmatrix}1&1\\0&2\end{pmatrix},\quad
Q=P^{-T}=\begin{pmatrix}1&0\\-1/2&1/2\end{pmatrix},\quad
M=P\,\mathrm{diag}(u,2)P^T,\quad N=Q\,\mathrm{diag}(v,2)Q^T.
$$

Since $P^TQ=I$, $MN=P\,\mathrm{diag}(uv,4)P^{-1}$. For $(u,v)=(1,1)$
the positive roots are 1 and 2 Ha with $p=P$, $q=Q$. Thus $X=(P+Q)/2$,
$Y=(P-Q)/2$. Exchanging $X,Y$ gives the negative partners and
$Z=\left(\begin{smallmatrix}X&Y\\Y&X\end{smallmatrix}\right)$ satisfies
$Z^\dagger JZ=J$. The positive columns have ordinary overlap of magnitude
$3/8$. Euclidean normalization changes their $J$ norms to $8/9$ and $8/21$.

The second pair stays at $\pm2$ Ha in this family. The first pair determines
whether the entire problem must be rejected.

| $(u,v)$ | Reason for rejection |
| --- | --- |
| $(1,-1)$ or $(-1,1)$ | Imaginary roots $\pm i$ Ha |
| $(1,0)$ | Defective double zero from $uv=0$. A dense solve may split this root. |
| $(-1,-1)$ | At $+1$ Ha, $p=P_1$ and $q=-Q_1$ give norm $-1$ despite real energies. |

Two further pins use the sum and difference of the transitions as eigenvectors.
For $M_{ij}=1/2$ and $N=\left(\begin{smallmatrix}513&-511\\-511&513\end{smallmatrix}\right)/256$,
$MN$ has identical rows and eigenvalues $1/128$ and zero. The entire problem
must fail even if roundoff gives a positive last Cholesky pivot.
For $M=I$ and $N$ with diagonal $1+d$ and off-diagonal $1-d$, $d=2^{-25}$,
the difference mode has energy $\sqrt{2d}=2^{-12}$ Ha. Both this mode and
the sum mode at $\sqrt{2}$ Ha must retain unit positive norm.

## CPU reduction and checks

A separate singular case takes $r=(7,5)^T$, $N=rr^T/64$ and
$M=(1185/1024)I-N$. Since $r^Tr=74$, $MN=N/1024$ has eigenvalues
zero and $74/65536$. Roundoff in $L^TNL$ can lift the zero above the
squared-frequency threshold, so the solver checks $N$ directly.

Check both $M$ and $N$ before factoring $M=LL^T$, then diagonalize
$C=L^TNL=U\,\mathrm{diag}(\omega^2)U^T$. Each matrix $D$ in $\{M,N,C\}$
must satisfy $\lambda_{\min}(D)>64\epsilon_{64}\lVert D\rVert_\infty$
at its own scale. Any failed check or a failed Cholesky factorization
raises `ValueError` before taking frequency square roots.

For each column set $p=LU/\sqrt{\omega}$ and solve
$L^Tq=U\sqrt{\omega}$. This gives $Mq=\omega p$ and $p^Tq=I$ across the
columns by orthogonality of $U$. It avoids amplifying cancellation in
$Np$ by dividing by a small $\omega$. The solve uses cubic work and
quadratic storage in the number of transitions.

For comparison, PySCF 2.15.1 uses the same response equations in
`pyscf/tdscf/_lr_eig.py` (`real_eig`, `TDDFT_subspace_eigen_solver`).
Here the basis already has identity overlap and no unstable root is filtered
out. The reference fixture [solve](../fixtures/bse/bse.py) uses the
Tamm–Dancoff approximation, which omits the backward amplitudes.

The tests use zero relative tolerance and absolute tolerance $10^{-12}$ Ha
for all signed energies and entries of $HZ-Z\,\mathrm{diag}(\omega)$.
The same absolute tolerance, dimensionless, applies to every metric entry,
each sign-independent column outer product, the overlap and the control norms.
