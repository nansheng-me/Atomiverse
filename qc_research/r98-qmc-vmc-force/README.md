# Hydrogen VMC exponent derivative

This CPU example estimates $+dE/da$ in Hartree·bohr
for a fixed proton and one electron. The parameter $a>0$ is a Slater exponent
in inverse bohr. A negative result means that increasing $a$ lowers the
variational energy locally.

From the worktree root, run the independent pin and the scoped tests in
separate processes using the offline research environment.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-qmc-vmc-force/pin.py
bash qc_research/check.sh r98-qmc-vmc-force
```

## Independent radial integral

In atomic units $H=-\nabla^2/2-1/r$ and
$\psi_a=(a^3/\pi)^{1/2}\exp(-ar)$. Integration by parts gives
$T=\int |\nabla\psi_a|^2\,d^3r/2=a^2/2$. With $x=2ar$ the radial moments
are $M_k=\int_0^\infty x^k e^{-x}\,dx=k!$. Thus

$$
V=-2a M_1/M_2=-a,\qquad E=a^2/2-a,\qquad E'=a-1.
$$

[pin.py](pin.py) checks both moments and all three derivatives to absolute
tolerance $10^{-13}$ using one two-node Gauss–Laguerre rule, exact through
degree three (SciPy 1.18.1, `scipy/special/_orthogonal.py`, `roots_laguerre`).
The quadrature uses no samples.

## CPU estimator

Hermiticity makes the two wavefunction derivatives of the Rayleigh quotient
equal. Subtracting the normalization term gives
$E'=2\operatorname{Cov}(E_L,O)$, where the radial Laplacian gives
$E_L=H\psi_a/\psi_a=-a^2/2+(a-1)/r$ and
$O=\partial_a\log\psi_a=3/(2a)-r$.

In [vmc.py](vmc.py), `sample_radii(a, count, seed)` integrates out the angles
and draws independent radii from $4a^3 r^2 e^{-2ar}$ using NumPy 2.6.0
`Generator(PCG64(seed)).gamma` with shape 3 and scale $1/(2a)$.
`estimate(a, radii, block_size)` takes a vector in bohr and returns the mean
derivative and its standard error (SE). It rejects masked samples and complex
radii before conversion to float64. Exponents and radii must be finite and
positive. The Coulomb singularity remains unclipped.

Each of $B\ge2$ complete, disjoint blocks of $m\ge2$ radii gives

$$
g_b=\frac{2}{m-1}\sum_{i\in b}
(E_{L,i}-\bar E_{L,b})(O_i-\bar O_b).
$$

The estimator centers $(a-1)/r$ and $-r$ directly. The two constant offsets
cancel in exact arithmetic, but adding them first can round away the variation
at large or small radial scales. Rescaling all radii multiplies the two
centered terms by reciprocal factors, leaving each block estimate unchanged.
Dividing by $m-1$ corrects the bias from estimating both means in the block.
The SE is the sample standard deviation of the block estimates divided by
$\sqrt B$. Rowwise centering and paired products with `numpy.einsum` take
linear time and space in the number of draws for one exponent.

For a separate check on the same draws, `pin.block_moments` expands the
covariance using $r(1/r)=1$. It evaluates
$g_b=2(a-1)m(\bar r_b\,\overline{1/r}_b-1)/(m-1)$ and uses
`scipy.stats.sem` for the SE. This also costs linear time and space.
Use this check on dispersed samples, since nearly identical radii make
the subtraction of one ill-conditioned.

## Reproducible checks

Each row uses 131072 draws. The primary estimate uses 256 blocks of 512.
Regrouping the same radii into 128 blocks of 1024 checks the uncertainty.
All derivatives, errors and SEs below are in Hartree·bohr.

| a | Seed | Pin | Mean ± SE (512) | Absolute error (512) | Mean ± SE (1024) |
| --- | --- | --- | --- | --- | --- |
| 0.75 | 9801 | −0.25 | −0.249194 ± 0.001569 | 0.000806 | −0.249138 ± 0.001541 |
| 1 | 9802 | 0 | 0 ± 0 | 0 | 0 ± 0 |
| 1.25 | 9803 | 0.25 | 0.250427 ± 0.001504 | 0.000427 | 0.250461 ± 0.001436 |

Away from the minimum, the primary absolute error must be at most 0.009
and at most five measured SEs. The SE must be finite and positive and
stay within a factor of two on regrouping. The sample mean radius must
also agree with $3/(2a)$ within five analytic SEs because an overall radial
scale error cancels in the covariance.

Omitting the factor two on those same samples gives −0.124597 and 0.125213.
Their absolute errors of 0.125403 and 0.124787 must fail the 0.009 check.
At $a=1$ the local energy is constant, so this fault is invisible. Both the
absolute derivative and SE there must be at most $10^{-13}$.

The SE describes sampling uncertainty. The trial-state energy error
$E(a)-E(1)=(a-1)^2/2$ Hartree persists even with unlimited draws.
There is no time step, burn-in, basis truncation or finite differencing.
