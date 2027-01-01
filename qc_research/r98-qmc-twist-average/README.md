# Fixed-particle twist averaging

This CPU example averages the ground-state energy of eight noninteracting
spin-½ electrons over four boundary conditions on a 4×3 square lattice.
Spacing and hopping are one. Energies and gaps are in hopping units.
The sample is discrete and deterministic. It includes neither interactions
nor a stochastic many-body walk.

Run from the checkout root with the offline research environment available.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
d=qc_research/r98-qmc-twist-average
PYTHONPATH="$d" "$py" -B - <<'PY'
from sampler import twist_average

samples, mean = twist_average()
for s in samples:
    print(s.twist, s.weight, s.energy, s.gap, s.occupations)
print(mean)
PY
"$py" -B "$d/pin.py"
bash qc_research/check.sh r98-qmc-twist-average
```

`twist_average(shape, electrons, seeds)` takes two positive integer side
lengths, an even electron count and a nonempty sequence of twist pairs
in turns. Each component must be a finite, unmasked Python or NumPy integer
or floating-point scalar. Booleans, `fractions.Fraction`, `numpy.datetime64`
and `numpy.timedelta64` raise `ValueError`. A masked component also raises
`ValueError` even if the value stored under the mask is finite.
This also applies to masked rows returned by an indexed sequence with
`__len__` and `__getitem__`.
For $S$ seeds, each seed contributes both signs in order, each
weighted by $1/(2S)$. Repeated twists retain their weight.
For $M=L_x L_y$ sites and $p=N_e/2$ filled orbitals, require $0<p<M$
and a gap $\epsilon_{p+1}-\epsilon_p>10^{-10}$ at **every** twist.
The zero-twist eight-electron case fails this test.

## Two independent calculations

Write $\psi(r+L_d e_d)=e^{2\pi i\alpha_d}\psi(r)$ and
$\psi(r)=e^{i q\cdot r}u(r)$ with $q_d=2\pi\alpha_d/L_d$.
Then $u$ is periodic. In this gauge the positive lattice Laplacian acts as

$$
(Hu)(r)=4u(r)-\sum_{d=x,y}
\left[e^{i q_d}u(r+e_d)+e^{-i q_d}u(r-e_d)\right].
$$

[The sampler](sampler.py) keeps the original signed labels. It reduces
each component modulo the corresponding side length before converting
the remainder to floating point, so integer seeds beyond $2^{53}$ retain
their mode labels. Supply these as integers, since a floating-point array
can already have rounded the input.

In the periodic gauge each column is a lattice translation of the first,
$H_{r,s}=c(r-s)$ with $c=H\delta_0$. The sampler builds $c$ for each sign,
adding both links even on one- and two-site axes. The convolution theorem
gives the eigenvalues directly in the translation eigenbasis,

$$
\epsilon_\alpha(n)=\sum_r c(r)\exp\left(-2\pi i\sum_d n_d r_d/L_d\right).
$$

NumPy's unnormalized `fft.fft2` gives these levels in unshifted
$(n_x,n_y)$ order. Sorting the levels with their indices resolves momentum
before filling, so closely spaced levels across an accepted gap cannot mix.
The lowest $p$ modes each receive two electrons. The energy is twice their
eigenvalue sum. The transform and sort cost $O(M\log M)$ time with $O(M)$
working storage per twist.

When the FFT gap lies within $w=64\,\mathrm{ulp}(8)$ of the cutoff, roundoff
can change which filled mode is highest or which empty mode is lowest.
Here $\mathrm{ulp}(8)$ is the double-precision spacing at the upper band
edge. The sampler includes every filled mode within $w$ of the highest
filled level and every empty mode within $w$ of the lowest empty level.
The gap between the two groups is much larger than $w$, so membership
is unchanged.

For each candidate the sampler recomputes $2-2\cos k_d$ on each axis,
with $k_d=2\pi(n_d+\alpha_d)/L_d$. It reduces the exact integer ratio of
each input twist modulo the lattice period and uses cosine symmetry to
keep $0\le k_d\le\pi$. Starting at $P=40$ decimal digits, the sampler
computes $2\pi=12\arcsin(1/2)$ and the cosines by summing their Taylor
series until the next term leaves the rounded sum unchanged. The arcsine
terms shrink by at least a factor of four. The cosine terms alternate
and decrease in magnitude from degree two onward.

Subtracting nearly equal levels can hide which side of the cutoff the
gap lies on. If the distance to the cutoff is at most $P^2 10^{6-P}$ in
hopping units, the sampler doubles $P$ and recomputes all candidates.
This guard allows for rounding in both the term recurrences and their
sums on the scale of the full band. It only controls precision. The
acceptance test remains strictly $\epsilon_{p+1}-\epsilon_p>10^{-10}$,
applied before converting the gap to a Python float. An accepted gap can
therefore print as $10^{-10}$. Exact equality is impossible for rational
twists on a finite lattice. Each level is an integer minus a sum of roots
of unity, so a rational difference of levels must be an integer.
For $K$ candidates the binary searches and refinement take
$O(\log M+KP)$ arithmetic operations at up to $P$ digits.

On a $2\times2$ lattice with four electrons and $0\le a<b<1/2$, the
frontier modes are $(0,1)$ and $(1,0)$. The regression checks both sides
of the cutoff using their factored gap
$8\sin(\pi(b+a)/2)\sin(\pi(b-a)/2)$ for twist $(a,b)$ and its reverse.
Two binary64 examples lie about $1.4\times10^{-41}$ above and
$1.2\times10^{-41}$ below the cutoff. A fifth-degree sine expansion
bounds the absolute error of the independent check below $3\times10^{-46}$.

The regressions check reflection on a $14\times3$ lattice and axis exchange
on an $11\times11$ lattice. Near half turns on both axes, exciting either
axis costs $d_x$ or $d_y$ and exciting both costs $d_x+d_y$. With two or
six electrons the gap is therefore $\min(d_x,d_y)$ in either axis order.

[The executable pin](pin.py) enumerates $0\le n_d<L_d$ for four explicit
signed inputs. Substituting a plane wave gives $k_d=2\pi(n_d+\alpha_d)/L_d$
and $\epsilon(n)=4-2\cos k_x-2\cos k_y$. It tabulates the two axis
contributions, sorts the Cartesian sums with their labels, and uses
`math.fsum` for $E_\alpha=2\sum_{j=1}^p\epsilon_j$ and the mean.
This takes $O(M\log M)$ time and $O(M)$ space per twist. Each listed mode
has occupation two and every other mode has occupation zero.

| Twists in turns | Total energy | Gap |
| --- | ---: | ---: |
| ±(1/8, 1/4) | 13.761412911361 | 0.951689519504 |
| ±(3/8, 3/8) | 13.176274627110 | 1.325705459910 |

The equal-weight mean is **13.468843769235585**. The regression uses the
full JSON precision, zero relative tolerance and $10^{-12}$ absolute
tolerance for energies, gaps, counts and occupations. Twist labels, weights
and occupied indices must match exactly. Time reversal preserves energy
but maps each label to $(-n_x\bmod L_x,-n_y\bmod L_y)$. Copying the
positive occupations to the negative twist must fail that occupation check.
