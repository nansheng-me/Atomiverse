# Local Green function of the Bethe lattice

This CPU example evaluates a normalized, noninteracting single band. It covers
the local lattice integral used in DMFT with zero self-energy. It does not
solve an impurity model, iterate a bath or take a real-axis boundary value.

From the checkout root, run the following in Bash with the research environment.

```bash
source <(grep '^py=' qc_research/check.sh)
d=qc_research/r98-dmft-bethe
PYTHONPATH="$d" "$py" -B -c 'from bethe import green; print(green(-1.2+0.1j, 2.0))'
"$py" -B "$d/pin.py"
bash qc_research/check.sh r98-dmft-bethe
```

`green(z, half_bandwidth)` takes a finite nonreal scalar or array of energies
and a finite positive scalar half-bandwidth $D=2t$, both in eV. It returns
complex128 values in inverse eV with the input shape. The example in the
upper half-plane gives approximately $-0.562614-0.752432i$.

## Physical branch

The density is $\rho(E)=2\sqrt{D^2-E^2}/(\pi D^2)$ for $|E|\le D$ and zero
outside. Substituting $E=D\cos\theta$ gives

$$
G(z)=\int\frac{\rho(E)}{z-E}\,dE
=\frac{2}{\pi}\int_0^\pi\frac{\sin^2\theta}{z-D\cos\theta}\,d\theta.
$$

With $s^2=z^2-D^2$ and $s\sim z$ at infinity, the integral of
$1/(z-D\cos\theta)$ over the same interval is $\pi/s$. Dividing the
numerator by the denominator and integrating gives

$$
G(z)=\frac{2(z-s)}{D^2}=\frac{2}{z+s},
\qquad s=\sqrt{z-D}\sqrt{z+D}.
$$

Taking the two principal roots separately selects the physical sheet even
at negative real part. The last fraction avoids cancellation in the tail.
Near the float64 limit the implementation scales both energies by $1/8$
and multiplies the resulting transform by $1/8$ to leave room for sums.
Scaling can round a tiny imaginary part to zero. To preserve the side of
the cut, the code reflects lower half-plane inputs into the upper half-plane
before scaling and conjugates their denominators using
$G(\bar z)=\overline{G(z)}$. Evaluation takes $O(M)$ work for $M$ energies.

## Independent reference

The [DMFT fixture](../fixtures/dmft/dmft.py) normalizes weights in
`normalize` and averages shifted inverses in `local_matrix`. For a single
orbital this reduces to the weighted reciprocal used in `fk_half`.
With $E=Dx$, SciPy 1.18.1 `scipy.special.roots_chebyu` supplies nodes
and weights for $\sqrt{1-x^2}$, including the endpoint behavior.

$$
Q_N(z)=\frac{2}{\pi}\sum_{j=1}^N\frac{w_j}{z-Dx_j},
\quad x_j=\cos\theta_j,\quad
w_j=\frac{\pi\sin^2\theta_j}{N+1},\quad \theta_j=\frac{j\pi}{N+1}.
$$

The pin contracts the $M\times N$ reciprocal array with the normalized
weights in $O(MN)$ work and storage. It emits one JSON line
`[D, Re z, Im z, Re Q_1024, Im Q_1024]` per point. The two half-bandwidths
of 2 and 1.3 eV each use 22 points spanning the center, interior, edges,
exterior and imaginary tails in both half-planes.

Tests require unit weight within $10^{-14}$ and separately bound
$Q_{1024}-Q_{512}$, $G-Q_{1024}$ and the conjugation residual by $10^{-12}$
after multiplying each absolute error by $\max(D,|z|)$. Refinement measures
quadrature drift on this grid. The comparison with the closed form also
includes rounding error. The integral requires
$\operatorname{Im}z\,\operatorname{Im}G<0$ and $zG\to1$. On the imaginary
axis for $|\operatorname{Im}z|/D\ge10^8$ the tests require
$|zG-1|\le10^{-12}$. Negative controls exercise a single principal root on
the wrong sheet and subtraction of nearly equal values in the tail.
