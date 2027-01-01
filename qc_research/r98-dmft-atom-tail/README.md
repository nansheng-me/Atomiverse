# Hubbard atom from positive Matsubara frequencies

This CPU research example reconstructs the dimensionless, per-spin imaginary-time
Green function of one isolated, half-filled orbital. It assumes a repulsive
interaction, particle-hole symmetry and no bath. It does not iterate a DMFT
self-consistency condition or infer a real-frequency spectrum.

Run from the checkout root in Bash with the local research environment available.

```bash
slug=r98-dmft-atom-tail
source <(grep '^py=' qc_research/check.sh)
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
PYTHONPATH="qc_research:qc_research/$slug" "$py" -B - <<'PY'
import numpy as np
from fixtures.dmft.dmft import anderson_ed
from transform import atom_tau

beta, u = 8, 2
z = 1j * np.pi * (2 * np.arange(256) + 1) / beta
samples = anderson_ed(z, beta, u, [], [])
print(atom_tau(samples, beta, u, [0, beta / 2, beta]))
PY
```

The endpoints mean $0^+$ and $\beta^-$. The independent trace gives
$(-0.5, -0.018309496736843265, -0.5)$ at these three times.
Supply $U$ and frequencies in eV, and $\beta$, times and frequency-domain
samples in inverse eV. Use finite real scalars with $\beta>0$ and $U\geq0$.
The transform converts both to double precision before computing the frequencies
and moments. Complex parameters raise `ValueError`.
The input vector must start at $z_0=i\pi/\beta$ and
contain consecutive positive fermionic frequencies $z_n=i\pi(2n+1)/\beta$.
Times can be nonuniform and in any order.

## Two independent calculations

[anderson_ed](../fixtures/dmft/dmft.py#L75-L104) (fixture revision
`204de87`) diagonalizes $H=U(n_\uparrow-1/2)(n_\downarrow-1/2)$ once
with empty bath and hopping lists. Its annihilation matrices use lower-bit
parity. For normalized Boltzmann weights $p_i$ it sums
$|\langle i|d_\uparrow|j\rangle|^2(p_i+p_j)/(z_n+E_i-E_j)$ over four
Fock states. The fixture's two-site loop adds a bath, so the example calls
the diagonalization directly.

[The pin](pin.py) uses only the standard library. Set $a=U/2$. A common
energy shift gives $(a,0,0,a)$ in empty, up, down, double order. The only
annihilation transitions are up to empty and double to down. Thus

$$
G(\tau)=-\frac{\mathrm{Tr}[e^{-(\beta-\tau)H}d_\uparrow
 e^{-\tau H}d_\uparrow^\dagger]}{Z}
=-\frac{e^{-a\tau}+e^{-a(\beta-\tau)}}{2(1+e^{-\beta a})}.
$$

Integrating with $e^{z_n\tau}$ and using $e^{z_n\beta}=-1$ gives
$G(z_n)=z_n/(z_n^2-a^2)$. This checks the frequency input separately.

## Inverse and error budget

[The transform](transform.py) pairs conjugate frequencies after subtracting
two moments. The inverse of $1/z$ is $-1/2$ inside the interval. The inverse
of $1/z^3$ has second derivative $-1/2$ and vanishes at both endpoints by
odd-frequency cancellation. Restoring both terms gives

$$
G_N(\tau) = -\tfrac12+\frac{a^2\tau(\beta-\tau)}4+
\frac2\beta\operatorname{Re}\sum_{n=0}^{N-1}
 e^{-z_n\tau}\left[G(z_n)-1/z_n-a^2/z_n^3\right].
$$

For each time the phases are $q,q^3,q^5,\ldots$ with $q=e^{-i\pi\tau/\beta}$.
A cumulative product uses the common ratio $q^2$. The complex128 matrix
multiplies one residual vector. For $M$ times this costs $O(MN)$ work and
storage, including $M$ complex exponentials.

The exact residual $a^4/[z^3(z^2-a^2)]$ has magnitude at most $a^4/|z|^5$.
Convexity bounds the omitted midpoint sum of $(n+1/2)^{-5}$ by the integral
of $x^{-5}$ from $N$ to infinity. The uniform absolute cutoff bound is

$$
B=\frac2\beta a^4\left(\frac{\beta}{2\pi}\right)^5\frac1{4N^4}.
$$

[The tests](test_atom_tail.py) use $(\beta,U)=(4,0),(4,2),(8,2)$ and the
12 time fractions in the pin. They check the ED vector to $10^{-13}$ inverse
eV and reuse its first 64, 128 and 256 entries. Each time must agree within
$B+2\times10^{-13}$ with zero relative tolerance. The extra allowance covers
rounding on these inputs. Two more cases, $(6,2)$ and $(4,2+2^{-12})$,
exercise rounding in the prefactor and cubic moment. At 256 frequencies the
same parameters supplied as float32 must give identical results to double
precision. Large $\beta U$ can amplify cancellation in the
restored moments. There is no sampling uncertainty.

Interacting maximum errors must decrease on this grid. At 256 frequencies
the maximum must be below $5\times10^{-11}$ for every case. Reflection,
the endpoint sum of $-1$ and the free limit of $-1/2$ are checked separately.
For $(8,2)$ the control keeps the interacting samples and sets the transform's
moment to zero, removing both cubic terms. Its interior error must fail the
same threshold and exceed $10^{-7}$.
