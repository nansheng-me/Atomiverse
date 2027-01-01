"""Half-cell z cutoff for a neutral layer. Atomic units, Gz = 2 pi n / L."""
import csv
import math
from numbers import Integral
from pathlib import Path

from scipy.integrate import quad

pi = math.pi


def kernel(q, n, L, *, neutral=False):
    """Return v(q,Gz) in Ha bohr^3; q=|q_parallel+G_parallel| in inverse bohr.

    At the exact origin no finite physical limit exists. A neutral density may
    drop that single Fourier term, explicitly requesting neutral=True.
    """
    if not isinstance(n, Integral) or not math.isfinite(q) or not math.isfinite(L) or q < 0 or L <= 0:
        raise ValueError('require q>=0, integer n, L>0, all finite')
    if q == 0 and n == 0:
        if not neutral:
            raise ValueError('divergent head requires explicit neutrality')
        return 0.
    x = q * (L / 2)
    if n == 0:
        # Divide by q in two stages to avoid q**2 underflow.
        return (4*pi * (-math.expm1(-x) / q)) / q
    factor = 1 + math.exp(-x) if n % 2 else -math.expm1(-x)
    norm = math.hypot(q, 2*pi*n/L)
    return 4*pi*factor/norm/norm


def real_energy(d, width, sigma):
    """Gauss-law field energy per area for two opposite normalized Gaussians."""
    t = math.sqrt(2)*width
    def field(z):
        return 2*pi*sigma*(math.erf((z+d/2)/t)-math.erf((z-d/2)/t))
    val, _ = quad(lambda z: field(z)**2/(8*pi), 0, math.inf, epsabs=1.e-15, epsrel=1.e-13)
    return 2*val


def closed_form(d, width, sigma):
    x = d/(2*width)
    return 2*pi*sigma**2*(d*math.erf(x)+2*width/math.sqrt(pi)*math.expm1(-x*x))


def reciprocal(L, d, width, sigma, cutoff, truncate=True):
    """Planar q=0 Fourier series. The two sheets have exactly zero net charge."""
    nmax = math.floor(cutoff*L/(2*pi))
    def term(n):
        g = 2*pi*n/L
        rho = 2*sigma*math.sin(g*d/2)*math.exp(-.5*(width*g)**2)
        v = kernel(0., n, L) if truncate else 4*pi/g**2
        return v*rho**2
    return math.fsum(term(n) for n in range(1, nmax+1))/L


def sweep():
    d, width, sigma = 4., .5, .01
    ref = real_energy(d, width, sigma)
    assert abs(ref-closed_form(d,width,sigma)) < 2.e-16
    with Path('vacuum.csv').open('w') as f:
        out = csv.writer(f)
        out.writerow('L_bohr gmax_invbohr nmax isolated_real_Ha_bohr2 halfcell_Ha_bohr2 periodic_Ha_bohr2 abs_error_halfcell abs_error_periodic abs_error_periodic_corrected'.split())
        for L in [12,16,20,24,32,48,64,96]:
            for cutoff in [4,8,12,16,20]:
                a = reciprocal(L,d,width,sigma,cutoff)
                b = reciprocal(L,d,width,sigma,cutoff,False)
                out.writerow([L,cutoff,math.floor(cutoff*L/(2*pi)),ref,a,b,abs(a-ref),abs(b-ref),abs(b+2*pi*(d*sigma)**2/L-ref)])
                if cutoff == 20:
                    print(f'L={L:2} ref={ref:.15g} cut={a:.15g} periodic={b:.15g} errors={abs(a-ref):.4g}, {abs(b-ref):.4g}')


if __name__ == '__main__':
    sweep()
