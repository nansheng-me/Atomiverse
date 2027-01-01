# Low-temperature susceptibility of two linked dimers

Two identical antiferromagnetic spin-½ dimers form an open chain. One end
of each dimer participates in the weak link. The Hamiltonian is

    H = J (S₁·S₂ + S₃·S₄) + K S₂·S₃ − h M,     M = Σᵢ Sᶻᵢ.

Set J = 1 and kB = gμB = ℏ = 1. The CPU calculation returns the uniform
zero-field susceptibility of **all four spins** in units of 1/J. Divide
by four for the per-spin value. This finite, isotropic model has no
periodic bond, anisotropy or coupling to other clusters.

## Run from the checkout root

Use the same Python interpreter and NumPy installation as the research runner.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
dir=qc_research/r98-spin-linked-dimers
PYTHONPATH="$dir" "$py" -B -c 'from linked_dimers import susceptibility; print(susceptibility(0.1, 0.05))'
"$py" -B "$dir/pin.py"
bash qc_research/check.sh r98-spin-linked-dimers
```

`susceptibility(link, temperature)` takes a finite real scalar K/J and a finite
positive T/J, either scalar or array, and preserves the temperature shape.
`multiplets` converts K/J to a Python float before arithmetic so NumPy
unsigned integers and single-precision scalars use the same precision.
The example gives Jχ ≈ 1.89216210 × 10⁻⁷. The checks cover weak links and
low temperatures as specified below. At sufficiently smaller temperatures
the excited-state weights can underflow in float64.

## Six multiplets

`multiplets(link)` returns one (S, E/J) pair per multiplet. For spin ½,
Sᵢ·Sⱼ = Pᵢⱼ/2 − 1/4, where P exchanges two spins. In the singlet sector,
couple two singlets or two triplets to total spin zero. The diagonal
entries are −3J/2 and J/2 − K/2, and the mixing magnitude is √3 K/4.
Diagonalization gives

    S = 0     E = −J/2 − K/4 ± √(4J² − 2JK + K²)/2.

In M = 1 the down spin can occupy either an outer or an inner site.
Take even and odd combinations under reflection within each pair.
Both two-state blocks have off-diagonal J/2. The even diagonal is
(K/4, K/4) and the odd one is (K/4, −3K/4). The symmetric state
belongs to the quintet. The other three states each identify a triplet.

    S = 2     E =  J/2 + K/4
    S = 1     E = −J/2 + K/4
    S = 1     E = −K/4 ± √(J² + K²)/2

Since H commutes with M, χ = ∂⟨M⟩/∂h at h = 0 equals
(⟨M²⟩ − ⟨M⟩²)/T. Spin reversal gives ⟨M⟩ = 0. Summing m² over each
multiplet gives S(S+1)(2S+1)/3. A common energy shift cancels from the ratio.

    w = exp[−(E − Emin)/T]
    Z = Σ (2S+1) w
    χ = Σ S(S+1)(2S+1) w / (3 T Z)

The CPU path evaluates six weights per temperature with linear work and
storage in the number of temperatures.

## Independent checks

The executable `pin.py` prints JSON with the input grid, energies grouped
by M, and Jχ in temperature order. It embeds diag(½, −½) and the unit
raising matrix on each site by Kronecker products. The transpose lowers
a spin. Each of the three reusable bonds is

    Sᶻᵢ Sᶻⱼ + (S⁺ᵢ S⁻ⱼ + S⁻ᵢ S⁺ⱼ)/2.

The 16 basis indices have M = 2 minus the number of set bits. Once per
coupling the reference diagonalizes the five real symmetric blocks of
sizes 1, 4, 6, 4, 1. It retains repeated energies, shifts by the global
minimum and evaluates both magnetization moments over all 16 states.
The dense solve costs O(Σ nₘ³) for block sizes nₘ, followed by 16 weights
per temperature. NumPy 2.6.0 provides `kron` in `numpy/lib/_shape_base_impl.py`
and `eigvalsh` in `numpy/linalg/_linalg.py` (real symmetric LAPACK solver).

Tests use K/J = 0, 0.05, 0.1 and T/J = 0.025, 0.05, 0.1, 0.2, 0.25.
Each multiplet contributes one energy to each sector with |M| ≤ S.
Sorted energies must agree to 10⁻¹² J absolute. Susceptibilities must be
finite, positive and agree to 10⁻¹¹ relative with zero absolute tolerance.
For K = 0, each dimer has a singlet and a triplet separated by J. With
q = exp(−J/T), the shifted partition function is (1 + 3q)² and
χ = 4q/[T(1 + 3q)]. The regression at K/J = 0.1 and T/J = 0.05 requires
the same comparison to reject an omitted link by more than 10% of the
linked response.
