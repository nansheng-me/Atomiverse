# Independent spin scaling for MP2

Use `scs.scaled_energy` on CPU to rescore one canonical closed-shell MP2
calculation with different spin weights. Supply the Hartree–Fock energy and
the **unscaled** opposite-spin and same-spin doubles energies in Hartree (Ha).
The result is `(e_corr, e_tot)` in Ha. Both keyword weights are dimensionless
and default to 1. All five inputs must be finite.

Run this example from the worktree root with Python 3.12.

```bash
PYTHONPATH=qc_research/mp2-scs python3 -B - <<'PY'
from scs import scaled_energy

raw = (-10.0, -6.25, -2.0)
print(scaled_energy(*raw))                               # (-8.25, -18.25)
print(scaled_energy(*raw, os_scale=0.25, ss_scale=1.75))  # (-5.0625, -15.0625)
print(scaled_energy(*raw, os_scale=0, ss_scale=0))        # (-0.0, -10.0)
PY
```

For Grimme SCS-MP2 use `os_scale=6/5, ss_scale=1/3`
(J. Chem. Phys. **118**, 9095, 2003). For SOS-MP2 use `1.3` and `0`.
Setting one weight to zero removes only that channel. Setting both to zero
recovers HF. The function assumes zero singles. It does no orbital optimization,
integral transformation, spin decomposition, or open-shell treatment.

## Derivation and checks

For real orbitals let \(G_{iajb}=(ia|jb)\) and
\(\Delta_{iajb}=\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b\).
Sum over ordered occupied indices \(i,j\) and virtual indices \(a,b\).

\[
D=\sum_{iajb}G_{iajb}^2/\Delta_{iajb},\qquad
X=\sum_{iajb}G_{iajb}G_{ibja}/\Delta_{iajb}.
\]

Opposite spins contribute \(D\), and same spins contribute \(D-X\).
With weights \(u,v\), the correlation is \(u E_{OS}+v E_{SS}\).
Add it once to HF for the total. Reusing the raw channels takes two
multiplications and two additions per weight pair, with constant storage.

The exact test enumerates \(G_{iajb}=B_{ia}B_{jb}\) with
\(B=\mathrm{diag}(1,2)\), \(\Delta=-4\) Ha and HF of −10 Ha, following
`RiMp2EnergyContractsActivePairsAndScalesSpinChannels` in
[the model test](../../tests/cpu/scf/internal/test_mp2_pack.cpp).
This gives \(D=-25/4\) and \(X=-17/4\) Ha. The independent reference evaluates
\((u+v)D-vX\) with exact fractions. With only the second occupied orbital,
\(D=X=-4\) Ha and the same-spin weight has no effect. The negative control
swaps the weights. It must pass for (1, 1) and fail for (1/4, 7/4).
The test catches that comparison failure. Both energies use an absolute
tolerance of 1e-12 Ha for the model and 1e-8 Ha for water, with zero relative
tolerance and no NaN matches.

## Reproduce the water reference

The independent [pin script](pin.py) uses PySCF 2.15.1 on neutral singlet
water in Å (O at 0, 0, 0.1173 and H at 0, ±0.7572, −0.4692), all electrons,
STO-3G, no density fitting. It requires RHF convergence at `conv_tol=1e-12`
and zero singles. PySCF's `mp/__init__.py` selects RMP2. In `mp/mp2.py`,
`_make_eris` transforms the occupied–virtual block and `kernel` contracts
one occupied slice at a time. The pin discards doubles amplitudes and reads
`e_corr`, `e_tot`, `emp2_scs` and `e_tot_scs` directly from the MP2 object.
It checks the raw channels against [the water pins](../../python/tests/test_hf_bindings.py)
before printing one JSON record.

From the worktree root in Bash, with `TMPDIR` set to the assigned scratch directory,
run the offline pin and the scoped tests. The tests alone use the pinned values
in [test_scs.py](test_scs.py) and need no live reference calculation.

```bash
set -euo pipefail
source <(grep '^py=' qc_research/check.sh)
mkdir -p "${TMPDIR:?Set TMPDIR to the assigned scratch directory}"
export PYSCF_TMPDIR="$TMPDIR" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -B qc_research/mp2-scs/pin.py
bash qc_research/check.sh mp2-scs
```
