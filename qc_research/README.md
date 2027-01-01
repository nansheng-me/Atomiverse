# Quantum chemistry research checks

This branch contains CPU reference calculations and integration tests under
`qc_research/`. The snapshot comes from the local research branch at
`d07b883`, based on Atomiverse `7576ffcce`. It leaves the production library
unchanged. The subsequent MP2 patch targets the CPU model of the tiled reduction.
No GPU performance result follows from these tests.

## Run the checks

From the repository root, point QC_PYTHON to a Python 3.12 environment
with NumPy, SciPy and PySCF installed. The reference environment uses
NumPy 2.6.0, SciPy 1.18.1 and PySCF 2.15.1. Individual module READMEs
describe additional requirements for regenerating reference data.

```bash
export QC_PYTHON="$(command -v python3)"
bash qc_research/check.sh
bash qc_research/check.sh gpu-mp2-tile
bash qc_research/check.sh r102-cas-truncation
"$QC_PYTHON" qc_research/verify_solid.py
```

The manifest in tasks.json describes the original 70 tasks. The full runner
discovers additional test directories on disk. The number of tests is not
a count of production features.

## Review paths

- **Molecular correlation** — gpu-mp2-layout and gpu-mp2-tile exercise integral
  ordering and spin-resolved reduction. The extreme-range tests use synthetic
  inputs. The exact fallback trades time for numerical range.
- **Active spaces** — r102-cas-truncation compares retained Schmidt weights
  with squared overlaps at one cut of an eight-site chain. It does not
  validate a full DMRG sweep.
- **Solids** — verify_solid.py passes finite Gamma-point silicon GW output to
  TDA-BSE and checks the input hash, orbital order and matrix reconstruction.
  A separate test reconstructs a noninteracting projected Green function and
  inverse Weiss field. Neither calculation establishes material convergence.
