"""Generate the packed H2 reference independently of the research implementation."""

import json

import numpy as np
import pyscf
import scipy
from pyscf import df, gto
from scipy.linalg import eigvalsh, pinv

if __name__ == "__main__":
    molecule = {"atom": "H 0 0 0; H 0 0 1.4", "basis": "sto-3g", "unit": "Bohr"}
    auxbasis = {"H": [[0, [1.0, 1.0]], [0, [1.0 + 2**-14, 1.0]]]}
    cutoff = 1e-7
    aosym = "s2ij"
    mol = gto.M(**molecule, verbose=0)
    aux = df.addons.make_auxmol(mol, auxbasis)
    metric = df.incore.fill_2c2e(mol, aux)
    pairs = df.incore.aux_e2(mol, aux, aosym=aosym).reshape(-1, aux.nao).T
    factor = df.incore.cholesky_eri(mol, auxmol=aux, aosym=aosym, decompose_j2c="eig", lindep=cutoff)
    rank = factor.shape[0]
    gram = factor.T @ factor

    spectrum = eigvalsh(metric)
    inverse, svd_rank = pinv(metric, atol=cutoff, rtol=0, return_rank=True)
    if not 0 < rank == svd_rank < aux.nao:
        raise ValueError("expected matching partial ranks")
    if not (0 < spectrum[0] <= spectrum[-rank - 1] < cutoff / 2 and spectrum[-rank] > 2 * cutoff):
        raise ValueError("expected positive modes well separated across the cutoff")
    np.testing.assert_allclose(gram, pairs.T @ inverse @ pairs, atol=1e-11, rtol=0, equal_nan=False)

    record = {
        "versions": {"pyscf": pyscf.__version__, "scipy": scipy.__version__, "numpy": np.__version__},
        "molecule": molecule,
        "auxbasis": auxbasis,
        "aosym": aosym,
        "cutoff": cutoff,
        "eigenvalues": spectrum.tolist(),
        "metric": metric.tolist(),
        "pairs": pairs.tolist(),
        "rank": rank,
        "gram": gram.tolist(),
    }
    print(json.dumps(record, allow_nan=False))
