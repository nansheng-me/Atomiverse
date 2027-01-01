"""Independent scalar projection of the static site BSE, in Hartree."""

import json
import platform

import numpy as np

SEED = 7401
PAIR = np.array([[0.2, 0.1], [0.1, 0.3]])
SPINS = {"singlet": 2, "triplet": 0}


def complex_case():
    """Seven sites, two occupied and three empty states, three independent probes."""
    rng = np.random.default_rng(SEED)
    orbitals, _ = np.linalg.qr(rng.normal(size=(7, 5)) + 1j * rng.normal(size=(7, 5)))
    gaps = np.array([0.1, 0.32, 0.65]) - np.array([[-0.7], [-0.3]])
    a, b = rng.normal(size=(2, 7, 7))
    screened = (a @ a.T + np.eye(7)) / 7
    bare = screened + (b @ b.T + np.eye(7)) / 7
    probes = rng.normal(size=(6, 3)) + 1j * rng.normal(size=(6, 3))
    return orbitals[:, :2], orbitals[:, 2:], gaps, bare, screened, probes


def dense_h(occupied, empty, gaps, bare, screened, spin):
    """Sum every ordered bra/ket pair over both site indices, without symmetrizing."""
    products = [np.outer(e, o.conj()) for o in occupied.T for e in empty.T]
    sites = range(len(occupied))
    matrix = np.diag(gaps.ravel()).astype(complex)
    for p, bra in enumerate(products):
        for q, ket in enumerate(products):
            for g in sites:
                for h in sites:
                    matrix[p, q] -= bra[g, h].conjugate() * screened[g, h] * ket[g, h]
                    matrix[p, q] += SPINS[spin] * bra[g, g].conjugate() * bare[g, h] * ket[h, h]
    np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-12, rtol=0, equal_nan=False)
    return matrix


def main():
    from qc_research.fixtures.bse.bse import solve

    fixture = solve([-0.3, 0.2], np.multiply.outer(PAIR, PAIR), 1)
    d, u = np.linalg.eigh(PAIR)
    v = np.outer(d, d)
    *model, x = complex_case()
    outputs = {}
    for spin, factor in SPINS.items():
        analytic = 0.5 - 0.06 / 1.08 + factor * 0.01
        scalar = dense_h(u.T[:, :1], u.T[:, 1:], np.array([[0.5]]), v, v / 1.08, spin)
        values = [scalar.item(), fixture[spin].item()]
        np.testing.assert_allclose(values, analytic, atol=1e-13, rtol=0, equal_nan=False)
        matrix = dense_h(*model, spin)
        imag = np.abs(np.triu(matrix.imag, 1)).max()
        if imag <= 1e-6:
            raise AssertionError("pin must distinguish conjugate off-diagonals")
        y = matrix @ x
        outputs[spin] = {
            "analytic": analytic,
            "fixture": fixture[spin].item(),
            "max_imag_offdiag": float(imag),
            "hermiticity_defect": float(abs(matrix - matrix.conj().T).max()),
            "Y": np.stack((y.real, y.imag), axis=-1).tolist(),
        }
    record = {
        "input": "bse_dense_pin.complex_case",
        "seed": SEED,
        "shapes": {k: a.shape for k, a in zip(("O", "E", "gaps", "V", "W", "X"), (*model, x), strict=True)},
        "order": "p=i*v+a",
        "units": "Ha",
        "encoding": "Y[p,r] = [real,imag]",
        "atol": 1e-12,
        "scalar_atol": 1e-13,
        "rtol": 0,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "outputs": outputs,
    }
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
