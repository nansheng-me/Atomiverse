"""Mixed canonical form of an open matrix product state on CPU."""

import numpy as np


def mixed_canonical(sites, center):
    """Return independent (left, physical, right) tensors with the norm at center.

    The zero-based center keeps the scale and phase of the represented state.
    Inputs must be finite real or complex tensors with matching positive bonds
    and unit end bonds. Reduced QR can shrink oversized bonds without truncation.
    """
    chain = [np.asarray(site) for site in sites]
    if not chain:
        raise ValueError("expected a nonempty chain")
    if isinstance(center, bool) or not isinstance(center, (int, np.integer)):
        raise TypeError("center must be an integer site index")
    center = int(center)
    if not 0 <= center < len(chain):
        raise ValueError("center outside the chain")

    bond = 1
    for i, site in enumerate(chain):
        if site.ndim != 3 or min(site.shape) == 0:
            raise ValueError(f"site {i} needs three positive dimensions")
        if site.shape[0] != bond:
            raise ValueError(f"site {i} needs left bond {bond}")
        if site.dtype.kind not in "iufc":
            raise TypeError(f"site {i} must be real or complex")
        chain[i] = np.asarray(site, dtype=np.complex128 if np.iscomplexobj(site) else np.float64, order="C")
        if not np.isfinite(chain[i]).all():
            raise ValueError(f"site {i} must be finite")
        bond = site.shape[2]
    if bond != 1:
        raise ValueError("right end bond must be one")
    if len(chain) == 1:
        return [chain[0].copy()]

    for i in range(center):
        left, physical, right = chain[i].shape
        q, r = np.linalg.qr(chain[i].reshape(left * physical, right), mode="reduced")
        chain[i] = q.reshape(left, physical, -1)
        neighbor = chain[i + 1]
        chain[i + 1] = (r @ neighbor.reshape(right, -1)).reshape(-1, *neighbor.shape[1:])

    for i in range(len(chain) - 1, center, -1):
        left, physical, right = chain[i].shape
        q, r = np.linalg.qr(chain[i].reshape(left, physical * right).conj().T, mode="reduced")
        chain[i] = q.conj().T.reshape(-1, physical, right)
        neighbor = chain[i - 1]
        chain[i - 1] = (neighbor.reshape(-1, left) @ r.conj().T).reshape(*neighbor.shape[:2], -1)

    return chain
