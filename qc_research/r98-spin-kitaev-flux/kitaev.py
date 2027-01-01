"""Matrix-free CPU actions for one six-site Kitaev plaquette."""

import numpy as np

_AXES = "XYZXYZ"
_COUPLINGS = {"X": 1.0, "Y": 0.75, "Z": 1.25}
_BASIS = np.arange(1 << len(_AXES))


class _PauliString:
    """Cache the input row and its phase for each output row."""

    def __init__(self, word):
        flip = sign = 0
        for axis in word:
            flip = (flip << 1) | (axis in "XY")
            sign = (sign << 1) | (axis in "YZ")
        self._source = _BASIS ^ flip
        parity = np.bitwise_count(self._source & sign) & 1
        self._phase = 1j ** word.count("Y") * (1.0 - 2.0 * parity)

    def __call__(self, states):
        """Apply to a length-64 vector or a matrix of column vectors."""
        states = np.asarray(states)
        if states.ndim not in (1, 2) or states.shape[0] != _BASIS.size:
            raise ValueError("expected shape (64,) or (64, n)")
        phase = self._phase if states.ndim == 1 else self._phase[:, None]
        return phase * states[self._source]


def _bond_word(i, axis):
    word = ["I"] * len(_AXES)
    word[i] = word[(i + 1) % len(word)] = axis
    return "".join(word)


BONDS = tuple(_PauliString(_bond_word(i, axis)) for i, axis in enumerate(_AXES))
# In the repeating XYZ cycle, edge i+1 supplies the axis missing at site i.
flux = _PauliString(_AXES[1:] + _AXES[:1])
_FIELDS = {axis: _PauliString(axis + "I" * (len(_AXES) - 1)) for axis in "XY"}


def hamiltonian(states, field=None):
    """Apply H, optionally adding +X₀/8 or +Y₀/8 for field 'X' or 'Y'."""
    result = np.zeros_like(states, dtype=np.complex128)
    for axis, bond in zip(_AXES, BONDS, strict=True):
        result -= _COUPLINGS[axis] * bond(states)
    if field is not None:
        result += _FIELDS[field](states) / 8
    return result


def commutator(operator, states):
    """Apply [operator, W] to a vector or batch of columns."""
    return operator(flux(states)) - flux(operator(states))
