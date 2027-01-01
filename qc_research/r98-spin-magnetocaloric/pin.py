"""Independent 60-digit multiplet sum for the equilateral spin-1/2 triangle."""

import json
from decimal import Decimal, localcontext
from itertools import combinations, product

FIELDS = tuple(
    map(
        Decimal,
        ["0", ".5", "-.5", "1.4", "-1.4", "1.49", "-1.49", "1.5", "-1.5", "1.51", "-1.51", "1.6", "-1.6", "2", "-2"],
    )
)
TEMPERATURES = tuple(map(Decimal, [".001", ".02", ".25", "1", "5"]))
# Two S=1/2 doublets followed by one S=3/2 quartet.
PROJECTIONS = tuple(map(Decimal, ["-.5", ".5", "-.5", ".5", "-1.5", "-.5", ".5", "1.5"]))


def reference(h: Decimal, temperature: Decimal):
    """Evaluate magnetization, pairwise energy variance and Shannon entropy."""
    with localcontext() as context:
        context.prec = 60
        energies = [Decimal(q) / 4 - h * m for q, m in zip([-3] * 4 + [3] * 4, PROJECTIONS, strict=True)]
        ground = min(energies)
        weights = [((ground - e) / temperature).exp() for e in energies]
        partition = sum(weights)
        p = [w / partition for w in weights]
        magnetization = sum(w * m for w, m in zip(p, PROJECTIONS, strict=True))
        heat = sum(p[i] * p[j] * ((energies[i] - energies[j]) / temperature) ** 2 for i, j in combinations(range(8), 2))
        entropy = -sum(w * w.ln() for w in p)
        return float(magnetization), float(heat), float(entropy)


if __name__ == "__main__":
    for field, temp in product(FIELDS, TEMPERATURES):
        moment, capacity, entropy = reference(field, temp)
        print(
            json.dumps(
                {"h": float(field), "T": float(temp), "M": moment, "C_h": capacity, "S": entropy}, allow_nan=False
            )
        )
