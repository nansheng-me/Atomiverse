#!/usr/bin/env python3
"""Independent directed Decimal enclosures for real MP2 terms in Hartree."""

import json
import math
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext
from itertools import permutations, product


def reference(terms):
    """Round the enclosed sum once, preserving the sign of an individual zero."""
    for v, w, d in terms:
        if not all(isinstance(t, float) and math.isfinite(t) for t in (v, w, d)) or d == 0:
            raise ValueError("Expected finite binary64 inputs and a nonzero denominator")

    endpoints = []
    for mode in (ROUND_FLOOR, ROUND_CEILING):
        with localcontext(prec=2048, rounding=mode):
            total = None
            for triple in terms:
                x, y, z = map(Decimal.from_float, triple)
                term = x * y / z
                total = term if total is None else total + term
            if total is None:
                raise ValueError("Expected at least one term")
            if len(terms) > 1 and total.is_zero():
                total = Decimal(0)
            endpoints.append(float(total).hex())
    if endpoints[0] != endpoints[1]:
        raise ArithmeticError(f"Ambiguous binary64 enclosure {endpoints}")
    return float.fromhex(endpoints[0])


def cases():
    """Yield labelled triples, with exact and general normal cases distinguished."""
    tiny = math.ulp(0.0)
    normal = sys.float_info.min
    largest = sys.float_info.max
    big, small = 2.0**900, 2.0**-900
    for a, b, c in product((-1.0, 1.0), repeat=3):
        yield "signed", (a * big, b * big, c * big)
        yield "zero v", (a * 0.0, b * tiny, c * largest)
        yield "zero w", (a * largest, b * 0.0, c * tiny)
        yield "signed tie", (a * tiny, b * 0.5, c)
        yield "subnormal denominator", (a * tiny, b * tiny, c * tiny)
        yield "general", (a * 1.2, b * 1.7, c * 1.3)
        yield "general", (a * 1.7 * big, b * 1.3 * big, c * 0.7 * big)
        yield "general", (a * 1.7 * small, b * 1.3 * small, c * 0.7 * small)
    yield "product underflows", (small, small, small)
    yield "division overflows", (big, small, small)
    yield "division underflows", (small, big, big)
    yield "subnormal tie", (normal + math.ulp(normal), 0.5, 1.0)
    # 1.1 * 1.9 rounds down to the denominator. The exact ratio
    # scaled by 2**-1075 lies just above half of the smallest subnormal.
    yield "above rounded tie", (1.1 * 2.0**-537, 1.9 * 2.0**-538, float.fromhex("0x1.0b851eb851eb8p+1"))
    yield "odd tie", (tiny, 1.5, 1.0)
    yield "even tie", (tiny, 2.5, 1.0)
    yield "round to normal", (normal, math.nextafter(1.0, 0.0), 1.0)
    for toward in (0.0, math.inf):
        yield "half neighbor", (tiny, math.nextafter(0.5, toward), 1.0)
        yield "normal neighbor", (math.nextafter(normal, toward), 1.0, 1.0)
        yield "maximum neighbor", (largest, math.nextafter(1.0, toward), 1.0)
    yield "maximum", (largest, largest, largest)
    yield "negative overflow", (-largest, 1.0, tiny)
    # (2**54 - 1) * 2**970 is the midpoint between max and 2**1024.
    yield "overflow tie", ((2.0**27 - 1) * 2.0**485, (2.0**27 + 1) * 2.0**485, 1.0)
    # Rounded mantissa multiplication would produce the denominator exactly.
    yield (
        "finite below overflow",
        (
            float.fromhex("0x1.9b1f2826ca7f2p+512"),
            float.fromhex("0x1.9b575bc124bc8p+512"),
            float.fromhex("0x1.4a4ba83396859p+1"),
        ),
    )
    for index, invalid in product(range(3), (math.nan, math.inf, -math.inf)):
        triple = [1.0, 1.0, 1.0]
        triple[index] = invalid
        yield "nonfinite", tuple(triple)
    for zero in (-0.0, 0.0):
        yield "zero denominator", (0.0, 1.0, zero)


def cancellations():
    """Generate exactly representable terms for checking summation separately."""
    big = 2.0**900
    yield from permutations(((big, big, big), (math.ulp(0.0), 1.0, 1.0), (-big, big, big)))
    yield ((big, big, big), (-big, big, big))
    yield ((math.nextafter(1.0, math.inf), 1.0, 1.0), (-1.0, 1.0, 1.0))


if __name__ == "__main__":
    rows = []
    for name, inputs in cases():
        row = {"case": name, "inputs": [x.hex() for x in inputs]}
        try:
            expected = reference([inputs])
        except ValueError:
            row["reject"] = "invalid"
        else:
            if math.isinf(expected):
                row["reject"] = "overflow"
            else:
                row["expected"] = expected.hex()
        rows.append(row)
    sums = [
        {"terms": [[x.hex() for x in term] for term in terms], "residual": reference(terms).hex()}
        for terms in cancellations()
    ]
    print(json.dumps({"unit": "Ha", "cases": rows, "cancellations": sums}, allow_nan=False))
