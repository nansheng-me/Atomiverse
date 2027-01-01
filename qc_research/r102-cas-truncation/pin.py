"""Retained probabilities from the independent full spin-space projection."""

import json
from importlib import import_module

RANKS = (1, 4, 7, 16)
ATOL = 1e-12
RTOL = 0


def reference():
    """Check the bipartition and attach retained weights in density cutoff order."""
    result = import_module("r98-cas-dmrg-truncation.pin").reference()
    rows = result["truncations"]
    if result["cut_after"] != 4 or tuple(row["rank"] for row in rows) != RANKS:
        raise ValueError("Expected cut after site 4 and ranks 1, 4, 7, 16")
    for row in rows:
        row["retained"] = 1 - row["discarded"]
    result.update(atol=ATOL, rtol=RTOL)
    return result


if __name__ == "__main__":
    print(json.dumps(reference(), allow_nan=False))
