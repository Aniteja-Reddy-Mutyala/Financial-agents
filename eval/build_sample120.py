"""Builds eval/routing_fresh_sample120.json: a seeded, stratified 120-query
sample of the frozen fresh routing set (eval/routing_fresh_set.json).

Cells are (stratum, number of expected agents bucketed 1 / 2 / 3+). Every
non-empty cell gets at least one query; the rest of the 120 slots are shared
in proportion to cell size by largest remainder. Within a cell the queries
are drawn with random.Random(SEED). The source set is read-only here and its
sha256_of_items must match before anything is written.

    python3 eval/build_sample120.py
"""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

SEED = 4242
N = 120
ROOT = Path(__file__).resolve().parent
SET_PATH = ROOT / "routing_fresh_set.json"
OUT_PATH = ROOT / "routing_fresh_sample120.json"


def bucket(n_agents):
    return min(n_agents, 3)


def allocate(cell_sizes, total):
    """At least 1 per non-empty cell, remaining slots by largest remainder
    on the proportional share; never more than the cell holds."""
    alloc = {c: 1 for c in cell_sizes}
    remaining = total - len(cell_sizes)
    weights = {c: n for c, n in cell_sizes.items()}
    wsum = sum(weights.values())
    shares = {c: remaining * weights[c] / wsum for c in cell_sizes}
    for c in cell_sizes:
        alloc[c] += int(shares[c])
    left = total - sum(alloc.values())
    order = sorted(cell_sizes, key=lambda c: shares[c] - int(shares[c]), reverse=True)
    i = 0
    while left > 0:
        c = order[i % len(order)]
        if alloc[c] < cell_sizes[c]:
            alloc[c] += 1
            left -= 1
        i += 1
    return alloc


def main():
    data = json.loads(SET_PATH.read_text())
    digest = hashlib.sha256(json.dumps(data["items"], sort_keys=True).encode()).hexdigest()
    assert digest == data["meta"]["sha256_of_items"], "frozen set was modified"
    print("[set] sha256_of_items =", digest)
    cells = defaultdict(list)
    for item in data["items"]:
        cells[(item["stratum"], bucket(len(item["expected"])))].append(item["id"])
    sizes = {c: len(ids) for c, ids in cells.items()}
    alloc = allocate(sizes, N)
    rng = random.Random(SEED)
    chosen = []
    for c in sorted(cells):
        chosen += rng.sample(sorted(cells[c]), alloc[c])
    chosen = sorted(chosen)
    out = {
        "meta": {
            "source_file": "eval/routing_fresh_set.json",
            "source_sha256_of_items": digest,
            "seed": SEED,
            "n": len(chosen),
            "stratification": "cells = (stratum, expected-agent-count bucket 1/2/3+); min 1 per non-empty cell, rest by largest remainder; sample within a cell with random.Random(seed) over sorted ids",
            "cell_sizes": {f"{s}|{k}": n for (s, k), n in sorted(sizes.items())},
            "cell_allocation": {f"{s}|{k}": alloc[(s, k)] for (s, k) in sorted(alloc)},
        },
        "ids": chosen,
    }
    OUT_PATH.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["meta"]["cell_allocation"]), "n =", len(chosen))


if __name__ == "__main__":
    main()
