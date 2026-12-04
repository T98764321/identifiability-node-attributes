#!/usr/bin/env python3
"""Reproduce the topology-paired split-minus-merge results in the paper.

Input:
    data/phase_gap/splitmerge_topology_paired_90.csv

For each branching condition, this script computes the topology-level mean
split and merge gaps, the mean paired difference, a percentile bootstrap
interval (200,000 resamples; seed 20261127), and an exact two-sided sign test.
Holm adjustment is applied across the three branching-level sign tests.

The script uses only NumPy and pandas, both listed in requirements.txt.
"""

from __future__ import annotations

from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/phase_gap")
INPUT = ROOT / "splitmerge_topology_paired_90.csv"
OUTPUT = ROOT / "splitmerge_paired_significance.csv"
BOOTSTRAP_REPLICATES = 200_000
BOOTSTRAP_SEED = 20261127
BRANCHINGS = (1, 2, 3)


def exact_two_sided_sign_test(differences: np.ndarray) -> float:
    """Exact two-sided binomial sign-test p-value, excluding zero differences."""
    nonzero = differences[differences != 0]
    n = int(nonzero.size)
    if n == 0:
        return 1.0

    n_positive = int(np.count_nonzero(nonzero > 0))
    n_negative = n - n_positive
    tail = min(n_positive, n_negative)
    probability = sum(comb(n, k) for k in range(tail + 1)) / (2 ** n)
    return min(1.0, 2.0 * probability)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in original order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * p_values[index])
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Missing {INPUT}. Run the paired split-merge aggregation first."
        )

    frame = pd.read_csv(INPUT)
    required = {
        "branching", "topology_id",
        "pair_split_gap_all", "pair_merge_gap_all",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if len(frame) != 90 or frame.duplicated(["branching", "topology_id"]).any():
        raise AssertionError("Expected 90 unique topology-level rows")

    counts = frame.groupby("branching").size().to_dict()
    if counts != {1: 30, 2: 30, 3: 30}:
        raise AssertionError(f"Expected 30 topologies per branching: {counts}")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []

    for branching in BRANCHINGS:
        group = frame.loc[frame["branching"] == branching].sort_values(
            "topology_id"
        )
        split = group["pair_split_gap_all"].to_numpy(dtype=float)
        merge = group["pair_merge_gap_all"].to_numpy(dtype=float)
        differences = split - merge

        if not (np.isfinite(split).all() and np.isfinite(merge).all()):
            raise ValueError(f"Non-finite split/merge values at branching {branching}")

        n = len(differences)
        sample_indices = rng.integers(
            0, n, size=(BOOTSTRAP_REPLICATES, n)
        )
        bootstrap_means = differences[sample_indices].mean(axis=1)
        ci_low, ci_high = np.quantile(bootstrap_means, [0.025, 0.975])

        rows.append({
            "branching": branching,
            "n_topologies": n,
            "mean_split": float(split.mean()),
            "mean_merge": float(merge.mean()),
            "mean_difference": float(differences.mean()),
            "ci95_low": float(ci_low),
            "ci95_high": float(ci_high),
            "n_positive": int(np.count_nonzero(differences > 0)),
            "n_negative": int(np.count_nonzero(differences < 0)),
            "n_zero": int(np.count_nonzero(differences == 0)),
            "exact_two_sided_sign_p": exact_two_sided_sign_test(differences),
        })

    adjusted = holm_adjust([r["exact_two_sided_sign_p"] for r in rows])
    for row, p_adj in zip(rows, adjusted):
        row["holm_adjusted_p"] = p_adj

    result = pd.DataFrame(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)

    # Regression checks against the values printed in the manuscript table.
    expected = {
        1: (0.113498, 0.113498, 0.000000, 0.000000, 0.000000),
        2: (0.113572, 0.045891, 0.067681, 0.067472, 0.067889),
        3: (0.113500, 0.045867, 0.067632, 0.067413, 0.067852),
    }
    for row in rows:
        e = expected[row["branching"]]
        observed = (
            row["mean_split"], row["mean_merge"], row["mean_difference"],
            row["ci95_low"], row["ci95_high"],
        )
        if not np.allclose(observed, e, atol=5e-7, rtol=0):
            raise AssertionError(
                f"Branching {row['branching']} regression mismatch: {observed} != {e}"
            )

    print(result.to_string(index=False, float_format=lambda x: f"{x:.10g}"))
    print(f"\nSaved: {OUTPUT}")
    print("Bootstrap: 200,000 resamples; seed 20261127")
    print("Exact two-sided sign tests; Holm adjustment across three branchings")
    print("PAPER TABLE REPRODUCTION: PASS")


if __name__ == "__main__":
    main()
