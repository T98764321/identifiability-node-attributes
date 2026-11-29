import json
import numpy as np
import pandas as pd

BASE = "data/phase_gap/"

FILES = [
    ("chain1", BASE + "mcmc_longchain_chain1_nodes.parquet"),
    ("rep2", BASE + "mcmc_longchain_rep2_nodes.parquet"),
]

total_records = 0
total_different_records = 0
total_candidate_incidence = 0

for chain, path in FILES:
    df = pd.read_parquet(path)

    required = [
        "branching", "cpdag_a", "cpdag_b",
        "cpdag_k", "x_counts", "mcmc_n_samples"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"{path}: missing columns {missing}")

    print(f"\n========== {chain} ==========")

    for branching, group in df.groupby("branching"):
        different_records = 0
        candidate_incidence = 0
        total_samples = 0

        for row in group.itertuples(index=False):
            a = int(row.cpdag_a)
            b = int(row.cpdag_b)
            k = int(row.cpdag_k)
            K = int(row.mcmc_n_samples)

            counts = np.asarray(
                json.loads(row.x_counts),
                dtype=np.int64
            )

            if len(counts) < k + 1:
                raise RuntimeError(
                    f"Invalid x_counts length: k={k}, "
                    f"len={len(counts)}"
                )

            if counts[:k+1].sum() != K:
                raise RuntimeError(
                    f"x_counts sum mismatch: {counts.sum()} != {K}"
                )

            # x = number of outgoing oriented undirected edges.
            x = np.arange(k + 1)

            # Correct A/B disagreement condition:
            # A: indegree >= 2 => TERM
            # B: only pure sink => TERM
            candidate = (
                (a + k - x >= 2)
                & (b + x >= 1)
            )

            candidate_n = int(counts[:k+1][candidate].sum())

            candidate_incidence += candidate_n
            total_samples += K

            if candidate_n > 0:
                different_records += 1

        n_records = len(group)
        rate = candidate_incidence / total_samples

        print(
            f"branching={branching}: "
            f"records={n_records}, "
            f"different_node_records={different_records}, "
            f"candidate_incidences={candidate_incidence:,}, "
            f"candidate_rate={rate:.6f}"
        )

        total_records += n_records
        total_different_records += different_records
        total_candidate_incidence += candidate_incidence

print("\n========== TOTAL ==========")
print("node-topology records:", total_records)
print("records with A/B differences:", total_different_records)
print("corrected candidate incidences:", f"{total_candidate_incidence:,}")
