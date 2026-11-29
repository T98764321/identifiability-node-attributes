import json
import numpy as np
import pandas as pd
from collections import Counter

base = "data/phase_gap/"

for chain in ["chain1", "rep2"]:
    df = pd.read_parquet(
        base + f"mcmc_longchain_{chain}_nodes.parquet"
    )

    print(f"\n========== {chain} ==========")

    for branching, g in df.groupby("branching"):
        selected = g[
            (g["cpdag_a"] == 0)
            & (g["cpdag_b"] > 0)
            & (g["cpdag_k"] > 0)
        ]

        k_counter = Counter()
        x_counter = Counter()
        candidate_by_k = Counter()
        total_by_k = Counter()

        for row in selected.itertuples(index=False):
            k = int(row.cpdag_k)
            counts = np.asarray(
                json.loads(row.x_counts),
                dtype=np.int64
            )

            if counts[:k+1].sum() != int(row.mcmc_n_samples):
                raise RuntimeError("x_counts sum mismatch")

            k_counter[k] += 1

            for x, count in enumerate(counts[:k+1]):
                x_counter[(k, x)] += int(count)
                total_by_k[k] += int(count)

                if k - x >= 2:
                    candidate_by_k[k] += int(count)

        print(f"\nbranching={branching}")
        print("Selected nodes by k:", dict(sorted(k_counter.items())))

        print("MCMC x distribution (k, x):")
        for key, value in sorted(x_counter.items()):
            print(f"  k={key[0]}, x={key[1]}: {value:,}")

        print("Candidate rate by k:")
        for k in sorted(total_by_k):
            c = candidate_by_k[k]
            t = total_by_k[k]
            print(
                f"  k={k}: candidate={c:,}, "
                f"total={t:,}, rate={c/t:.8f}"
            )
