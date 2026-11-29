import ast
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("data/phase_gap")
CHAINS = ["chain1", "rep2"]

def parse_counts(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return [int(x) for x in value]

def audit_chain(chain):
    pa = BASE / f"mcmc_longchain_{chain}_nodes.parquet"
    pb = BASE / f"systemB_splitmerge_{chain}_nodes.parquet"

    a = pd.read_parquet(pa)
    b = pd.read_parquet(pb)

    keys = ["branching", "topology_id", "node_id"]

    cols = keys + [
        "cpdag_a", "cpdag_b", "cpdag_k",
        "x_counts", "mcmc_n_samples",
    ]

    m = a[cols].merge(
        b[cols],
        on=keys,
        suffixes=("_A", "_B"),
        validate="one_to_one",
    )

    results = []

    for _, row in m.iterrows():
        aa = int(row["cpdag_a_A"])
        ba = int(row["cpdag_b_A"])
        k = int(row["cpdag_k_A"])
        counts_a = parse_counts(row["x_counts_A"])
        counts_b = parse_counts(row["x_counts_B"])

        assert (
            aa == int(row["cpdag_a_B"])
            and ba == int(row["cpdag_b_B"])
            and k == int(row["cpdag_k_B"])
        ), "A/B CPDAG mismatch"

        assert counts_a == counts_b, (
            f"A/B MCMC x_counts mismatch: {row[keys].to_dict()}"
        )

        assert len(counts_a) == k + 1, (
            f"x_counts length mismatch: k={k}, counts={counts_a}"
        )

        n_samples = int(row["mcmc_n_samples_A"])
        assert sum(counts_a) == n_samples, (
            f"Sample count mismatch: {sum(counts_a)} != {n_samples}"
        )

        # x=0,...,k
        candidate_count = sum(
            counts_a[x]
            for x in range(k + 1)
            if aa + x >= 2 and ba + k - x >= 1
        )

        results.append({
            **{key: row[key] for key in keys},
            "candidate_sample_count": candidate_count,
            "mcmc_n_samples": n_samples,
            "candidate_sample_rate": candidate_count / n_samples,
        })

    out = pd.DataFrame(results)
    out_path = BASE / f"systemA_B_mcmc_role_audit_{chain}.csv"
    out.to_csv(out_path, index=False)

    print(f"\n========== {chain} ==========")
    print("Node-topology records:", len(out))
    print(
        "Node-topology records with role differences:",
        int((out["candidate_sample_count"] > 0).sum())
    )
    print(
        "Total candidate MCMC node-sample incidences:",
        int(out["candidate_sample_count"].sum())
    )

    print("\nBy branching:")
    print(
        out.groupby("branching").agg(
            node_records=("node_id", "size"),
            differing_node_records=(
                "candidate_sample_count",
                lambda x: int((x > 0).sum())
            ),
            candidate_incidences=(
                "candidate_sample_count", "sum"
            ),
            mean_candidate_rate=(
                "candidate_sample_rate", "mean"
            ),
        ).to_string()
    )

    examples = out[out["candidate_sample_count"] > 0]
    if len(examples):
        print("\nFirst differing node examples:")
        print(examples.head(20).to_string(index=False))
    else:
        print("\nNo role differences in sampled MEC extensions.")

    print("Saved:", out_path)
    return out

all_results = []
for chain in CHAINS:
    all_results.append(audit_chain(chain))

print("\n========== FINAL ==========")
total = sum(
    int(x["candidate_sample_count"].sum())
    for x in all_results
)
print("Total candidate incidences across both chains:", total)

if total == 0:
    print(
        "CONCLUSION: System A and B coincide on all "
        "recorded MCMC extension samples."
    )
else:
    print(
        "CONCLUSION: Role-definition differences occur "
        "in sampled MEC extensions."
    )

print("MCMC EXTENSION AUDIT COMPLETED")
