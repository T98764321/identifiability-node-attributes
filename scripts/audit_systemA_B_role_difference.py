import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("data/phase_gap")
CHAINS = ["chain1", "rep2"]

FILES = {
    "A": {
        c: BASE / f"mcmc_longchain_{c}_nodes.parquet"
        for c in CHAINS
    },
    "B": {
        c: BASE / f"systemB_splitmerge_{c}_nodes.parquet"
        for c in CHAINS
    },
}

KEYS = ["branching", "topology_id", "node_id"]

frames = []

for chain in CHAINS:
    a = pd.read_parquet(FILES["A"][chain])
    b = pd.read_parquet(FILES["B"][chain])

    cols = KEYS + [
        "orig_role",
        "orig_role_name",
        "orig_indeg",
        "orig_outdeg",
    ]

    m = a[cols].merge(
        b[cols],
        on=KEYS,
        suffixes=("_A", "_B"),
        validate="one_to_one",
    )

    m["chain"] = chain
    frames.append(m)

df = pd.concat(frames, ignore_index=True)

df["role_changed"] = (
    df["orig_role_A"] != df["orig_role_B"]
)

# 系统A相对系统B的定义差异节点
candidate = (
    (df["orig_indeg_A"] >= 2)
    & (df["orig_outdeg_A"] >= 1)
)

print("========== ROLE DIFFERENCE AUDIT ==========")
print("Total node records:", len(df))
print("A/B role disagreements:", int(df["role_changed"].sum()))
print("Nodes with indeg>=2 and outdeg>=1:", int(candidate.sum()))
print(
    "Candidate nodes classified differently:",
    int((candidate & df["role_changed"]).sum())
)

print("\nRole counts: System A")
print(df["orig_role_name_A"].value_counts(dropna=False))

print("\nRole counts: System B")
print(df["orig_role_name_B"].value_counts(dropna=False))

print("\nDisagreements by branching:")
print(
    df.assign(candidate=candidate).groupby("branching").agg(
        node_records=("node_id", "size"),
        candidate_nodes=("candidate", "sum"),
        role_disagreements=("role_changed", "sum"),
    ).to_string()
)

print("\nCandidate nodes by branching:")
print(
    df.assign(candidate=candidate)
      .groupby("branching")["candidate"]
      .sum()
      .to_string()
)

print("\nExamples of differing nodes:")
cols = KEYS + [
    "orig_indeg",
    "orig_outdeg",
    "orig_role_name_A",
    "orig_role_name_B",
    "chain",
]
print(
    df.loc[df["role_changed"], cols]
      .head(30)
      .to_string(index=False)
)

if df["role_changed"].sum() == 0 and candidate.sum() == 0:
    print(
        "\nCONCLUSION: The two role definitions coincide "
        "on all generated original DAGs."
    )
elif df["role_changed"].sum() == 0:
    print(
        "\nWARNING: Candidate nodes exist but role labels agree. "
        "Check role implementation and saved outputs."
    )
else:
    print(
        "\nROLE DIFFERENCES EXIST: investigate why aggregate "
        "metrics are identical."
    )

print("\nAUDIT COMPLETED")
