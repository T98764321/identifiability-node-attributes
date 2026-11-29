from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("data/phase_gap")

FILES = [
    BASE / "splitmerge_chain1_detail.parquet",
    BASE / "splitmerge_rep2_detail.parquet",
]

KEYS = ["branching", "topology_id"]

CATEGORIES = [
    "coord_coord",
    "coord_relay",
    "coord_term",
    "relay_relay",
    "relay_term",
    "term_term",
]

METRICS = [
    "pair_split_gap_all",
    "pair_merge_gap_all",
    "pair_split_gap_same_orig",
    "pair_merge_gap_diff_orig",
] + [
    f"pair_{direction}_gap_{category}"
    for category in CATEGORIES
    for direction in ["split", "merge"]
]

COUNT_FIELDS = [
    "pair_n_all",
    *[f"pair_n_{category}" for category in CATEGORIES],
]


# ------------------------------------------------------------
# 1. Read and validate the two chains
# ------------------------------------------------------------
frames = []

for path in FILES:
    df = pd.read_parquet(path)
    print(f"{path.name}: {df.shape}")
    frames.append(df)

raw = pd.concat(frames, ignore_index=True)

if len(raw) != 180:
    raise AssertionError(f"Expected 180 rows, got {len(raw)}")

if raw.duplicated(["mcmc_seed_base"] + KEYS).any():
    raise AssertionError("Duplicated chain/topology records")

# Same topology must appear once in each chain.
chain_counts = raw.groupby(KEYS)["mcmc_seed_base"].nunique()
if not (chain_counts == 2).all():
    raise AssertionError("Not every topology has exactly two chains")

# ------------------------------------------------------------
# 2. Average the two MCMC chains within each topology
# ------------------------------------------------------------
topology = (
    raw.groupby(KEYS, as_index=False)[METRICS + COUNT_FIELDS]
    .mean()
)

if len(topology) != 90:
    raise AssertionError(
        f"Expected 90 paired topologies, got {len(topology)}"
    )

# Verify category pair counts are identical across chains.
for field in COUNT_FIELDS + ["pair_n_all"]:
    spread = raw.groupby(KEYS)[field].agg(
        lambda x: float(x.max() - x.min())
    )
    if not np.allclose(spread.to_numpy(), 0):
        raise AssertionError(f"Pair counts differ across chains: {field}")

# ------------------------------------------------------------
# 3. Calculate weighted category contributions
# ------------------------------------------------------------
for direction in ["split", "merge"]:
    contribution_fields = []

    for category in CATEGORIES:
        field = f"pair_{direction}_gap_{category}"
        contribution = f"contrib_{direction}_{category}"

        topology[contribution] = (
            topology[f"pair_n_{category}"]
            * topology[field]
            / topology["pair_n_all"]
        )
        contribution_fields.append(contribution)

    topology[f"contrib_{direction}_total"] = (
        topology[contribution_fields].sum(axis=1)
    )

# Weighted contributions must recover overall Split/Merge.
for direction in ["split", "merge"]:
    error = np.max(np.abs(
        topology[f"contrib_{direction}_total"]
        - topology[f"pair_{direction}_gap_all"]
    ))
    print(f"{direction} weighted contribution max error: {error:.3e}")
    if error > 1e-12:
        raise AssertionError(f"{direction} contribution identity failed")

topology["split_merge_total"] = (
    topology["pair_split_gap_all"]
    + topology["pair_merge_gap_all"]
)

# ------------------------------------------------------------
# 4. Topology-level descriptive summaries
# ------------------------------------------------------------
summary_metrics = (
    METRICS
    + [
        "contrib_split_total",
        "contrib_merge_total",
    ]
    + [
        f"contrib_{direction}_{category}"
        for direction in ["split", "merge"]
        for category in CATEGORIES
    ]
)

rows = []

for branching, group in topology.groupby("branching"):
    for metric in summary_metrics:
        x = group[metric].dropna().to_numpy(float)

        rows.append({
            "branching": branching,
            "metric": metric,
            "n_topologies": len(x),
            "mean": np.mean(x),
            "std": np.std(x, ddof=1),
            "median": np.median(x),
            "p10": np.quantile(x, 0.10),
            "p90": np.quantile(x, 0.90),
        })

summary = pd.DataFrame(rows)

# ------------------------------------------------------------
# 5. Print key overall results
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("OVERALL SPLIT / MERGE")
print("=" * 90)

overall_fields = [
    "pair_split_gap_all",
    "pair_merge_gap_all",
    "split_merge_total",
    "contrib_split_total",
    "contrib_merge_total",
]

print(
    topology.groupby("branching")[overall_fields]
    .agg(["mean", "std", "median"])
    .to_string()
)

# ------------------------------------------------------------
# 6. Print category-conditional rates
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("CATEGORY-CONDITIONAL SPLIT / MERGE RATES")
print("=" * 90)

category_fields = [
    f"pair_{direction}_gap_{category}"
    for category in CATEGORIES
    for direction in ["split", "merge"]
]

print(
    topology.groupby("branching")[category_fields]
    .mean()
    .T.to_string()
)

# ------------------------------------------------------------
# 7. Print weighted category contributions
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("WEIGHTED CATEGORY CONTRIBUTIONS TO OVERALL GAP")
print("=" * 90)

contribution_fields = [
    f"contrib_{direction}_{category}"
    for direction in ["split", "merge"]
    for category in CATEGORIES
]

print(
    topology.groupby("branching")[contribution_fields]
    .mean()
    .T.to_string()
)

# ------------------------------------------------------------
# 8. Pairwise branching differences
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("BRANCHING CONTRASTS: TOPOLOGY-LEVEL MEAN DIFFERENCES")
print("=" * 90)

contrast_fields = [
    "pair_split_gap_all",
    "pair_merge_gap_all",
    "split_merge_total",
    "pair_merge_gap_coord_relay",
    "pair_merge_gap_coord_term",
    "pair_split_gap_relay_relay",
    "pair_split_gap_coord_coord",
]

for metric in contrast_fields:
    means = topology.groupby("branching")[metric].mean()

    print(f"\n{metric}")
    for b1, b2 in [(1, 2), (1, 3), (2, 3)]:
        difference = means.loc[b2] - means.loc[b1]
        print(
            f"  {b2}-{b1}: {difference:+.8f} "
            f"(means {means.loc[b1]:.8f} -> {means.loc[b2]:.8f})"
        )

# ------------------------------------------------------------
# 9. Save results
# ------------------------------------------------------------
topology_path = BASE / "splitmerge_topology_paired_90.csv"
summary_path = BASE / "splitmerge_branching_summary.csv"

topology.to_csv(topology_path, index=False)
summary.to_csv(summary_path, index=False)

print("\nSaved:")
print(topology_path, topology.shape)
print(summary_path, summary.shape)

print("\nALL DESCRIPTIVE ANALYSES COMPLETED")
