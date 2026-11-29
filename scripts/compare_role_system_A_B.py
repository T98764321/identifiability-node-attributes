from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("data/phase_gap")
OUT.mkdir(parents=True, exist_ok=True)

CHAINS = ["chain1", "rep2"]

FILES = {
    "A": {
        c: OUT / f"splitmerge_{c}_detail.parquet"
        for c in CHAINS
    },
    "B": {
        c: OUT / f"systemB_splitmerge_{c}_detail.parquet"
        for c in CHAINS
    },
}

NODE_FILES = {
    "A": {
        c: OUT / f"mcmc_longchain_{c}_nodes.parquet"
        for c in CHAINS
    },
    "B": {
        c: OUT / f"systemB_splitmerge_{c}_nodes.parquet"
        for c in CHAINS
    },
}

KEYS = ["branching", "topology_id"]

METRICS = [
    "gap_label",
    "gap_partition",
    "pair_gap_all",
    "pair_split_gap_all",
    "pair_merge_gap_all",
    "pair_gap_same_orig",
    "pair_gap_diff_orig",
    "pair_split_gap_same_orig",
    "pair_merge_gap_same_orig",
    "pair_split_gap_diff_orig",
    "pair_merge_gap_diff_orig",
    "pair_gap_coord_coord",
    "pair_gap_coord_relay",
    "pair_gap_coord_term",
    "pair_gap_relay_relay",
    "pair_gap_relay_term",
    "pair_gap_term_term",
    "pair_split_gap_coord_coord",
    "pair_merge_gap_coord_coord",
    "pair_split_gap_coord_relay",
    "pair_merge_gap_coord_relay",
    "pair_split_gap_coord_term",
    "pair_merge_gap_coord_term",
    "pair_split_gap_relay_relay",
    "pair_merge_gap_relay_relay",
    "pair_split_gap_term_term",
    "pair_merge_gap_term_term",
]

STRUCTURAL_COLUMNS = [
    "orig_indeg",
    "orig_outdeg",
    "cpdag_a",
    "cpdag_b",
    "cpdag_k",
]

def load_details(system):
    frames = []
    for chain in CHAINS:
        path = FILES[system][chain]
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_parquet(path)
        df["chain"] = chain
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)

    if len(all_df) != 180:
        raise AssertionError(
            f"{system}: expected 180 detail rows, got {len(all_df)}"
        )

    if all_df.duplicated(["chain", *KEYS]).any():
        raise AssertionError(f"{system}: duplicate topology keys")

    return all_df

def validate_topology_identity():
    print("\n========== TOPOLOGY IDENTITY CHECK ==========")

    for chain in CHAINS:
        a = pd.read_parquet(NODE_FILES["A"][chain])
        b = pd.read_parquet(NODE_FILES["B"][chain])

        keys = ["branching", "topology_id", "node_id"]

        for col in STRUCTURAL_COLUMNS:
            if col not in a.columns or col not in b.columns:
                raise AssertionError(f"Missing structural column: {col}")

        merged = a[keys + STRUCTURAL_COLUMNS].merge(
            b[keys + STRUCTURAL_COLUMNS],
            on=keys,
            suffixes=("_A", "_B"),
            how="outer",
            indicator=True,
        )

        if not (merged["_merge"] == "both").all():
            raise AssertionError(
                f"{chain}: A/B node topology records do not align"
            )

        for col in STRUCTURAL_COLUMNS:
            x = merged[f"{col}_A"].to_numpy()
            y = merged[f"{col}_B"].to_numpy()
            if not np.array_equal(x, y, equal_nan=True):
                raise AssertionError(
                    f"{chain}: structural mismatch in {col}"
                )

        print(
            f"{chain}: {len(merged)} node records; "
            "original DAG and CPDAG structural fields identical"
        )

    print("TOPOLOGY IDENTITY CHECK PASSED")

def paired_bootstrap(x, n_boot=20000, seed=20261125):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) == 0:
        return np.nan, np.nan, np.nan

    rng = np.random.default_rng(seed)
    n = len(x)
    means = np.empty(n_boot)

    for i in range(n_boot):
        sample = rng.integers(0, n, size=n)
        means[i] = x[sample].mean()

    return (
        x.mean(),
        np.quantile(means, 0.025),
        np.quantile(means, 0.975),
    )

def main():
    validate_topology_identity()

    A = load_details("A")
    B = load_details("B")

    # 两条链在相同拓扑上取均值，保留拓扑作为独立分析单位
    A_mean = A.groupby(KEYS)[METRICS].mean().reset_index()
    B_mean = B.groupby(KEYS)[METRICS].mean().reset_index()

    paired = A_mean.merge(
        B_mean,
        on=KEYS,
        suffixes=("_A", "_B"),
        how="outer",
        indicator=True,
    )

    if not (paired["_merge"] == "both").all():
        raise AssertionError("A/B topology pairing failed")

    paired.drop(columns="_merge", inplace=True)

    for metric in METRICS:
        paired[f"{metric}_diff_B_minus_A"] = (
            paired[f"{metric}_B"] - paired[f"{metric}_A"]
        )

    paired_path = OUT / "systemA_vs_B_topology_paired.csv"
    paired.to_csv(paired_path, index=False)

    # 每个 branching 的系统A/B均值及配对差值
    rows = []

    for branching, group in paired.groupby("branching"):
        for metric in METRICS:
            xa = group[f"{metric}_A"].to_numpy(float)
            xb = group[f"{metric}_B"].to_numpy(float)
            d = group[f"{metric}_diff_B_minus_A"].to_numpy(float)

            ma = np.nanmean(xa) if np.isfinite(xa).any() else np.nan
            mb = np.nanmean(xb) if np.isfinite(xb).any() else np.nan

            md, lo, hi = paired_bootstrap(
                d,
                seed=20261125 + int(branching) * 100 + METRICS.index(metric),
            )

            rows.append({
                "branching": branching,
                "metric": metric,
                "system_A_mean": ma,
                "system_B_mean": mb,
                "difference_B_minus_A": md,
                "paired_bootstrap_95ci_low": lo,
                "paired_bootstrap_95ci_high": hi,
                "n_topologies": int(np.isfinite(d).sum()),
            })

    summary = pd.DataFrame(rows)
    summary_path = OUT / "systemA_vs_B_branching_comparison.csv"
    summary.to_csv(summary_path, index=False)

    # 重点机制的紧凑输出
    focus = [
        "gap_label",
        "gap_partition",
        "pair_gap_all",
        "pair_split_gap_all",
        "pair_merge_gap_all",
        "pair_split_gap_relay_relay",
        "pair_merge_gap_coord_relay",
        "pair_merge_gap_coord_term",
    ]

    print("\n========== SYSTEM A vs SYSTEM B ==========")
    print("Difference convention: B - A")
    print("Bootstrap unit: paired topology, chains averaged first")

    for metric in focus:
        print(f"\n--- {metric} ---")
        sub = summary[summary["metric"] == metric].sort_values("branching")
        print(sub.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\nSaved:")
    print(paired_path)
    print(summary_path)
    print("\nSYSTEM A/B COMPARISON COMPLETED")

if __name__ == "__main__":
    main()
