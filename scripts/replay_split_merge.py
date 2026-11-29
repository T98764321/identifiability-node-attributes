from pathlib import Path
import yaml
import numpy as np
import pandas as pd

from uavrec.generator.params import param_grid
from uavrec.experiments.phase_gap.run_sweep import process_point

BASE = Path("data/phase_gap")

CHAINS = [
    {
        "name": "chain1",
        "config": Path("configs/phase_gap_longchain.yaml"),
        "old_detail": BASE / "pairdiag_chain1_detail.parquet",
    },
    {
        "name": "rep2",
        "config": Path("configs/phase_gap_longchain_rep2.yaml"),
        "old_detail": BASE / "pairdiag_rep2_detail.parquet",
    },
]

SPLIT_MERGE_FIELDS = [
    "pair_split_gap_all",
    "pair_merge_gap_all",
    "pair_split_gap_same_orig",
    "pair_merge_gap_same_orig",
    "pair_split_gap_diff_orig",
    "pair_merge_gap_diff_orig",
    "pair_split_gap_coord_coord",
    "pair_merge_gap_coord_coord",
    "pair_split_gap_coord_relay",
    "pair_merge_gap_coord_relay",
    "pair_split_gap_coord_term",
    "pair_merge_gap_coord_term",
    "pair_split_gap_relay_relay",
    "pair_merge_gap_relay_relay",
    "pair_split_gap_relay_term",
    "pair_merge_gap_relay_term",
    "pair_split_gap_term_term",
    "pair_merge_gap_term_term",
]

OLD_FIELDS = [
    "gap",
    "eta",
    "n_undir",
    "gap_label",
    "gap_partition",
    "ess",
    "ess_label",
    "ess_partition",
    "pair_gap_all",
    "pair_gap_same_orig",
    "pair_gap_diff_orig",
    "pair_gap_coord_coord",
    "pair_gap_coord_relay",
    "pair_gap_coord_term",
    "pair_gap_relay_relay",
    "pair_gap_relay_term",
    "pair_gap_term_term",
]

KEYS = ["branching", "topology_id"]


def compare_old_metrics(new_df, old_path):
    old = pd.read_parquet(old_path)

    merged = new_df.merge(
        old,
        on=KEYS,
        suffixes=("_new", "_old"),
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    if not (merged["_merge"] == "both").all():
        raise AssertionError(
            f"Topology keys differ from {old_path}"
        )

    report = []

    for field in OLD_FIELDS:
        new_col = f"{field}_new"
        old_col = f"{field}_old"

        if new_col not in merged or old_col not in merged:
            print(f"SKIP missing comparison field: {field}")
            continue

        a = merged[new_col].to_numpy(float)
        b = merged[old_col].to_numpy(float)

        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise AssertionError(
                f"{field}: NaN positions differ"
            )

        valid = np.isfinite(a) & np.isfinite(b)
        max_error = (
            float(np.max(np.abs(a[valid] - b[valid])))
            if valid.any()
            else 0.0
        )

        report.append((field, max_error))

        if max_error > 1e-12:
            raise AssertionError(
                f"{field}: max error {max_error}"
            )

    print("\nOld metric replay comparison:")
    for field, error in report:
        print(f"{field:28s} max_error={error:.3e}")

    print("Old metrics: ALL MATCH")


def validate_split_merge(df):
    print("\nSplit/Merge identity checks:")

    categories = [
        "all",
        "same_orig",
        "diff_orig",
        "coord_coord",
        "coord_relay",
        "coord_term",
        "relay_relay",
        "relay_term",
        "term_term",
    ]

    for category in categories:
        gap = df[f"pair_gap_{category}"].to_numpy(float)
        split = df[f"pair_split_gap_{category}"].to_numpy(float)
        merge = df[f"pair_merge_gap_{category}"].to_numpy(float)

        valid = np.isfinite(gap)

        if not np.array_equal(valid, np.isfinite(split)):
            raise AssertionError(
                f"{category}: split NaN pattern differs"
            )

        if not np.array_equal(valid, np.isfinite(merge)):
            raise AssertionError(
                f"{category}: merge NaN pattern differs"
            )

        error = (
            float(np.max(np.abs(
                gap[valid] - split[valid] - merge[valid]
            )))
            if valid.any()
            else 0.0
        )

        print(f"{category:16s} max_error={error:.3e}")

        if error > 1e-12:
            raise AssertionError(
                f"{category}: mismatch != split + merge"
            )

    # 同原始角色节点对不能 Merge。
    assert np.allclose(
        df["pair_merge_gap_same_orig"].fillna(0), 0
    )

    # 异原始角色节点对不能 Split。
    assert np.allclose(
        df["pair_split_gap_diff_orig"].fillna(0), 0
    )

    # 六类节点对计数之和应等于总体节点对数。
    count_fields = [
        "pair_n_coord_coord",
        "pair_n_coord_relay",
        "pair_n_coord_term",
        "pair_n_relay_relay",
        "pair_n_relay_term",
        "pair_n_term_term",
    ]

    category_sum = df[count_fields].sum(axis=1)
    if not np.array_equal(
        category_sum.to_numpy(),
        df["pair_n_all"].to_numpy(),
    ):
        raise AssertionError("Pair category counts do not sum to all")

    # 六类贡献按各自节点对数量加权后应恢复总体失配率。
    weighted = np.zeros(len(df), dtype=float)
    total_n = df["pair_n_all"].to_numpy(float)

    for category in [
        "coord_coord",
        "coord_relay",
        "coord_term",
        "relay_relay",
        "relay_term",
        "term_term",
    ]:
        n_pairs = df[f"pair_n_{category}"].to_numpy(float)
        rate = df[f"pair_gap_{category}"].fillna(0).to_numpy(float)
        weighted += n_pairs * rate

    weighted /= total_n

    if not np.allclose(
        weighted,
        df["pair_gap_all"].to_numpy(float),
        atol=1e-12,
        rtol=0,
    ):
        raise AssertionError("Weighted category rates != overall gap")

    print("All Split/Merge identities: PASS")


all_summaries = []

for chain in CHAINS:
    name = chain["name"]
    config_path = chain["config"]

    print("\n" + "=" * 80)
    print("REPLAY:", name)
    print("CONFIG:", config_path)
    print("=" * 80)

    with config_path.open() as f:
        cfg = yaml.safe_load(f)

    cfg["collect_node_detail"] = False

    params = list(param_grid(cfg))
    if len(params) != 3:
        raise AssertionError(
            f"{name}: expected 3 parameter points, got {len(params)}"
        )

    summaries = []
    details = []

    for p in params:
        summary, detail_rows, _ = process_point((p, cfg))

        summaries.append(summary)
        details.extend(detail_rows)

        print(
            f"branching={p.branching}: "
            f"topologies={len(detail_rows)}"
        )

    summary_df = pd.DataFrame(summaries)
    detail_df = pd.DataFrame(details)

    detail_df["mcmc_seed_base"] = int(cfg["mcmc_seed"])

    if len(detail_df) != 90:
        raise AssertionError(
            f"{name}: expected 90 detail rows, got {len(detail_df)}"
        )

    if detail_df.duplicated(KEYS).any():
        raise AssertionError(f"{name}: duplicated topology keys")

    missing = [
        field for field in SPLIT_MERGE_FIELDS
        if field not in detail_df.columns
    ]
    if missing:
        raise AssertionError(
            f"{name}: missing Split/Merge fields: {missing}"
        )

    validate_split_merge(detail_df)

    compare_old_metrics(
        detail_df,
        chain["old_detail"],
    )

    summary_out = BASE / f"splitmerge_{name}_summary.parquet"
    detail_out = BASE / f"splitmerge_{name}_detail.parquet"

    for output in (summary_out, detail_out):
        if output.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing file: {output}"
            )

    summary_df.to_parquet(summary_out, index=False)
    detail_df.to_parquet(detail_out, index=False)

    all_summaries.append(summary_df)

    print("\nSaved:")
    print(summary_out, summary_df.shape)
    print(detail_out, detail_df.shape)

# 合并两条链的 summary，仅用于核对，不作为独立拓扑样本。
combined = pd.concat(all_summaries, ignore_index=True)

print("\n" + "=" * 80)
print("ALL REPLAYS FINISHED")
print("Summary rows:", len(combined))
print("Expected detail rows: 180")
print("Expected Split/Merge fields:", len(SPLIT_MERGE_FIELDS))
print("GLOBAL RESULT: ALL SPLIT/MERGE REPLAYS VALIDATED")
print("=" * 80)
