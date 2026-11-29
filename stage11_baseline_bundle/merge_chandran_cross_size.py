from pathlib import Path
import pandas as pd

ROOT = Path("data/algorithm_benchmark_stage11")

BATCHES = {
    8:  ROOT / "chandran_formal_n8_n10",  # n=8 从该批提取
    10: ROOT / "chandran_formal_n8_n10",
    12: ROOT / "chandran_formal_n12",
    14: ROOT / "chandran_formal_n14",
}

OUT = ROOT / "chandran_cross_size_n8_n14"

required = [
    "chandran_dp_summary.csv",
    "chandran_dp_grouped_summary.csv",
    "chandran_dp_pair_checks.csv",
]

# Read each batch once. The n=8 and n=10 records share one directory.
cache = {}
for n, directory in BATCHES.items():
    key = str(directory)
    if key not in cache:
        missing = [f for f in required if not (directory / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing files in {directory}: {missing}"
            )
        cache[key] = {
            name: pd.read_csv(directory / name)
            for name in required
        }

instance_parts = []
grouped_parts = []
pair_parts = []

for n, directory in BATCHES.items():
    data = cache[str(directory)]

    # Keep only the requested n from the shared n=8/n=10 directory.
    inst = data[required[0]].copy()
    inst = inst[inst["n"] == n].copy()
    inst["source_batch"] = directory.name
    instance_parts.append(inst)

    grp = data[required[1]].copy()
    grp = grp[grp["n"] == n].copy()
    grp["source_batch"] = directory.name
    grouped_parts.append(grp)

    pairs = data[required[2]].copy()
    pairs = pairs[pairs["n"] == n].copy()
    pairs["source_batch"] = directory.name
    pair_parts.append(pairs)

instances = pd.concat(instance_parts, ignore_index=True)
grouped = pd.concat(grouped_parts, ignore_index=True)
pairs = pd.concat(pair_parts, ignore_index=True)

# Basic integrity checks.
assert len(instances) == 32, f"Expected 32 instances, got {len(instances)}"
assert instances.groupby("n").size().to_dict() == {
    8: 8, 10: 8, 12: 8, 14: 8
}

assert len(pairs) == 1010, f"Expected 1010 pair checks, got {len(pairs)}"

# Aggregate from raw instance and pair records, not grouped summary flags.
rows = []
for n, sub in instances.groupby("n"):
    psub = pairs[pairs["n"] == n]

    dp_ok = int((sub["dp_status"] == "ok").sum())
    ch_ok = int((sub["chandran_status"] == "ok").sum())
    ch_cap = int(
        sub["chandran_status"].astype(str).str.startswith("capped").sum()
    )
    ch_timeout = int(
        sub["chandran_status"].astype(str).str.contains(
            "timeout", case=False, na=False
        ).sum()
    )

    expected_pairs = int(sub["n_pairs"].sum())
    checked_pairs = len(psub)
    matches = int(psub["support_match"].eq(True).sum())
    mismatches = int(psub["support_match"].eq(False).sum())

    rows.append({
        "n": int(n),
        "instances": len(sub),
        "dp_ok": dp_ok,
        "dp_not_ok": len(sub) - dp_ok,
        "chandran_ok": ch_ok,
        "chandran_capped": ch_cap,
        "chandran_timeout": ch_timeout,
        "expected_pair_checks_if_all_complete": expected_pairs,
        "actual_pair_checks": checked_pairs,
        "support_matches": matches,
        "support_mismatches": mismatches,
        "pair_check_coverage": (
            checked_pairs / expected_pairs if expected_pairs else float("nan")
        ),
        "match_rate_among_checked": (
            matches / checked_pairs if checked_pairs else float("nan")
        ),
        "dp_runtime_median_s": sub["dp_runtime_s"].median(),
        "chandran_runtime_median_s_all_attempts":
            sub["chandran_runtime_s"].median(),
        "dp_states_median":
            sub["dp_unique_states_sum_over_pairs"].median(),
    })

cross = pd.DataFrame(rows).sort_values("n")

OUT.mkdir(parents=True, exist_ok=True)

instances.to_csv(OUT / "combined_instance_summary.csv", index=False)
grouped.to_csv(OUT / "combined_grouped_summary.csv", index=False)
pairs.to_csv(OUT / "combined_pair_checks.csv", index=False)
cross.to_csv(OUT / "cross_size_summary.csv", index=False)

print("MERGE PASS")
print("Output directory:", OUT)
print("Instance rows:", len(instances))
print("Grouped rows:", len(grouped))
print("Pair-check rows:", len(pairs))
print()
print(cross.to_string(index=False))
print()
print("Files written:")
for p in sorted(OUT.glob("*.csv")):
    print(" ", p.name, "rows =", len(pd.read_csv(p)))
