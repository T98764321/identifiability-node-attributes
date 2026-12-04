from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("data/phase_gap")

all_node_results = []
EXPECTED_TOPOLOGIES_PER_CHAIN = 90
EXPECTED_NODE_ROWS_PER_CHAIN = 90 * 36
EXPECTED_CONSTANT_NODE_IDS = set(range(28, 36))
TOL = 1e-12


def require(condition, message):
    if not condition:
        raise AssertionError(message)


print("=" * 72)
print("1. NODE PARQUET SCHEMA")
print("=" * 72)

for chain in ("chain1", "chain2"):
    nodes = pd.read_parquet(
        ROOT / f"ess_audit_{chain}" / "nodes.parquet"
    )
    print(f"\n{chain}:")
    print(nodes.columns.tolist())

    candidates = [
        c for c in nodes.columns
        if any(s in c.lower() for s in (
            "role", "type", "class", "node_id", "node"
        ))
    ]
    print("Relevant columns:", candidates)

print("\n" + "=" * 72)
print("2. CONSTANT NODE IDENTITIES")
print("=" * 72)

for chain in ("chain1", "chain2"):
    nodes = pd.read_parquet(
        ROOT / f"ess_audit_{chain}" / "nodes.parquet"
    )
    ess_nodes = pd.read_csv(
        ROOT / "ess_recomputed" / "node_ess.csv"
    )
    ess_nodes = ess_nodes[ess_nodes["chain"] == chain]

    # Identify the node key in the parquet.
    node_col = next(
        (c for c in ("node_id", "node", "v") if c in nodes.columns),
        None,
    )
    if node_col is None:
        raise RuntimeError("Cannot identify node ID column")

    merged = ess_nodes.merge(
        nodes,
        left_on=["branching", "topology_id", "node_id"],
        right_on=["branching", "topology_id", node_col],
        how="left",
        validate="one_to_one",
        indicator="_merge_status",
        suffixes=("_ess", "_parquet"),
    )

    # ESS columns are populated on the left-hand side even when a node
    # has no matching parquet row.  Therefore an all-NaN row check is not
    # a valid join-integrity test; inspect pandas' merge indicator instead.
    unmatched = merged["_merge_status"] != "both"
    if unmatched.any():
        key_cols = ["branching", "topology_id", "node_id"]
        examples = merged.loc[unmatched, key_cols].head(10).to_dict("records")
        raise RuntimeError(
            f"{int(unmatched.sum())} ESS node rows failed to match the "
            f"{chain} node parquet; examples: {examples}"
        )

    require(len(ess_nodes) == EXPECTED_NODE_ROWS_PER_CHAIN,
            f"{chain}: expected {EXPECTED_NODE_ROWS_PER_CHAIN} ESS rows, "
            f"found {len(ess_nodes)}")
    require(len(merged) == EXPECTED_NODE_ROWS_PER_CHAIN,
            f"{chain}: merge produced {len(merged)} rows")
    require(merged[["branching", "topology_id", "node_id"]].drop_duplicates().shape[0]
            == EXPECTED_NODE_ROWS_PER_CHAIN,
            f"{chain}: duplicate ESS node keys")
    print(f"{chain}: matched {len(merged)} / {len(ess_nodes)} ESS node rows")
    merged = merged.drop(columns="_merge_status")

    constant = merged[merged["constant_trace"]].copy()
    require(len(constant) == EXPECTED_TOPOLOGIES_PER_CHAIN * 8,
            f"{chain}: expected 720 constant node rows, found {len(constant)}")
    for key, group in merged.groupby(["branching", "topology_id"]):
        require(len(group) == 36, f"{chain}: {key} has {len(group)} node rows")
        constant_ids = set(group.loc[group["constant_trace"], "node_id"].astype(int))
        require(constant_ids == EXPECTED_CONSTANT_NODE_IDS,
                f"{chain}: {key} constant node IDs {sorted(constant_ids)} "
                f"!= {sorted(EXPECTED_CONSTANT_NODE_IDS)}")

    print(f"\n{chain}:")
    print("constant node rows:", len(constant))
    print("constant node IDs by branching:")

    for branching, group in constant.groupby("branching"):
        ids = sorted(group["node_id"].unique().tolist())
        print(f"  branching={branching}: {ids}")

    role_cols = [c for c in merged.columns if "role" in c.lower()]
    require(role_cols, f"{chain}: no role column found in node parquet")
    terminal_role_cols = []
    for col in role_cols:
        values = merged[col].astype("string").str.lower()
        if values.str.contains("term", na=False).any():
            terminal_role_cols.append(col)
    require(terminal_role_cols,
            f"{chain}: no role column contains a terminal-role label")
    for col in terminal_role_cols:
        values = merged[col].astype("string").str.lower()
        terminal_mask = values.str.contains("term", na=False)
        constant_mask = merged["constant_trace"].astype(bool)
        require((terminal_mask == constant_mask).all(),
                f"{chain}: constant traces do not coincide exactly with "
                f"terminal-role nodes in {col}")

    print("Role-related columns:", role_cols)
    print("Terminal-role columns verified:", terminal_role_cols)

    for col in role_cols:
        print(f"\n{col} among constant nodes:")
        print(constant[col].value_counts(dropna=False).to_string())

    all_node_results.append(merged)

print("\n" + "=" * 72)
print("3. TRACE LINEAR-IDENTITY AUDIT")
print("=" * 72)

for chain in ("chain1", "chain2"):
    trace_dir = ROOT / f"ess_audit_{chain}" / "traces"

    max_decomp_error = 0.0
    max_gap_coord_error = 0.0
    max_gap_relay_error = 0.0
    max_coord_relay_relation_error = 0.0
    max_term_abs = 0.0

    exact_decomp = 0
    exact_gap_coord = 0
    exact_gap_relay = 0
    exact_term_zero = 0
    exact_coord_relay = 0
    count = 0

    for path in sorted(trace_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            gap = z["mismatches"].astype(float)
            coord = z["role_mismatches_coord"].astype(float)
            relay = z["role_mismatches_relay"].astype(float)
            term = z["role_mismatches_term"].astype(float)

            nc = int(z["n_coord_orig"])
            nr = int(z["n_relay_orig"])
            nt = int(z["n_term_orig"])
            n = nc + nr + nt

            if n <= 0 or nc <= 0 or nr <= 0 or nt < 0:
                raise RuntimeError(f"Invalid role counts in {path}: "
                                   f"n_coord={nc}, n_relay={nr}, n_term={nt}")

            reconstructed = (
                nc * coord + nr * relay + nt * term
            ) / n

            e1 = float(np.max(np.abs(gap - reconstructed)))

            # Under term == 0 and coord == (nr/nc) * relay, the
            # complete weighted decomposition reduces to these two
            # proportionality identities.  The old checks omitted the
            # contribution of the other nonzero role and were incorrect.
            e2 = float(np.max(np.abs(gap - (2 * nc / n) * coord)))
            e3 = float(np.max(np.abs(gap - (2 * nr / n) * relay)))

            # If coord and relay traces are proportional, this residual
            # should be zero.
            e4 = float(np.max(np.abs(
                coord - (nr / nc) * relay
            )))
            e5 = float(np.max(np.abs(term)))

            max_decomp_error = max(max_decomp_error, e1)
            max_gap_coord_error = max(max_gap_coord_error, e2)
            max_gap_relay_error = max(max_gap_relay_error, e3)
            max_coord_relay_relation_error = max(
                max_coord_relay_relation_error, e4
            )
            max_term_abs = max(max_term_abs, e5)

            exact_decomp += int(np.allclose(gap, reconstructed, atol=TOL, rtol=0))
            exact_gap_coord += int(np.allclose(
                gap, (2 * nc / n) * coord, atol=1e-12
            ))
            exact_gap_relay += int(np.allclose(
                gap, (2 * nr / n) * relay, atol=1e-12
            ))
            exact_term_zero += int(np.allclose(term, 0.0, atol=TOL, rtol=0))
            exact_coord_relay += int(np.allclose(
                coord, (nr / nc) * relay, atol=TOL, rtol=0
            ))
            count += 1

    print(f"\n{chain}:")
    print("topologies:", count)
    print("max decomposition error:", max_decomp_error)
    print("max gap-coordinate relation error:", max_gap_coord_error)
    print("max gap-relay relation error:", max_gap_relay_error)
    print("max coordinate-relay relation error:",
          max_coord_relay_relation_error)
    print("max absolute TERM trace:", max_term_abs)
    print("exact weighted decomposition:", exact_decomp, "/", count)
    print("exact TERM-zero identity:", exact_term_zero, "/", count)
    print("exact gap = (2*n_coord/n)*coord:", exact_gap_coord, "/", count)
    print("exact gap = (2*n_relay/n)*relay:", exact_gap_relay, "/", count)
    print("exact coord = (n_relay/n_coord)*relay:", exact_coord_relay, "/", count)

    require(count == EXPECTED_TOPOLOGIES_PER_CHAIN,
            f"{chain}: expected 90 topologies, checked {count}")
    require(exact_decomp == count,
            f"{chain}: weighted decomposition failed for {count-exact_decomp} topologies")
    require(exact_gap_coord == count,
            f"{chain}: Gap/COORD identity failed for {count-exact_gap_coord} topologies")
    require(exact_gap_relay == count,
            f"{chain}: Gap/RELAY identity failed for {count-exact_gap_relay} topologies")
    require(exact_coord_relay == count,
            f"{chain}: COORD/RELAY identity failed for {count-exact_coord_relay} topologies")
    require(exact_term_zero == count,
            f"{chain}: TERM-zero identity failed for {count-exact_term_zero} topologies")
    require(max_decomp_error <= TOL and max_gap_coord_error <= TOL
            and max_gap_relay_error <= TOL
            and max_coord_relay_relation_error <= TOL
            and max_term_abs <= TOL,
            f"{chain}: one or more trace identity residuals exceed {TOL}")

print("\nESS NODE IDENTITY AUDIT PASS")
