"""Read-only verification of recomputed ESS tables against source NPZ traces.

This script never writes or modifies files. Run from the project root:
    python scripts/audit_ess_recomputation.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from uavrec.metrics.gap import estimate_ess

ROOT = Path("data/phase_gap")
OUT = ROOT / "ess_recomputed"
SCALAR_TRACES = {
    "gap": "mismatches",
    "partition": "partition_mismatches",
    "coord": "role_mismatches_coord",
    "relay": "role_mismatches_relay",
    "term": "role_mismatches_term",
}
FLOAT_TOL = 1e-10


def same_float(a, b):
    return bool(np.isclose(float(a), float(b), rtol=FLOAT_TOL,
                           atol=FLOAT_TOL, equal_nan=True))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    saved_top = pd.read_csv(OUT / "topology_ess.csv")
    saved_node = pd.read_csv(OUT / "node_ess.csv")
    saved_summary = pd.read_csv(OUT / "ess_summary.csv")

    top_rows, node_rows = [], []
    seen = set()

    for chain in ("chain1", "chain2"):
        trace_dir = ROOT / f"ess_audit_{chain}" / "traces"
        files = sorted(trace_dir.glob("*.npz"))
        require(len(files) == 90,
                f"{chain}: expected 90 NPZ files, found {len(files)}")

        for path in files:
            with np.load(path, allow_pickle=False) as z:
                branching = int(z["branching"])
                topology_id = int(z["topology_id"])
                key = (chain, branching, topology_id)
                require(key not in seen, f"duplicate topology key: {key}")
                seen.add(key)

                require(int(z["n_samples"]) == 50000,
                        f"{path}: n_samples is not 50000")
                require(int(z["burn_in"]) == 10000,
                        f"{path}: burn_in is not 10000")

                for metric, trace_key in SCALAR_TRACES.items():
                    x = np.asarray(z[trace_key], dtype=float)
                    require(x.shape == (50000,),
                            f"{path}: {trace_key} shape {x.shape}")
                    require(np.all(np.isfinite(x)),
                            f"{path}: non-finite values in {trace_key}")
                    ess, status = estimate_ess(x, return_diagnostics=True)
                    top_rows.append({
                        "chain": chain, "branching": branching,
                        "topology_id": topology_id, "metric": metric,
                        "ess": ess, "status": status["status"],
                        "constant_trace": status["constant_trace"],
                        "ips_no_positive_pairs":
                            status["ips_no_positive_pairs"],
                        "n_samples": len(x), "burn_in": 10000,
                    })

                xnodes = np.asarray(z["node_mismatch_trace"], dtype=float)
                require(xnodes.shape == (50000, 36),
                        f"{path}: node trace shape {xnodes.shape}")
                require(np.all(np.isfinite(xnodes)),
                        f"{path}: non-finite node trace values")
                require(np.all((xnodes == 0) | (xnodes == 1)),
                        f"{path}: node mismatch trace is not binary")

                for node_id in range(36):
                    ess, status = estimate_ess(
                        xnodes[:, node_id], return_diagnostics=True)
                    node_rows.append({
                        "chain": chain, "branching": branching,
                        "topology_id": topology_id, "node_id": node_id,
                        "ess_node": ess, "status": status["status"],
                        "constant_trace": status["constant_trace"],
                        "ips_no_positive_pairs":
                            status["ips_no_positive_pairs"],
                    })

    top = pd.DataFrame(top_rows)
    node = pd.DataFrame(node_rows)
    require(len(top) == 900, f"topology rows: {len(top)} != 900")
    require(len(node) == 6480, f"node rows: {len(node)} != 6480")

    def compare_rows(actual, saved, keys, fields, label):
        merged = actual.merge(saved, on=keys, how="outer",
                              suffixes=("_new", "_saved"),
                              indicator=True)
        require((merged["_merge"] == "both").all(),
                f"{label}: row-key mismatch")
        for field in fields:
            left, right = merged[f"{field}_new"], merged[f"{field}_saved"]
            if field in ("ess", "ess_node"):
                ok = [same_float(a, b) for a, b in zip(left, right)]
                require(all(ok), f"{label}: {field} mismatch")
            else:
                require((left.fillna("<NA>").astype(str) ==
                         right.fillna("<NA>").astype(str)).all(),
                        f"{label}: {field} mismatch")

    compare_rows(
        top, saved_top,
        ["chain", "branching", "topology_id", "metric"],
        ["ess", "status", "constant_trace", "ips_no_positive_pairs",
         "n_samples", "burn_in"],
        "topology ESS",
    )
    compare_rows(
        node, saved_node,
        ["chain", "branching", "topology_id", "node_id"],
        ["ess_node", "status", "constant_trace",
         "ips_no_positive_pairs"],
        "node ESS",
    )

    # Rebuild the reported summary statistics from the verified ESS rows.
    summary_rows = []
    for (chain, branching, metric), group in top.groupby(
            ["chain", "branching", "metric"]):
        vals = group["ess"].to_numpy(dtype=float)
        valid = vals[np.isfinite(vals)]
        summary_rows.append({
            "chain": chain, "branching": branching, "metric": metric,
            "n_topologies": len(group), "n_valid": len(valid),
            "n_constant": int(group["constant_trace"].sum()),
            "n_ips_no_positive_pairs":
                int(group["ips_no_positive_pairs"].sum()),
            "n_invalid": int(len(group) - len(valid)
                             - group["constant_trace"].sum()),
            "ess_mean": np.mean(valid) if len(valid) else np.nan,
            "ess_median": np.median(valid) if len(valid) else np.nan,
            "ess_p10": np.quantile(valid, .10) if len(valid) else np.nan,
            "ess_p90": np.quantile(valid, .90) if len(valid) else np.nan,
        })

    for (chain, branching), group in node.groupby(["chain", "branching"]):
        vals = group["ess_node"].to_numpy(dtype=float)
        valid = vals[np.isfinite(vals)]
        invalid_statuses = {
            "invalid_integrated_autocorrelation_time",
            "invalid_autocovariance", "non_finite_trace",
            "insufficient_samples", "ips_no_positive_pairs",
        }
        summary_rows.append({
            "chain": chain, "branching": branching, "metric": "node",
            "n_topologies": group["topology_id"].nunique(),
            "n_valid": len(valid),
            "n_constant": int(group["constant_trace"].sum()),
            "n_ips_no_positive_pairs":
                int(group["ips_no_positive_pairs"].sum()),
            "n_invalid": int(group["status"].isin(
                invalid_statuses).sum()),
            "ess_mean": np.mean(valid) if len(valid) else np.nan,
            "ess_median": np.median(valid) if len(valid) else np.nan,
            "ess_p10": np.quantile(valid, .10) if len(valid) else np.nan,
            "ess_p90": np.quantile(valid, .90) if len(valid) else np.nan,
        })

    rebuilt = pd.DataFrame(summary_rows)
    merged = rebuilt.merge(
        saved_summary, on=["chain", "branching", "metric"],
        how="outer", suffixes=("_new", "_saved"), indicator=True)
    require((merged["_merge"] == "both").all(),
            "summary row-key mismatch")

    count_fields = ["n_topologies", "n_valid", "n_constant",
                    "n_ips_no_positive_pairs", "n_invalid"]
    float_fields = ["ess_mean", "ess_median", "ess_p10", "ess_p90"]
    for field in count_fields:
        require((merged[f"{field}_new"] ==
                 merged[f"{field}_saved"]).all(),
                f"summary {field} mismatch")
    for field in float_fields:
        require(all(same_float(a, b) for a, b in zip(
            merged[f"{field}_new"], merged[f"{field}_saved"])),
            f"summary {field} mismatch")

    print("READ-ONLY ESS RECOMPUTATION AUDIT PASS")
    print(f"NPZ files: {len(seen)}")
    print(f"Topology ESS rows checked: {len(top)}")
    print(f"Node ESS rows checked: {len(node)}")
    print("All source traces finite; node traces binary.")
    print("Saved per-trace ESS values and summary quantiles match.")


if __content__ == "__main__":
    main()
