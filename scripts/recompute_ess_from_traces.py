from pathlib import Path
import numpy as np
import pandas as pd

from uavrec.metrics.gap import estimate_ess

ROOT = Path("data/phase_gap")

SCALAR_TRACES = {
    "gap": "mismatches",
    "partition": "partition_mismatches",
    "coord": "role_mismatches_coord",
    "relay": "role_mismatches_relay",
    "term": "role_mismatches_term",
}

topology_rows = []
node_rows = []

for chain in ("chain1", "chain2"):
    trace_dir = ROOT / f"ess_audit_{chain}" / "traces"
    files = sorted(trace_dir.glob("*.npz"))

    if len(files) != 90:
        raise RuntimeError(
            f"{chain}: expected 90 traces, found {len(files)}"
        )

    for path in files:
        with np.load(path, allow_pickle=False) as z:
            branching = int(z["branching"])
            topology_id = int(z["topology_id"])
            n_samples = int(z["n_samples"])
            burn_in = int(z["burn_in"])

            if n_samples != 50000 or burn_in != 10000:
                raise RuntimeError(
                    f"Unexpected MCMC settings in {path}"
                )

            # Scalar observables.
            for metric, key in SCALAR_TRACES.items():
                trace = np.asarray(z[key], dtype=float)

                if trace.shape != (50000,):
                    raise RuntimeError(
                        f"{path}: {key} has shape {trace.shape}"
                    )

                ess, status = estimate_ess(
                    trace, return_diagnostics=True
                )

                topology_rows.append({
                    "chain": chain,
                    "branching": branching,
                    "topology_id": topology_id,
                    "metric": metric,
                    "ess": ess,
                    "status": status["status"],
                    "constant_trace": status["constant_trace"],
                    "ips_no_positive_pairs":
                        status["ips_no_positive_pairs"],
                    "n_samples": n_samples,
                    "burn_in": burn_in,
                    "trace_mean": float(np.mean(trace)),
                    "trace_std": float(np.std(trace)),
                })

            # Node-level binary mismatch traces.
            node_trace = np.asarray(
                z["node_mismatch_trace"], dtype=float
            )

            if node_trace.shape != (50000, 36):
                raise RuntimeError(
                    f"{path}: unexpected node trace shape "
                    f"{node_trace.shape}"
                )

            for node_id in range(node_trace.shape[1]):
                trace = node_trace[:, node_id]
                ess, status = estimate_ess(
                    trace, return_diagnostics=True
                )

                node_rows.append({
                    "chain": chain,
                    "branching": branching,
                    "topology_id": topology_id,
                    "node_id": node_id,
                    "ess_node": ess,
                    "status": status["status"],
                    "constant_trace": status["constant_trace"],
                    "ips_no_positive_pairs":
                        status["ips_no_positive_pairs"],
                    "trace_mean": float(np.mean(trace)),
                    "trace_std": float(np.std(trace)),
                })

topology_df = pd.DataFrame(topology_rows)
node_df = pd.DataFrame(node_rows)

out_dir = ROOT / "ess_recomputed"
out_dir.mkdir(parents=True, exist_ok=True)

topology_path = out_dir / "topology_ess.csv"
node_path = out_dir / "node_ess.csv"
summary_path = out_dir / "ess_summary.csv"

topology_df.to_csv(topology_path, index=False)
node_df.to_csv(node_path, index=False)

# Scalar ESS summary.
summary_rows = []

for (chain, branching, metric), group in topology_df.groupby(
    ["chain", "branching", "metric"]
):
    values = group["ess"].to_numpy(dtype=float)
    valid = values[np.isfinite(values)]

    status_counts = group["status"].value_counts().to_dict()

    summary_rows.append({
        "chain": chain,
        "branching": branching,
        "metric": metric,
        "n_topologies": len(group),
        "n_valid": len(valid),
        "n_constant": int(group["constant_trace"].sum()),
        "n_ips_no_positive_pairs":
            int(group["ips_no_positive_pairs"].sum()),
        "n_invalid": int(len(group) - len(valid)
                         - group["constant_trace"].sum()),
        "ess_mean": float(np.mean(valid)) if len(valid) else np.nan,
        "ess_median": float(np.median(valid)) if len(valid) else np.nan,
        "ess_p10": float(np.quantile(valid, 0.10))
                   if len(valid) else np.nan,
        "ess_p90": float(np.quantile(valid, 0.90))
                   if len(valid) else np.nan,
        "status_counts": str(status_counts),
    })

# Node ESS summary.
for (chain, branching), group in node_df.groupby(
    ["chain", "branching"]
):
    values = group["ess_node"].to_numpy(dtype=float)
    valid = values[np.isfinite(values)]

    summary_rows.append({
        "chain": chain,
        "branching": branching,
        "metric": "node",
        "n_topologies": group["topology_id"].nunique(),
        "n_valid": len(valid),
        "n_constant": int(group["constant_trace"].sum()),
        "n_ips_no_positive_pairs":
            int(group["ips_no_positive_pairs"].sum()),
        "n_invalid": int(
            group["status"].isin([
                "invalid_integrated_autocorrelation_time",
                "invalid_autocovariance",
                "non_finite_trace",
                "insufficient_samples",
                "ips_no_positive_pairs",
            ]).sum()
        ),
        "ess_mean": float(np.mean(valid)) if len(valid) else np.nan,
        "ess_median": float(np.median(valid)) if len(valid) else np.nan,
        "ess_p10": float(np.quantile(valid, 0.10))
                   if len(valid) else np.nan,
        "ess_p90": float(np.quantile(valid, 0.90))
                   if len(valid) else np.nan,
        "status_counts": str(group["status"].value_counts().to_dict()),
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(summary_path, index=False)

print("=" * 72)
print("TRACE-BASED ESS RECOMPUTATION COMPLETE")
print("=" * 72)

print("\nTopology-level ESS:")
print(
    summary_df[summary_df["metric"] != "node"][
        [
            "chain", "branching", "metric",
            "n_valid", "n_constant", "n_invalid",
            "ess_median", "ess_p10", "ess_p90",
        ]
    ].to_string(index=False)
)

print("\nNode-level ESS:")
print(
    summary_df[summary_df["metric"] == "node"][
        [
            "chain", "branching",
            "n_valid", "n_constant", "n_invalid",
            "ess_median", "ess_p10", "ess_p90",
        ]
    ].to_string(index=False)
)

print("\nOutput files:")
print(topology_path)
print(node_path)
print(summary_path)

print("\nRow counts:")
print("topology:", len(topology_df), "(expected 900)")
print("nodes:", len(node_df), "(expected 6480)")

assert len(topology_df) == 2 * 90 * len(SCALAR_TRACES)
assert len(node_df) == 2 * 90 * 36

print("\nTRACE-BASED ESS AUDIT PASS")
