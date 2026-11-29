import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data")
EXACT = ROOT / "exact_identifiability"
PHASE = ROOT / "phase_gap"
OUT = EXACT / "mcmc_exact_alignment"
OUT.mkdir(parents=True, exist_ok=True)

CHAINS = {
    "chain1": {
        "nodes": PHASE / "mcmc_longchain_chain1_nodes.parquet",
        "detail": PHASE / "mcmc_longchain_chain1_detail.parquet",
    },
    "rep2": {
        "nodes": PHASE / "mcmc_longchain_rep2_nodes.parquet",
        "detail": PHASE / "mcmc_longchain_rep2_detail.parquet",
    },
}

KEY = ["branching", "topology_id", "node_id"]
ROLE_NAMES = ["COORD", "RELAY", "TERM"]


def parse_list(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    if pd.isna(value):
        return []
    s = str(value)
    try:
        return json.loads(s)
    except Exception:
        try:
            return ast.literal_eval(s)
        except Exception:
            return []


def role_a(indeg, outdeg):
    if indeg == 0 and outdeg >= 1:
        return "COORD"
    if outdeg == 0 and indeg >= 1:
        return "TERM"
    if indeg >= 2:
        return "TERM"
    return "RELAY"


def role_b(indeg, outdeg):
    if indeg == 0 and outdeg >= 1:
        return "COORD"
    if outdeg == 0 and indeg >= 1:
        return "TERM"
    return "RELAY"


def get_x_distribution(row):
    """Return {x: probability}, using explicit x_prob columns."""
    result = {}
    for col in row.index:
        if col.startswith("x_prob_"):
            try:
                x = int(col.rsplit("_", 1)[1])
                p = pd.to_numeric(row[col], errors="coerce")
                if pd.notna(p):
                    result[x] = float(p)
            except Exception:
                pass

    # Fallback for older schemas.
    if not result:
        counts = parse_list(row.get("x_counts", []))
        n = float(row.get("mcmc_n_samples", 0))
        if n > 0:
            result = {i: float(c) / n for i, c in enumerate(counts)}

    return result


def normalize_dist(dist):
    dist = {int(k): max(0.0, float(v)) for k, v in dist.items()}
    total = sum(dist.values())
    if total > 0:
        return {k: v / total for k, v in dist.items()}
    return dist


def tv_distance(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def entropy_bits(p):
    vals = [v for v in p.values() if v > 0]
    return -sum(v * np.log2(v) for v in vals)


def attribute_probabilities(row, dist):
    """Compute A/B role probabilities from sampled x values."""
    # cpdag_a exists in both exact CSV and MCMC parquet;
    # pandas adds suffixes during merge.
    # Use the complete CPDAG degree tuple from the MCMC table.
    # Do not mix it with the differently defined exact-export field.
    a = int(row["cpdag_a_mcmc"])
    b = int(row["cpdag_b"])
    k = int(row["cpdag_k"])

    pa = {r: 0.0 for r in ROLE_NAMES}
    pb = {r: 0.0 for r in ROLE_NAMES}

    for x, prob in dist.items():
        indeg = a + k - x
        outdeg = b + x
        pa[role_a(indeg, outdeg)] += prob
        pb[role_b(indeg, outdeg)] += prob

    return pa, pb


def main():
    exact_path = EXACT / "uav_exact_identifiability_nodes.csv"
    exact = pd.read_csv(exact_path)

    for col in ["x_support", "A_attribute_support", "B_attribute_support"]:
        exact[col + "_parsed"] = exact[col].map(parse_list)

    exact["A_node_identifiable"] = exact["A_node_identifiable"].astype(bool)
    exact["B_node_identifiable"] = exact["B_node_identifiable"].astype(bool)

    chain_frames = {}
    node_outputs = []

    for chain, paths in CHAINS.items():
        mcmc = pd.read_parquet(paths["nodes"])
        merged = exact.merge(mcmc, on=KEY, how="outer",
                             suffixes=("_exact", "_mcmc"),
                             indicator=True)

        if not (merged["_merge"] == "both").all():
            print(f"WARNING: {chain}: nonmatching node keys")
            print(merged["_merge"].value_counts().to_dict())

        rows = []
        for _, row in merged.iterrows():
            if row["_merge"] != "both":
                continue

            exact_support = set(int(x) for x in row["x_support_parsed"])
            dist = normalize_dist(get_x_distribution(row))
            sampled_support = {x for x, p in dist.items() if p > 0}

            # Probability mass assigned to exact-feasible and infeasible states.
            feasible_mass = sum(dist.get(x, 0.0) for x in exact_support)
            infeasible_mass = sum(
                p for x, p in dist.items() if x not in exact_support
            )
            missed = sorted(exact_support - sampled_support)

            pa, pb = attribute_probabilities(row, dist)
            A_support = set(row["A_attribute_support_parsed"])
            B_support = set(row["B_attribute_support_parsed"])

            A_positive = {r for r, p in pa.items() if p > 0}
            B_positive = {r for r, p in pb.items() if p > 0}

            record = {
                "chain": chain,
                **{k: row[k] for k in KEY},
                "exact_x_support": json.dumps(sorted(exact_support)),
                "mcmc_x_support": json.dumps(sorted(sampled_support)),
                "n_exact_x_states": len(exact_support),
                "n_sampled_x_states": len(sampled_support),
                "n_missed_exact_states": len(missed),
                "missed_exact_states": json.dumps(missed),
                "exact_support_covered": len(missed) == 0,
                "feasible_state_probability_mass": feasible_mass,
                "infeasible_state_probability_mass": infeasible_mass,
                "A_exact_identifiable": bool(row["A_node_identifiable"]),
                "B_exact_identifiable": bool(row["B_node_identifiable"]),
                "A_exact_attribute_support": json.dumps(sorted(A_support)),
                "B_exact_attribute_support": json.dumps(sorted(B_support)),
                "A_mcmc_positive_roles": json.dumps(sorted(A_positive)),
                "B_mcmc_positive_roles": json.dumps(sorted(B_positive)),
                "A_attribute_support_match": A_positive == A_support,
                "B_attribute_support_match": B_positive == B_support,
                "A_mcmc_role_entropy_bits": entropy_bits(pa),
                "B_mcmc_role_entropy_bits": entropy_bits(pb),
                "q_node": row.get("q_node", np.nan),
                "transition_mismatch_prob": row.get(
                    "transition_mismatch_prob", np.nan
                ),
                "ess_node": row.get("ess_node", np.nan),
                "x_mean": row.get("x_mean", np.nan),
                "mcmc_n_samples": row.get("mcmc_n_samples", np.nan),
            }

            for x in sorted(exact_support | sampled_support):
                record[f"x_prob_{x}"] = dist.get(x, 0.0)

            for r in ROLE_NAMES:
                record[f"A_prob_{r}"] = pa[r]
                record[f"B_prob_{r}"] = pb[r]

            rows.append(record)

        frame = pd.DataFrame(rows)
        chain_frames[chain] = frame
        node_outputs.append(frame)

        frame.to_csv(OUT / f"{chain}_node_alignment.csv", index=False)

    # Combined node-level data.
    combined = pd.concat(node_outputs, ignore_index=True)
    combined.to_csv(OUT / "all_chains_node_alignment.csv", index=False)

    # Per-chain summaries by branching.
    summary_rows = []
    for (chain, branching), g in combined.groupby(["chain", "branching"]):
        summary_rows.append({
            "chain": chain,
            "branching": branching,
            "n_nodes": len(g),
            "exact_support_coverage_rate": g["exact_support_covered"].mean(),
            "mean_feasible_probability_mass":
                g["feasible_state_probability_mass"].mean(),
            "mean_infeasible_probability_mass":
                g["infeasible_state_probability_mass"].mean(),
            "mean_missed_exact_states": g["n_missed_exact_states"].mean(),
            "A_attribute_support_match_rate":
                g["A_attribute_support_match"].mean(),
            "B_attribute_support_match_rate":
                g["B_attribute_support_match"].mean(),
            "mean_q_node": g["q_node"].mean(),
            "mean_transition_mismatch_prob":
                g["transition_mismatch_prob"].mean(),
            "mean_node_ess": g["ess_node"].mean(),
            "node_ess_p10": g["ess_node"].quantile(0.10),
            "mean_A_role_entropy_bits":
                g["A_mcmc_role_entropy_bits"].mean(),
            "mean_B_role_entropy_bits":
                g["B_mcmc_role_entropy_bits"].mean(),
        })

    pd.DataFrame(summary_rows).to_csv(
        OUT / "node_alignment_summary.csv", index=False
    )

    # Two-chain node-level comparison.
    c1 = chain_frames["chain1"].copy()
    c2 = chain_frames["rep2"].copy()
    compare = c1.merge(c2, on=KEY, suffixes=("_chain1", "_rep2"),
                       validate="one_to_one")

    tv_values = []
    prob_columns = sorted({
        c for c in compare.columns
        if c.startswith("x_prob_") and c.endswith("_chain1")
    })

    for _, row in compare.iterrows():
        p, q = {}, {}
        for col in prob_columns:
            suffix = col[:-len("_chain1")]
            x = int(suffix.rsplit("_", 1)[1])
            p[x] = float(row[col]) if pd.notna(row[col]) else 0.0
            qcol = suffix + "_rep2"
            q[x] = float(row[qcol]) if qcol in compare.columns and pd.notna(row[qcol]) else 0.0
        tv_values.append(tv_distance(p, q))

    compare["x_distribution_TV_distance"] = tv_values
    compare["abs_q_node_difference"] = (
        compare["q_node_chain1"] - compare["q_node_rep2"]
    ).abs()
    compare["abs_ess_difference"] = (
        compare["ess_node_chain1"] - compare["ess_node_rep2"]
    ).abs()
    compare["abs_x_mean_difference"] = (
        compare["x_mean_chain1"] - compare["x_mean_rep2"]
    ).abs()

    compare.to_csv(OUT / "two_chain_node_comparison.csv", index=False)

    chain_summary = compare.groupby("branching").agg(
        n_nodes=("node_id", "size"),
        mean_x_TV=("x_distribution_TV_distance", "mean"),
        median_x_TV=("x_distribution_TV_distance", "median"),
        p90_x_TV=("x_distribution_TV_distance",
                  lambda s: s.quantile(0.90)),
        mean_abs_q_difference=("abs_q_node_difference", "mean"),
        mean_abs_ess_difference=("abs_ess_difference", "mean"),
        mean_abs_x_mean_difference=("abs_x_mean_difference", "mean"),
        chain1_mean_ess=("ess_node_chain1", "mean"),
        chain2_mean_ess=("ess_node_rep2", "mean"),
        chain1_support_coverage=("exact_support_covered_chain1", "mean"),
        chain2_support_coverage=("exact_support_covered_rep2", "mean"),
    ).reset_index()

    chain_summary.to_csv(
        OUT / "two_chain_comparison_summary.csv", index=False
    )

    # Topology-level gap comparison between independent chains.
    d1 = pd.read_parquet(CHAINS["chain1"]["detail"])
    d2 = pd.read_parquet(CHAINS["rep2"]["detail"])

    d = d1.merge(
        d2, on=["branching", "topology_id"],
        suffixes=("_chain1", "_rep2"),
        validate="one_to_one"
    )

    d["gap_difference"] = d["gap_chain1"] - d["gap_rep2"]
    d["abs_gap_difference"] = d["gap_difference"].abs()
    d["ess_ratio_chain1_over_rep2"] = (
        d["ess_chain1"] / d["ess_rep2"].replace(0, np.nan)
    )

    d.to_csv(OUT / "two_chain_topology_gap_comparison.csv", index=False)

    gap_summary = d.groupby("branching").agg(
        n_topologies=("topology_id", "size"),
        chain1_gap_mean=("gap_chain1", "mean"),
        chain2_gap_mean=("gap_rep2", "mean"),
        mean_paired_gap_difference=("gap_difference", "mean"),
        mean_absolute_gap_difference=("abs_gap_difference", "mean"),
        max_absolute_gap_difference=("abs_gap_difference", "max"),
        chain1_mean_ess=("ess_chain1", "mean"),
        chain2_mean_ess=("ess_rep2", "mean"),
        mean_ess_ratio=("ess_ratio_chain1_over_rep2", "mean"),
    ).reset_index()

    gap_summary.to_csv(
        OUT / "two_chain_gap_summary.csv", index=False
    )

    print("\n" + "=" * 78)
    print("EXACT MEC / MCMC ALIGNMENT COMPLETE")
    print("=" * 78)
    print("\n[1] Node alignment by chain and branching")
    print(pd.DataFrame(summary_rows).round(5).to_string(index=False))

    print("\n[2] Two-chain node comparison")
    print(chain_summary.round(5).to_string(index=False))

    print("\n[3] Two-chain topology-level gap comparison")
    print(gap_summary.round(6).to_string(index=False))

    print("\nOutput directory:", OUT)
    print("\nImportant interpretation:")
    print("- Exact support is a possibility set, not a probability distribution.")
    print("- Missing an exact-feasible state in finite MCMC is not a support contradiction.")
    print("- Positive MCMC mass outside exact support is a serious consistency warning.")
    print("- Aggregate node ESS is not a substitute for chain-level R-hat/MCSE.")
    print("- This script does not claim convergence from two aggregate output files.")


if __name__ == "__main__":
    main()
