import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from uavrec.generator.params import param_grid
from uavrec.generator.topology import generate_batch
from uavrec.graph.cpdag import to_cpdag
from uavrec.mec.functional_identifiability import (
    analyze_functional_identifiability,
    role_system_a,
    role_system_b,
)


CONFIG = "configs/phase_gap_longchain.yaml"
OUTDIR = Path("data/exact_identifiability")
OUTDIR.mkdir(parents=True, exist_ok=True)


def topology_seed(p, base):
    # 与原 run_sweep._seed_for 完全一致
    return (
        base * 1_000_003
        + p.n_coord * 1009
        + p.branching * 101
        + p.depth * 11
        + int(p.backup) * 3
        + p.term_conc
    ) % (2 ** 32)


def combined_role(indeg, outdeg):
    return (
        role_system_a(indeg, outdeg),
        role_system_b(indeg, outdeg),
    )


def project_supports(result, n):
    node_a = {}
    node_b = {}

    for v in range(n):
        support = result["node_attribute_support"][v]
        node_a[v] = frozenset(x[0] for x in support)
        node_b[v] = frozenset(x[1] for x in support)

    pair_a = {}
    pair_b = {}

    for pair, support in result["pair_attribute_support"].items():
        pair_a[pair] = frozenset(
            left[0] == right[0]
            for left, right in support
        )
        pair_b[pair] = frozenset(
            left[1] == right[1]
            for left, right in support
        )

    return node_a, node_b, pair_a, pair_b


def summarize_support(node_support, pair_support):
    node_stable = sum(
        len(s) == 1 for s in node_support.values()
    )
    pair_stable = sum(
        len(s) == 1 for s in pair_support.values()
    )

    return {
        "stable_nodes": node_stable,
        "node_stability_rate": node_stable / len(node_support),
        "all_nodes_stable": node_stable == len(node_support),
        "stable_pairs": pair_stable,
        "pair_stability_rate": pair_stable / len(pair_support)
            if pair_support else 1.0,
        "partition_identifiable": pair_stable == len(pair_support),
    }


def main():
    with open(CONFIG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    expected_per_point = int(cfg["topology_limit"])
    rows = []
    node_rows = []

    print("=" * 76)
    print("UAV EXACT FUNCTIONAL IDENTIFIABILITY EXPERIMENT")
    print("=" * 76)
    print("Config:", CONFIG)
    print("Topologies per parameter point:", expected_per_point)
    print("Topology seed:", cfg["seed"])
    print("MCMC seed (not used for exact analysis):", cfg["mcmc_seed"])

    total_start = time.time()

    for p in param_grid(cfg):
        seed = topology_seed(p, cfg["seed"])
        rng = np.random.default_rng(seed)

        # 完全复用原生成器及原批次规模。
        adj_batch, ground_truth_roles = generate_batch(
            p, int(cfg["n_per_point"]), rng
        )

        if not 1 <= expected_per_point <= len(adj_batch):
            raise ValueError("Invalid topology_limit.")

        print("\n" + "-" * 76)
        print(
            f"branching={p.branching}, "
            f"n_nodes={p.n_nodes()}, "
            f"topology_seed={seed}"
        )

        for topology_id in range(expected_per_point):
            start = time.time()
            adj = adj_batch[topology_id]

            directed, undirected = to_cpdag(adj)
            directed = [(int(u), int(v)) for u, v in directed]
            undirected = [(int(u), int(v)) for u, v in undirected]

            n = int(adj.shape[0])

            result = analyze_functional_identifiability(
                n,
                directed,
                undirected,
                combined_role,
            )

            node_a, node_b, pair_a, pair_b = project_supports(
                result, n
            )

            summary_a = summarize_support(node_a, pair_a)
            summary_b = summarize_support(node_b, pair_b)

            # 验证原始生成 DAG 的角色确实属于精确支持。
            indeg = adj.sum(axis=0).astype(int)
            outdeg = adj.sum(axis=1).astype(int)

            original_a = [
                role_system_a(int(indeg[v]), int(outdeg[v]))
                for v in range(n)
            ]
            original_b = [
                role_system_b(int(indeg[v]), int(outdeg[v]))
                for v in range(n)
            ]

            original_in_support = all(
                original_a[v] in node_a[v]
                and original_b[v] in node_b[v]
                for v in range(n)
            )

            if not original_in_support:
                raise AssertionError(
                    "Original DAG role vector absent from MEC support: "
                    f"branching={p.branching}, topology={topology_id}"
                )

            # 结构统计
            # component_of 是 node -> component_id 映射，
            # 按 component_id 统计组件大小。
            component_counts = defaultdict(int)
            for cid in result["component_of"].values():
                component_counts[cid] += 1

            sizes = sorted(component_counts.values(), reverse=True)
            nontrivial = [s for s in sizes if s > 1]

            elapsed = time.time() - start

            row = {
                "branching": p.branching,
                "topology_id": topology_id,
                "n_nodes": n,
                "n_directed": len(directed),
                "n_undirected": len(undirected),
                "n_chain_components": len(sizes),
                "n_nontrivial_components": len(nontrivial),
                "max_component_size": max(sizes, default=0),
                "max_nontrivial_component_size": max(
                    nontrivial, default=0
                ),
                "original_dag_in_exact_support": original_in_support,
                "runtime_seconds": elapsed,
            }

            for prefix, summary in (
                ("A", summary_a),
                ("B", summary_b),
            ):
                for key, value in summary.items():
                    row[f"{prefix}_{key}"] = value

            row["A_B_node_identifiability_disagree"] = (
                summary_a["all_nodes_stable"]
                != summary_b["all_nodes_stable"]
            )
            row["A_B_partition_identifiability_disagree"] = (
                summary_a["partition_identifiable"]
                != summary_b["partition_identifiable"]
            )

            rows.append(row)

            # 节点级精确结果，供后续机制分析。
            for v in range(n):
                node_rows.append({
                    "branching": p.branching,
                    "topology_id": topology_id,
                    "node_id": v,
                    "cpdag_a": int(result["node_direction_support"][v]
                                    and 0 or 0),
                    "x_support": json.dumps(
                        sorted(result["node_direction_support"][v])
                    ),
                    "A_attribute_support": json.dumps(
                        sorted(node_a[v])
                    ),
                    "B_attribute_support": json.dumps(
                        sorted(node_b[v])
                    ),
                    "A_node_identifiable": len(node_a[v]) == 1,
                    "B_node_identifiable": len(node_b[v]) == 1,
                    "original_A_role": original_a[v],
                    "original_B_role": original_b[v],
                    "original_ground_truth_role": int(
                        ground_truth_roles[v]
                    ),
                })

            print(
                f"  topology {topology_id + 1:02d}/"
                f"{expected_per_point}: "
                f"edges={len(directed) + len(undirected)}, "
                f"max_component={max(sizes, default=0)}, "
                f"A(node/partition)="
                f"{summary_a['all_nodes_stable']}/"
                f"{summary_a['partition_identifiable']}, "
                f"B(node/partition)="
                f"{summary_b['all_nodes_stable']}/"
                f"{summary_b['partition_identifiable']}, "
                f"time={elapsed:.2f}s"
            )

    df = pd.DataFrame(rows)
    node_df = pd.DataFrame(node_rows)

    detail_path = OUTDIR / "uav_exact_identifiability_topologies.csv"
    node_path = OUTDIR / "uav_exact_identifiability_nodes.csv"
    summary_path = OUTDIR / "uav_exact_identifiability_summary.csv"

    df.to_csv(detail_path, index=False)
    node_df.to_csv(node_path, index=False)

    # 按 branching 汇总：拓扑比例，而不是节点或节点对比例。
    summary = (
        df.groupby("branching")
        .agg(
            n_topologies=("topology_id", "count"),
            A_all_nodes_stable_rate=("A_all_nodes_stable", "mean"),
            A_partition_identifiable_rate=(
                "A_partition_identifiable", "mean"
            ),
            B_all_nodes_stable_rate=("B_all_nodes_stable", "mean"),
            B_partition_identifiable_rate=(
                "B_partition_identifiable", "mean"
            ),
            A_B_node_disagreement_rate=(
                "A_B_node_identifiability_disagree", "mean"
            ),
            A_B_partition_disagreement_rate=(
                "A_B_partition_identifiability_disagree", "mean"
            ),
            mean_A_node_stability=("A_node_stability_rate", "mean"),
            mean_B_node_stability=("B_node_stability_rate", "mean"),
            mean_A_pair_stability=("A_pair_stability_rate", "mean"),
            mean_B_pair_stability=("B_pair_stability_rate", "mean"),
            mean_max_component_size=("max_component_size", "mean"),
            mean_runtime_seconds=("runtime_seconds", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 76)
    print("EXACT IDENTIFIABILITY SUMMARY")
    print("=" * 76)
    print(summary.to_string(index=False))

    print("\nTotal topologies:", len(df))
    print("All original DAGs contained in exact supports:",
          bool(df["original_dag_in_exact_support"].all()))
    print("Total runtime:", round(time.time() - total_start, 2), "seconds")

    print("\nSaved:")
    print(detail_path)
    print(node_path)
    print(summary_path)

    assert len(df) == 90, (
        f"Expected 90 topologies, got {len(df)}"
    )
    assert df["original_dag_in_exact_support"].all()

    print("\nPASS: UAV exact identifiability experiment completed.")


if __name__ == "__main__":
    main()
