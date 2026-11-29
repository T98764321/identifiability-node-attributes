#!/usr/bin/env python3
"""Search generated UAV topologies for exact partition-identifiability controls.

Run from the UAVsRecognizability project root:
  python /mnt/data/search_uav_partition_positive_controls.py \
      --seed-start 20261129 --seed-count 50

The script reuses the project's generator, CPDAG conversion and exact MEC
identifiability routine. It does NOT use MCMC or approximate support.

Target (strong positive control): a non-singleton MEC (at least one CPDAG
undirected edge), an identifiable unlabeled functional partition, and at
least one non-identifiable node attribute.
"""
from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

# === PROJECT PATH BOOTSTRAP ===
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for candidate in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if candidate.is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
# === END PROJECT PATH BOOTSTRAP ===

from uavrec.generator.params import param_grid
from uavrec.generator.topology import generate_batch
from uavrec.graph.cpdag import to_cpdag
from uavrec.mec.functional_identifiability import analyze_functional_identifiability
from uavrec.mec.functional_identifiability import role_system_a, role_system_b


def get_field(obj: Any, *names: str, default=None):
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def call_exact(n: int, directed, undirected, role_fn):
    """Call the established exact support routine and normalize key outputs."""
    result = analyze_functional_identifiability(
        n, directed, undirected, role_fn
    )
    node_support = get_field(
        result, "node_attribute_support", "node_support", default=None
    )
    pair_support = get_field(
        result, "pair_attribute_support", "pair_support", default=None
    )
    partition_identifiable = get_field(
        result, "partition_identifiable", "unlabeled_partition_identifiable",
        default=None,
    )
    if partition_identifiable is None:
        raise RuntimeError(
            "Exact analyzer result has no partition-identifiability field. "
            f"Returned type={type(result).__name__}; keys/attrs="
            f"{list(result.keys()) if isinstance(result, dict) else dir(result)}"
        )
    if node_support is None:
        raise RuntimeError(
            "Exact analyzer result has no node_attribute_support field; "
            "cannot determine whether any node attribute is unstable."
        )

    # Supports are expected as a mapping node -> set/list of role labels.
    if isinstance(node_support, dict):
        node_items = sorted(node_support.items(), key=lambda kv: int(kv[0]))
    else:
        node_items = list(enumerate(node_support))
    unstable_nodes = []
    stable_nodes = 0
    normalized_node_support = {}
    for v, support in node_items:
        vals = sorted(map(str, support))
        normalized_node_support[str(int(v))] = vals
        if len(vals) == 1:
            stable_nodes += 1
        else:
            unstable_nodes.append(int(v))

    # Exact co-membership support projected from joint role-pair supports.
    stable_pair_count = 0
    unstable_pair_count = 0
    pair_count = 0
    unstable_pairs = []
    component_of = get_field(result, "component_of", default={}) or {}
    component_sizes = {}
    for cid in component_of.values():
        component_sizes[cid] = component_sizes.get(cid, 0) + 1

    # Per-component statistics: count every internal pair, not only unstable ones.
    component_pair_stats = {
        cid: {
            "component_id": cid,
            "component_size": int(size),
            "pair_count": 0,
            "unstable_pair_count": 0,
        }
        for cid, size in component_sizes.items()
    }

    total_same_component_pairs = sum(
        size * (size - 1) // 2 for size in component_sizes.values()
    )
    total_cross_component_pairs = (
        n * (n - 1) // 2 - total_same_component_pairs
    )

    if pair_support is not None:
        pair_items = (
            pair_support.items()
            if isinstance(pair_support, dict)
            else enumerate(pair_support)
        )
        for pair, support in pair_items:
            co_membership_values = {
                bool(left == right)
                for left, right in support
            }
            if not co_membership_values:
                raise RuntimeError(f"Empty pair support for pair {pair!r}")

            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise RuntimeError(
                    f"Unexpected pair key format: {pair!r}"
                )
            u, v = map(int, pair)

            cu = component_of.get(u, component_of.get(str(u)))
            cv = component_of.get(v, component_of.get(str(v)))

            if cu is None or cv is None:
                raise RuntimeError(
                    f"Missing component assignment for pair {(u, v)}: "
                    f"{cu=}, {cv=}"
                )

            pair_count += 1
            if cu == cv:
                component_pair_stats[cu]["pair_count"] += 1

            if len(co_membership_values) == 1:
                stable_pair_count += 1
            else:
                unstable_pair_count += 1

                if cu == cv:
                    component_pair_stats[cu]["unstable_pair_count"] += 1

                unstable_pairs.append({
                    "u": u,
                    "v": v,
                    "attribute_pairs": sorted(
                        [list(map(str, item)) for item in support]
                    ),
                    "same_block_values": sorted(co_membership_values),
                    "component_u": cu,
                    "component_v": cv,
                    "same_component": bool(cu == cv),
                })

    if pair_support is not None and stable_pair_count + unstable_pair_count != pair_count:
        raise RuntimeError("Pair stability counts do not sum to pair_count")

    unstable_same_component_pairs = sum(
        x["same_component"] is True for x in unstable_pairs
    )
    unstable_cross_component_pairs = sum(
        x["same_component"] is False for x in unstable_pairs
    )

    # Independently cross-check analyzer partition identifiability
    # against the projection of exact pair-attribute supports.
    if pair_support is not None:
        independently_identifiable = (
            pair_count > 0 and unstable_pair_count == 0
        )
        if independently_identifiable != bool(partition_identifiable):
            raise RuntimeError(
                "Partition identifiability mismatch: "
                f"analyzer={partition_identifiable}, "
                f"pair_projection={independently_identifiable}, "
                f"stable_pairs={stable_pair_count}, "
                f"unstable_pairs={unstable_pair_count}, "
                f"pair_count={pair_count}"
            )

    # Pair supports are retained in the full JSON for independent inspection.
    normalized_pair_support = None
    if pair_support is not None:
        if isinstance(pair_support, dict):
            normalized_pair_support = {
                str(k): sorted(map(str, v)) for k, v in pair_support.items()
            }
        else:
            normalized_pair_support = [sorted(map(str, x)) for x in pair_support]

    return {
        "partition_identifiable": bool(partition_identifiable),
        "all_node_attributes_identifiable": len(unstable_nodes) == 0,
        "stable_node_count": int(stable_nodes),
        "unstable_nodes": unstable_nodes,
        "pair_count": int(pair_count),
        "stable_pair_count": int(stable_pair_count),
        "unstable_pair_count": int(unstable_pair_count),
        "unstable_pairs": unstable_pairs,
        "component_pair_summary": [
            {
                **item,
                "unstable_pair_ratio": (
                    item["unstable_pair_count"] / item["pair_count"]
                    if item["pair_count"] else None
                ),
            }
            for item in component_pair_stats.values()
        ],
        "total_same_component_pairs": int(total_same_component_pairs),
        "total_cross_component_pairs": int(total_cross_component_pairs),
        "unstable_same_component_pairs": int(unstable_same_component_pairs),
        "unstable_cross_component_pairs": int(unstable_cross_component_pairs),
        "same_component_unstable_ratio": (
            float(unstable_same_component_pairs / total_same_component_pairs)
            if total_same_component_pairs else None
        ),
        "cross_component_unstable_ratio": (
            float(unstable_cross_component_pairs / total_cross_component_pairs)
            if total_cross_component_pairs else None
        ),
        "unstable_pair_ratio": (
            float(unstable_pair_count / pair_count)
            if pair_count else None
        ),
        "node_attribute_support": normalized_node_support,
        "pair_attribute_support": normalized_pair_support,
        "raw_result_type": type(result).__name__,
    }


def seed_for(p, seed_base: int) -> int:
    # Same deterministic seed convention used by run_uav_exact_identifiability.py.
    return int((
        seed_base * 1_000_003
        + p.n_coord * 1009
        + p.branching * 101
        + p.depth * 11
        + int(p.backup) * 3
        + p.term_conc
    ) % 2**32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase_gap_longchain.yaml")
    ap.add_argument("--outdir", default="data/uav_partition_positive_search")
    ap.add_argument("--seed-start", type=int, default=None,
                    help="Defaults to seed in the YAML config.")
    ap.add_argument("--seed-count", type=int, default=50)
    ap.add_argument("--max-hits", type=int, default=0,
                    help="Stop after this many qualifying topologies; 0 scans all.")
    ap.add_argument("--include-partition-only", action="store_true",
                    help="Also retain partition-stable cases where every node is stable.")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seed_start = int(cfg["seed"] if args.seed_start is None else args.seed_start)
    if args.seed_count < 1:
        ap.error("--seed-count must be >= 1")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    n_per_point = int(cfg["n_per_point"])
    topology_limit = int(cfg.get("topology_limit", n_per_point))

    rows = []
    stats_rows = []
    stats_written = 0
    scanned = 0
    nontrivial = 0
    started = time.time()
    stop = False

    print("=" * 88)
    print("EXACT UAV PARTITION POSITIVE-CONTROL SEARCH")
    print(f"config={cfg_path}  seed_bases={seed_start}..{seed_start + args.seed_count - 1}")
    print(f"n_per_point={n_per_point}; topology_limit={topology_limit}; "
          "target=nontrivial MEC + stable partition + unstable node")
    print("=" * 88, flush=True)

    for seed_base in range(seed_start, seed_start + args.seed_count):
        for p in param_grid(cfg):
            seed = seed_for(p, seed_base)
            generated = generate_batch(p, n_per_point, np.random.default_rng(seed))
            # Existing generator versions may return either the adjacency batch
            # directly or (adjacency_batch, auxiliary_metadata).
            adj_batch = generated[0] if isinstance(generated, tuple) else generated
            adj_batch = list(adj_batch)[:topology_limit]

            for topo_idx, adj in enumerate(adj_batch):
                scanned += 1
                adj = np.asarray(adj)
                directed, undirected = to_cpdag(adj)
                directed = [[int(u), int(v)] for u, v in directed]
                undirected = [[int(u), int(v)] for u, v in undirected]
                if not undirected:
                    continue
                nontrivial += 1

                n = int(adj.shape[0])
                a = call_exact(n, directed, undirected, role_system_a)
                b = call_exact(n, directed, undirected, role_system_b)

                common = {
                    "seed_base": int(seed_base),
                    "topology_seed": int(seed),
                    "topology_index": int(topo_idx),
                    "n": n,
                    "skeleton_edges": int(np.count_nonzero(adj) // 2),
                    "cpdag_directed_edges": len(directed),
                    "cpdag_undirected_edges": len(undirected),
                    "branching": int(p.branching),
                    "depth": int(p.depth),
                    "backup": bool(p.backup),
                    "term_conc": int(p.term_conc),
                }

                for label, result in (("A", a), ("B", b)):
                    if result["partition_identifiable"]:
                        category = (
                            "partition_stable_all_nodes_stable"
                            if result["all_node_attributes_identifiable"]
                            else "partition_stable_some_nodes_unstable"
                        )
                    else:
                        category = (
                            "partition_unstable_all_nodes_stable"
                            if result["stable_node_count"] == n
                            else "partition_unstable_some_nodes_unstable"
                        )
                    stats_rows.append({
                        **common,
                        "system": label,
                        "category": category,
                        "partition_identifiable": result["partition_identifiable"],
                        "all_node_attributes_identifiable": result["all_node_attributes_identifiable"],
                        "stable_node_count": result["stable_node_count"],
                        "unstable_node_count": len(result["unstable_nodes"]),
                        "unstable_nodes": json.dumps(result["unstable_nodes"], ensure_ascii=False),
                        "pair_count": result["pair_count"],
                        "stable_pair_count": result["stable_pair_count"],
                        "unstable_pair_count": result["unstable_pair_count"],
                        "unstable_pairs": json.dumps(
                            result["unstable_pairs"], ensure_ascii=False
                        ),
                        "component_pair_summary": json.dumps(
                            result["component_pair_summary"],
                            ensure_ascii=False,
                        ),
                        "total_same_component_pairs": result["total_same_component_pairs"],
                        "total_cross_component_pairs": result["total_cross_component_pairs"],
                        "unstable_same_component_pairs": result["unstable_same_component_pairs"],
                        "unstable_cross_component_pairs": result["unstable_cross_component_pairs"],
                        "same_component_unstable_ratio": result["same_component_unstable_ratio"],
                        "cross_component_unstable_ratio": result["cross_component_unstable_ratio"],
                        "unstable_pair_ratio": result["unstable_pair_ratio"],
                    })

                qualifying = []
                for label, result in (("A", a), ("B", b)):
                    strong = result["partition_identifiable"] and not result["all_node_attributes_identifiable"]
                    broad = result["partition_identifiable"] and args.include_partition_only
                    if strong or broad:
                        qualifying.append(label)

                if qualifying:
                    record = {
                        "seed_base": seed_base,
                        "topology_seed": seed,
                        "topology_index": int(topo_idx),
                        "n": n,
                        "skeleton_edges": int(np.count_nonzero(adj) // 2),
                        "cpdag_directed_edges": len(directed),
                        "cpdag_undirected_edges": len(undirected),
                        "branching": int(p.branching),
                        "depth": int(p.depth),
                        "backup": bool(p.backup),
                        "term_conc": int(p.term_conc),
                        "qualifying_systems": qualifying,
                        "system_A": a,
                        "system_B": b,
                        "cpdag_directed": directed,
                        "cpdag_undirected": undirected,
                        "generating_dag_edges": [
                            [int(u), int(v)] for u, v in np.argwhere(adj != 0)
                        ],
                    }
                    rows.append(record)
                    for label in qualifying:
                        r = a if label == "A" else b
                        print(
                            f"FOUND system={label} seed_base={seed_base} seed={seed} "
                            f"topology={topo_idx} branching={p.branching} depth={p.depth} "
                            f"CPDAG=({len(directed)}D,{len(undirected)}U) "
                            f"stable_nodes={r['stable_node_count']}/{n} "
                            f"unstable_nodes={r['unstable_nodes']}", flush=True
                        )
                    if args.max_hits and len(rows) >= args.max_hits:
                        stop = True
                        break
            if stop:
                break

        # Stage-wise checkpoint: avoid rewriting output after each topology.
        summary = []
        for r in rows:
            for label in r["qualifying_systems"]:
                x = r[f"system_{label}"]
                summary.append({
                    "system": label,
                    "seed_base": r["seed_base"],
                    "topology_seed": r["topology_seed"],
                    "topology_index": r["topology_index"],
                    "n": r["n"],
                    "skeleton_edges": r["skeleton_edges"],
                    "cpdag_directed_edges": r["cpdag_directed_edges"],
                    "cpdag_undirected_edges": r["cpdag_undirected_edges"],
                    "branching": r["branching"],
                    "depth": r["depth"],
                    "backup": r["backup"],
                    "term_conc": r["term_conc"],
                    "stable_node_count": x["stable_node_count"],
                    "unstable_nodes": json.dumps(x["unstable_nodes"]),
                })
        pd.DataFrame(summary).to_csv(outdir / "positive_candidates_summary.csv", index=False)
        (outdir / "positive_candidates_full.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # FULL_POPULATION_STATS_PATCH
        new_stats = stats_rows[stats_written:]
        if new_stats:
            csv_path = outdir / "all_topology_identifiability.csv"
            pd.DataFrame(new_stats).to_csv(
                csv_path, mode="a", header=not csv_path.exists(), index=False
            )
            jsonl_path = outdir / "all_topology_identifiability.jsonl"
            with jsonl_path.open("a", encoding="utf-8") as f:
                for item in new_stats:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            stats_written = len(stats_rows)

        category_names = [
            "partition_stable_all_nodes_stable",
            "partition_stable_some_nodes_unstable",
            "partition_unstable_all_nodes_stable",
            "partition_unstable_some_nodes_unstable",
        ]
        category_counts = {}
        for label in ("A", "B"):
            subset = [x for x in stats_rows if x["system"] == label]
            category_counts[label] = {
                name: sum(x["category"] == name for x in subset)
                for name in category_names
            }
        progress = {
            "last_completed_seed_base": seed_base,
            "scanned_topologies": scanned,
            "nontrivial_mecs": nontrivial,
            "qualifying_topologies": len(rows),
            "exact_system_results": len(stats_rows),
            "category_counts": category_counts,
            "elapsed_seconds": round(time.time() - started, 2),
        }
        (outdir / "search_progress.json").write_text(
            json.dumps(progress, indent=2), encoding="utf-8"
        )
        print("CHECKPOINT " + json.dumps(progress), flush=True)
        if stop:
            break

    final_category_counts = {}
    category_names = [
        "partition_stable_all_nodes_stable",
        "partition_stable_some_nodes_unstable",
        "partition_unstable_all_nodes_stable",
        "partition_unstable_some_nodes_unstable",
    ]
    for label in ("A", "B"):
        subset = [x for x in stats_rows if x["system"] == label]
        final_category_counts[label] = {
            name: sum(x["category"] == name for x in subset)
            for name in category_names
        }
    pair_stability_summary = {}
    for label in ("A", "B"):
        subset = [
            x for x in stats_rows
            if x["system"] == label and x["unstable_pair_ratio"] is not None
        ]
        ratios = np.asarray(
            [x["unstable_pair_ratio"] for x in subset],
            dtype=float,
        )
        if len(ratios):
            pair_stability_summary[label] = {
                "topology_count": int(len(ratios)),
                "mean_unstable_pair_ratio": float(np.mean(ratios)),
                "median_unstable_pair_ratio": float(np.median(ratios)),
                "q25_unstable_pair_ratio": float(np.percentile(ratios, 25)),
                "q75_unstable_pair_ratio": float(np.percentile(ratios, 75)),
                "min_unstable_pair_ratio": float(np.min(ratios)),
                "max_unstable_pair_ratio": float(np.max(ratios)),
                "mean_stable_pair_count": float(np.mean(
                    [x["stable_pair_count"] for x in subset]
                )),
                "mean_unstable_pair_count": float(np.mean(
                    [x["unstable_pair_count"] for x in subset]
                )),
            }
        else:
            pair_stability_summary[label] = {"topology_count": 0}

    final = {
        "config": str(cfg_path),
        "seed_start": seed_start,
        "seed_count_requested": args.seed_count,
        "scanned_topologies": scanned,
        "nontrivial_mecs_exactly_analyzed": nontrivial,
        "qualifying_topologies": len(rows),
        "exact_system_results": len(stats_rows),
        "category_counts": final_category_counts,
        "pair_stability_summary": pair_stability_summary,
        "elapsed_seconds": round(time.time() - started, 2),
        "output_directory": str(outdir.resolve()),
    }
    (outdir / "search_summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("=" * 88)
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
