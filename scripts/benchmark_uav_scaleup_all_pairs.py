import argparse
import itertools
import json
import statistics
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from uavrec.generator.params import param_grid
from uavrec.generator.topology import generate_batch
from uavrec.graph.cpdag import to_cpdag
from uavrec.graph.direction_support import pair_direction_support_dp

# Reuse the already-established recursive PEO implementation and
# deterministic seed / CPDAG component reconstruction.
from scripts.benchmark_peo_enumeration_vs_dp_v3_1_rssfix import (
    topology_seed,
    cpdag_components,
    recursive_peo_all_pair_supports,
)


TARGET_SIZES = (13, 17, 19, 25)
TOPOLOGY_IDS = (0, 1, 2, 3, 4)
TARGET_PAIR_COUNT = 6


def timed_dp(nodes, edges, pair, repeats):
    """Repeated production-DP timing; return median and peak Python memory."""
    times = []
    peak_bytes = 0
    result = None
    stats = None

    for _ in range(repeats):
        tracemalloc.start()
        t0 = time.perf_counter()
        result, stats = pair_direction_support_dp(
            nodes, edges, pair, return_stats=True
        )
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        times.append(elapsed)
        peak_bytes = max(peak_bytes, peak)

    return result, stats, statistics.median(times), peak_bytes


def select_pairs(nodes, count=TARGET_PAIR_COUNT):
    """Choose a deterministic, evenly spread sample of unordered pairs."""
    all_pairs = list(itertools.combinations(sorted(nodes), 2))
    if len(all_pairs) <= count:
        return all_pairs

    indices = np.linspace(0, len(all_pairs) - 1, count, dtype=int)
    return [all_pairs[int(i)] for i in indices]


def reconstruct_selected_components(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    expected_batch = int(cfg["n_per_point"])
    topology_limit = int(cfg["topology_limit"])
    selected = []

    for p in param_grid(cfg):
        seed = topology_seed(p, int(cfg["seed"]))
        rng = np.random.default_rng(seed)
        adj_batch, _ = generate_batch(p, expected_batch, rng)

        if len(adj_batch) != expected_batch:
            raise AssertionError(
                f"Expected {expected_batch} generated DAGs, got {len(adj_batch)}"
            )

        # Keep five topologies from each coordinator-count setting.
        # This gives ten components per target size across n_coord=4,6.
        for topology_id in TOPOLOGY_IDS:
            if topology_id >= topology_limit:
                continue

            directed, undirected = to_cpdag(adj_batch[topology_id])
            components = cpdag_components(undirected)

            if not components:
                continue

            # Benchmark the largest chain component in each topology.
            nodes, edges = max(components, key=lambda item: len(item[0]))
            n = len(nodes)

            if n not in TARGET_SIZES:
                continue

            meta = {
                "n_coord": int(p.n_coord),
                "branching": int(p.branching),
                "depth": int(p.depth),
                "topology_id": int(topology_id),
                "topology_seed": int(seed),
                "n_dag_nodes": int(adj_batch[topology_id].shape[0]),
                "n_cpdag_directed_edges": len(directed),
                "n_cpdag_undirected_edges": len(undirected),
                "component_nodes": n,
                "component_edges": len(edges),
            }

            selected.append((meta, tuple(nodes), tuple(edges)))

    return selected


def benchmark_one(meta, nodes, edges, repeats, prefix_cap):
    pairs = list(itertools.combinations(sorted(nodes), 2))

    print(
        f"  n={len(nodes)}, m={len(edges)}, sampled_pairs={len(pairs)}",
        flush=True,
    )

    pair_rows = []
    dp_supports = {}

    # Production DP, independently timed for each target pair.
    for pair in pairs:
        support, stats, median_s, peak_bytes = timed_dp(
            nodes, edges, pair, repeats
        )
        dp_supports[pair] = support

        pair_rows.append({
            **meta,
            "target_u": pair[0],
            "target_v": pair[1],
            "dp_support_size": len(support),
            "dp_runtime_median_s": median_s,
            "dp_peak_python_bytes": peak_bytes,
            "dp_unique_states": stats["unique_states"],
            "dp_transition_candidates": stats["transition_candidates"],
            "dp_merged_transitions": stats["merged_transitions"],
            "dp_max_layer_states": stats["max_layer_states"],
        })

    # Recursive enumeration is shared across the sampled target pairs.
    # One run is used initially: large components may hit the prefix cap.
    tracemalloc.start()
    t0 = time.perf_counter()
    rec_supports, rec_stats, rec_complete = recursive_peo_all_pair_supports(
        nodes, edges, pairs, prefix_cap
    )
    rec_seconds = time.perf_counter() - t0
    _, rec_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    matches = []
    if rec_complete:
        for pair in pairs:
            match = set(rec_supports[pair]) == set(dp_supports[pair])
            matches.append(match)
            for row in pair_rows:
                if (row["target_u"], row["target_v"]) == pair:
                    row["recursive_support_size"] = len(rec_supports[pair])
                    row["recursive_support_matches_dp"] = match
                    row["recursive_amortized_runtime_per_pair_s"] = (
                        rec_seconds / len(pairs)
                    )
    else:
        for row in pair_rows:
            row["recursive_support_size"] = np.nan
            row["recursive_support_matches_dp"] = np.nan
            row["recursive_amortized_runtime_per_pair_s"] = np.nan

    if rec_complete and not all(matches):
        raise AssertionError(
            f"Recursive / DP support mismatch: {meta}"
        )

    component_row = {
        **meta,
        "n_target_pairs": len(pairs),
        "recursive_complete": bool(rec_complete),
        "recursive_status": "complete" if rec_complete else "capped",
        "recursive_prefix_nodes": rec_stats["prefix_nodes"],
        "recursive_candidate_checks": rec_stats["candidate_checks"],
        "recursive_valid_branches": rec_stats["valid_branches"],
        "recursive_complete_peos": (
            rec_stats["complete_peos"] if rec_complete else np.nan
        ),
        "recursive_runtime_s": rec_seconds,
        "recursive_peak_python_bytes": rec_peak,
        "recursive_support_matches_dp": (
            all(matches) if rec_complete else np.nan
        ),
        "recursive_amortized_runtime_per_pair_s": (
            rec_seconds / len(pairs) if rec_complete else np.nan
        ),
        "median_dp_pair_runtime_s": statistics.median(
            row["dp_runtime_median_s"] for row in pair_rows
        ),
        "median_dp_pair_states": statistics.median(
            row["dp_unique_states"] for row in pair_rows
        ),
        "max_dp_pair_states": max(
            row["dp_unique_states"] for row in pair_rows
        ),
        "sum_dp_pair_runtime_s": sum(
            row["dp_runtime_median_s"] for row in pair_rows
        ),
        "dp_peak_python_bytes_max": max(
            row["dp_peak_python_bytes"] for row in pair_rows
        ),
    }

    return component_row, pair_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default="configs/phase_gap_scaleup.yaml",
    )
    ap.add_argument(
        "--outdir",
        default="data/uav_scaleup_all_pairs_benchmark",
    )
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--prefix-cap", type=int, default=1_000_000)
    args = ap.parse_args()

    if args.repeats < 1:
        raise ValueError("--repeats must be positive")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    components = reconstruct_selected_components(args.config)

    print("=" * 88)
    print("UAV SCALE-UP: PRODUCTION DP VS RECURSIVE PEO")
    print("=" * 88)
    print(f"Selected components: {len(components)}")
    print(f"Target sizes: {TARGET_SIZES}")
    print(f"Topologies per coordinator setting: {len(TOPOLOGY_IDS)}")
    print(f"Target pairs per component: {TARGET_PAIR_COUNT}")
    print(f"DP repeats: {args.repeats}")
    print(f"Recursive prefix cap: {args.prefix_cap:,}")

    component_rows = []
    pair_rows = []

    for i, (meta, nodes, edges) in enumerate(components, 1):
        print(
            f"[{i}/{len(components)}] "
            f"coord={meta['n_coord']} "
            f"branching={meta['branching']} "
            f"depth={meta['depth']} "
            f"topology={meta['topology_id']}",
            flush=True,
        )

        c_row, p_rows = benchmark_one(
            meta, nodes, edges, args.repeats, args.prefix_cap
        )
        component_rows.append(c_row)
        pair_rows.extend(p_rows)

    component_df = pd.DataFrame(component_rows)
    pair_df = pd.DataFrame(pair_rows)

    # Batch writes only after the experiment completes.
    component_path = outdir / "uav_scaleup_component_benchmark.csv"
    pair_path = outdir / "uav_scaleup_pair_benchmark.csv"
    summary_path = outdir / "uav_scaleup_size_summary.csv"

    component_df.to_csv(component_path, index=False)
    pair_df.to_csv(pair_path, index=False)

    summary = component_df.groupby("component_nodes").agg(
        n_components=("component_nodes", "size"),
        recursive_complete_rate=("recursive_complete", "mean"),
        median_recursive_prefix_nodes=("recursive_prefix_nodes", "median"),
        median_recursive_peos=("recursive_complete_peos", "median"),
        median_recursive_runtime_s=("recursive_runtime_s", "median"),
        median_dp_pair_runtime_s=("median_dp_pair_runtime_s", "median"),
        median_dp_pair_states=("median_dp_pair_states", "median"),
        max_dp_pair_states=("max_dp_pair_states", "max"),
        median_dp_peak_python_bytes=("dp_peak_python_bytes_max", "median"),
        support_match_rate=("recursive_support_matches_dp", "mean"),
    ).reset_index()

    summary.to_csv(summary_path, index=False)

    print("\n===== SUMMARY BY COMPONENT SIZE =====")
    print(summary.to_string(index=False))

    print("\n===== CORRECTNESS =====")
    complete = component_df[component_df["recursive_complete"]]
    print(f"Recursive complete: {len(complete)}/{len(component_df)}")
    if len(complete):
        print(
            "Completed component support matches: "
            f"{int(complete['recursive_support_matches_dp'].sum())}"
            f"/{len(complete)}"
        )
    print(
        "Capped components:",
        int((~component_df["recursive_complete"]).sum()),
    )

    print("\nSaved:")
    print(component_path)
    print(pair_path)
    print(summary_path)
    print("BENCHMARK COMPLETED.")


if __name__ == "__main__":
    main()
