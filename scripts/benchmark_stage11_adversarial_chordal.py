#!/usr/bin/env python3
"""Stage 11-B: adversarial chordal-graph benchmark for joint-support DP.

Families:
  complete      complete graph K_n
  star          star K_{1,n-1}
  split         clique core plus independent vertices adjacent to the core
  clique_chain  sliding-window k-tree (a chordal clique chain)

The DP is run once per unordered target pair. The recursive baseline
enumerates all PEOs once and accumulates all pair supports. Only instances
where both algorithms complete are used for exact support comparison and
speedup calculations.

Requires the instrumented pair_direction_support_dp(..., return_stats=True).
"""

from __future__ import annotations

import argparse
import itertools
import signal
import time
import tracemalloc
from pathlib import Path

import networkx as nx
import pandas as pd

from uavrec.graph.direction_support import pair_direction_support_dp


class BenchmarkTimeout(RuntimeError):
    pass


class BenchmarkLimit(RuntimeError):
    pass


def alarm_handler(signum, frame):
    raise BenchmarkTimeout("wall-clock timeout")


def run_with_timeout(fn, seconds, measure_memory=False):
    old_handler = signal.signal(signal.SIGALRM, alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    if measure_memory:
        tracemalloc.start()
    start = time.perf_counter()
    peak_bytes = None
    try:
        result = fn()
        elapsed = time.perf_counter() - start
        status = "ok"
    except BenchmarkTimeout:
        elapsed = time.perf_counter() - start
        result = None
        status = "timeout"
    except BenchmarkLimit as exc:
        elapsed = time.perf_counter() - start
        result = None
        status = f"capped:{exc}"
    finally:
        if measure_memory:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
    return result, elapsed, status, peak_bytes


def build_graph(family: str, n: int, parameter: int | None = None) -> nx.Graph:
    if n < 2:
        raise ValueError("n must be at least 2")

    if family == "complete":
        return nx.complete_graph(n)

    if family == "star":
        return nx.star_graph(n - 1)

    if family == "split":
        core_size = int(parameter)
        if not (1 <= core_size <= n - 1):
            raise ValueError("split core_size must satisfy 1 <= core_size < n")
        G = nx.complete_graph(core_size)
        G.add_nodes_from(range(core_size, n))
        for v in range(core_size, n):
            for u in range(core_size):
                G.add_edge(u, v)
        return G

    if family == "clique_chain":
        k = int(parameter)
        if not (1 <= k < n):
            raise ValueError("clique_chain width must satisfy 1 <= k < n")
        G = nx.complete_graph(k + 1)
        for v in range(k + 1, n):
            # Attach v to the most recent k-clique {v-k, ..., v-1}.
            for u in range(v - k, v):
                G.add_edge(u, v)
        return G

    raise ValueError(f"Unknown graph family: {family}")


def recursive_all_pair_supports(G: nx.Graph, max_peos: int):
    nodes = tuple(sorted(G.nodes()))
    adjacency = {v: set(G.neighbors(v)) for v in nodes}
    pairs = list(itertools.combinations(nodes, 2))
    supports = {pair: set() for pair in pairs}

    peo_count = 0
    prefix_count = 0
    chosen_counts = {}

    def visit(remaining, eliminated):
        nonlocal peo_count, prefix_count
        prefix_count += 1

        if not remaining:
            if peo_count >= max_peos:
                raise BenchmarkLimit(f"PEO count reached {max_peos}")
            peo_count += 1
            for pair in pairs:
                u, v = pair
                supports[pair].add((chosen_counts[u], chosen_counts[v]))
            return

        simplicial = []
        for w in sorted(remaining):
            nbrs = adjacency[w] & remaining
            if all(
                b in adjacency[a]
                for a, b in itertools.combinations(nbrs, 2)
            ):
                simplicial.append(w)

        for w in simplicial:
            chosen_counts[w] = len(adjacency[w] & eliminated)
            visit(remaining - {w}, eliminated | {w})
            del chosen_counts[w]

    visit(set(nodes), set())
    return {
        "supports": supports,
        "peo_count": peo_count,
        "prefix_count": prefix_count,
    }


def run_dp_all_pairs(G: nx.Graph):
    nodes = tuple(sorted(G.nodes()))
    edges = tuple(sorted(tuple(sorted(e)) for e in G.edges()))
    pairs = list(itertools.combinations(nodes, 2))

    supports = {}
    total_unique_states = 0
    total_transition_candidates = 0
    total_merged_transitions = 0
    max_pair_unique_states = 0
    max_pair_layer_states = 0
    support_vector_count_sum = 0
    max_pair_support_size = 0

    for pair in pairs:
        support, stats = pair_direction_support_dp(
            nodes, edges, pair, return_stats=True
        )
        support = {tuple(x) for x in support}
        supports[pair] = support

        total_unique_states += stats["unique_states"]
        total_transition_candidates += stats["transition_candidates"]
        total_merged_transitions += stats["merged_transitions"]
        max_pair_unique_states = max(
            max_pair_unique_states, stats["unique_states"]
        )
        max_pair_layer_states = max(
            max_pair_layer_states, stats["max_layer_states"]
        )
        support_vector_count_sum += len(support)
        max_pair_support_size = max(max_pair_support_size, len(support))

    return {
        "supports": supports,
        "dp_unique_states_sum_over_pairs": total_unique_states,
        "dp_transition_candidates_sum_over_pairs": total_transition_candidates,
        "dp_merged_transitions_sum_over_pairs": total_merged_transitions,
        "dp_max_pair_unique_states": max_pair_unique_states,
        "dp_max_pair_layer_states": max_pair_layer_states,
        "dp_pair_support_vector_count_sum": support_vector_count_sum,
        "dp_max_pair_support_size": max_pair_support_size,
    }


def make_instances(sizes, families, split_cores, widths):
    for n in sizes:
        for family in families:
            if family in ("complete", "star"):
                yield family, None, build_graph(family, n)
            elif family == "split":
                for core in split_cores:
                    if 1 <= core < n:
                        yield family, core, build_graph(family, n, core)
            elif family == "clique_chain":
                for k in widths:
                    if 1 <= k < n:
                        yield family, k, build_graph(family, n, k)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="8,10,12,14,16,18")
    parser.add_argument(
        "--families",
        default="complete,star,split,clique_chain",
    )
    parser.add_argument("--split-cores", default="2,3,4")
    parser.add_argument("--widths", default="1,2,3")
    parser.add_argument("--dp-timeout", type=float, default=300.0)
    parser.add_argument("--recursive-timeout", type=float, default=30.0)
    parser.add_argument("--max-peos", type=int, default=2_000_000)
    parser.add_argument("--measure-memory", action="store_true")
    parser.add_argument(
        "--outdir",
        default="data/algorithm_benchmark_stage11/adversarial_chordal",
    )
    args = parser.parse_args()

    sizes = [int(x) for x in args.sizes.split(",")]
    families = [x.strip() for x in args.families.split(",") if x.strip()]
    split_cores = [int(x) for x in args.split_cores.split(",")]
    widths = [int(x) for x in args.widths.split(",")]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    pair_rows = []
    instances = list(make_instances(sizes, families, split_cores, widths))

    for index, (family, parameter, G) in enumerate(instances, start=1):
        n = G.number_of_nodes()
        pair_count = n * (n - 1) // 2
        parameter_label = "" if parameter is None else str(parameter)

        if not nx.is_chordal(G):
            raise RuntimeError(
                f"Generator produced a non-chordal graph: "
                f"{family}, n={n}, parameter={parameter}"
            )

        print(
            f"[{index}/{len(instances)}] family={family} n={n} "
            f"parameter={parameter_label}",
            flush=True,
        )

        dp_result, dp_seconds, dp_status, dp_peak = run_with_timeout(
            lambda: run_dp_all_pairs(G),
            args.dp_timeout,
            args.measure_memory,
        )
        rec_result, rec_seconds, rec_status, rec_peak = run_with_timeout(
            lambda: recursive_all_pair_supports(G, args.max_peos),
            args.recursive_timeout,
            args.measure_memory,
        )

        match_count = None
        mismatch_count = None
        speedup = None

        if dp_status == "ok" and rec_status == "ok":
            mismatches = [
                pair for pair in dp_result["supports"]
                if dp_result["supports"][pair] != rec_result["supports"][pair]
            ]
            mismatch_count = len(mismatches)
            match_count = pair_count - mismatch_count
            if dp_seconds > 0:
                speedup = rec_seconds / dp_seconds

            for pair in dp_result["supports"]:
                pair_rows.append({
                    "family": family,
                    "parameter": parameter_label,
                    "n": n,
                    "u": pair[0],
                    "v": pair[1],
                    "dp_support_size": len(dp_result["supports"][pair]),
                    "recursive_support_size": len(rec_result["supports"][pair]),
                    "support_match": (
                        dp_result["supports"][pair]
                        == rec_result["supports"][pair]
                    ),
                })

        row = {
            "family": family,
            "parameter": parameter_label,
            "n": n,
            "n_edges": G.number_of_edges(),
            "n_pairs": pair_count,
            "chordal": True,
            "dp_status": dp_status,
            "dp_runtime_s": dp_seconds,
            "dp_peak_tracemalloc_bytes": dp_peak,
            "recursive_status": rec_status,
            "recursive_runtime_s": rec_seconds,
            "recursive_peak_tracemalloc_bytes": rec_peak,
            "recursive_peo_count": (
                rec_result["peo_count"] if rec_result is not None else None
            ),
            "recursive_prefix_count": (
                rec_result["prefix_count"] if rec_result is not None else None
            ),
            "support_match_pairs": match_count,
            "support_mismatch_pairs": mismatch_count,
            "all_pairs_exact_match": (
                mismatch_count == 0 if mismatch_count is not None else None
            ),
            "speedup_recursive_over_dp": speedup,
        }

        if dp_result is not None:
            for key, value in dp_result.items():
                if key != "supports":
                    row[key] = value

        summary_rows.append(row)

        pd.DataFrame(summary_rows).to_csv(
            outdir / "adversarial_chordal_summary.csv", index=False
        )
        pd.DataFrame(pair_rows).to_csv(
            outdir / "adversarial_chordal_pair_checks.csv", index=False
        )

        print(
            f"  DP={dp_status} ({dp_seconds:.3f}s), "
            f"recursive={rec_status} ({rec_seconds:.3f}s), "
            f"PEOs={None if rec_result is None else rec_result['peo_count']}, "
            f"mismatches={mismatch_count}",
            flush=True,
        )

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        grouped = (
            summary.groupby(["family", "parameter", "n"], dropna=False)
            .agg(
                n_instances=("n", "count"),
                dp_completed=("dp_status", lambda x: int((x == "ok").sum())),
                recursive_completed=(
                    "recursive_status", lambda x: int((x == "ok").sum())
                ),
                exact_match_instances=("all_pairs_exact_match", "sum"),
                dp_runtime_median_s=("dp_runtime_s", "median"),
                recursive_runtime_median_s=("recursive_runtime_s", "median"),
                speedup_median=("speedup_recursive_over_dp", "median"),
                dp_unique_states_median=(
                    "dp_unique_states_sum_over_pairs", "median"
                ),
                dp_transitions_median=(
                    "dp_transition_candidates_sum_over_pairs", "median"
                ),
                recursive_peos_median=("recursive_peo_count", "median"),
                recursive_prefixes_median=("recursive_prefix_count", "median"),
            )
            .reset_index()
        )
        grouped.to_csv(
            outdir / "adversarial_chordal_grouped_summary.csv", index=False
        )

    print("\nFinished.")
    print(f"Output directory: {outdir.resolve()}")
    print(f"Instances: {len(summary_rows)}")
    print(f"Pair-check rows: {len(pair_rows)}")


if __name__ == "__main__":
    main()
