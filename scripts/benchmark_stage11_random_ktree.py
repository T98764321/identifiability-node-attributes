#!/usr/bin/env python3
"""Stage 11: multi-seed random k-tree benchmark.

Compares:
  1. Exact joint-direction-support DP, called once per unordered vertex pair.
  2. Direct simplicial-vertex PEO enumeration, collecting all pair supports
     in one traversal.

The recursive method is capped by a wall-clock limit and a PEO limit.
A timeout is recorded as censored; it is never treated as a correctness pass.
"""

from __future__ import annotations

import argparse
import itertools
import signal
import time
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


def run_with_timeout(fn, seconds):
    old_handler = signal.signal(signal.SIGALRM, alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    start = time.perf_counter()
    try:
        result = fn()
        elapsed = time.perf_counter() - start
        return result, elapsed, "ok"
    except BenchmarkTimeout:
        elapsed = time.perf_counter() - start
        return None, elapsed, "timeout"
    except BenchmarkLimit as exc:
        elapsed = time.perf_counter() - start
        return None, elapsed, f"limit:{exc}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def random_ktree(n: int, k: int, seed: int) -> nx.Graph:
    """Generate a k-tree by repeatedly attaching a vertex to an active k-clique."""
    if not (1 <= k < n):
        raise ValueError(f"Require 1 <= k < n, got n={n}, k={k}")

    rng = __import__("random").Random(seed)
    G = nx.complete_graph(k + 1)
    active = [
        frozenset(c)
        for c in itertools.combinations(range(k + 1), k)
    ]

    for v in range(k + 1, n):
        clique = rng.choice(active)
        G.add_node(v)
        for u in clique:
            G.add_edge(v, u)

        # Each (k-1)-subset of the selected k-clique, together with v,
        # forms a new active k-clique.
        for subset in itertools.combinations(sorted(clique), k - 1):
            active.append(frozenset((*subset, v)))

    return G


def recursive_all_pair_supports(G: nx.Graph, max_peos: int):
    """Enumerate every PEO and collect the exact support for every node pair.

    For a vertex w eliminated at a given step, record the number of its
    neighbors already eliminated. This is the same elimination-count
    convention used by the direction-support DP.
    """
    nodes = tuple(sorted(G.nodes()))
    n = len(nodes)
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
            peo_count += 1
            if peo_count > max_peos:
                raise BenchmarkLimit(f"PEO count exceeded {max_peos}")

            for pair in pairs:
                u, v = pair
                supports[pair].add((chosen_counts[u], chosen_counts[v]))
            return

        simplicial = []
        for w in sorted(remaining):
            nbrs = adjacency[w] & remaining
            is_simplicial = True
            for a, b in itertools.combinations(nbrs, 2):
                if b not in adjacency[a]:
                    is_simplicial = False
                    break
            if is_simplicial:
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
    state_count_sum = 0
    max_pair_support_size = 0

    for pair in pairs:
        raw = pair_direction_support_dp(nodes, edges, pair)
        support = {tuple(x) for x in raw}
        supports[pair] = support
        state_count_sum += len(support)
        max_pair_support_size = max(max_pair_support_size, len(support))

    return {
        "supports": supports,
        "pair_support_state_sum": state_count_sum,
        "max_pair_support_size": max_pair_support_size,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="8,10,12,14,16,18")
    parser.add_argument("--widths", default="1,2,3")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-peos", type=int, default=2_000_000)
    parser.add_argument(
        "--outdir",
        default="data/algorithm_benchmark_stage11",
    )
    args = parser.parse_args()

    sizes = [int(x) for x in args.sizes.split(",")]
    widths = [int(x) for x in args.widths.split(",")]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    pair_rows = []

    total = sum(
        1 for n in sizes for k in widths if k < n
    ) * args.seeds
    graph_index = 0

    for n in sizes:
        for k in widths:
            if k >= n:
                continue

            for seed_index in range(args.seeds):
                graph_index += 1
                # A separate deterministic seed for every (n,k,replicate).
                seed = 20261129 + 1_000_003 * n + 10_007 * k + seed_index
                G = random_ktree(n, k, seed)

                if not nx.is_chordal(G):
                    raise RuntimeError(
                        f"Generator produced a non-chordal graph: n={n}, k={k}, seed={seed}"
                    )

                print(
                    f"[{graph_index}/{total}] n={n} k={k} "
                    f"rep={seed_index} seed={seed}",
                    flush=True,
                )

                # DP: all unordered target pairs.
                dp_result, dp_seconds, dp_status = run_with_timeout(
                    lambda: run_dp_all_pairs(G), args.timeout
                )

                # Recursive PEO enumeration: all target pairs in one traversal.
                rec_result, rec_seconds, rec_status = run_with_timeout(
                    lambda: recursive_all_pair_supports(G, args.max_peos),
                    args.timeout,
                )

                match_count = None
                mismatch_count = None
                pair_count = n * (n - 1) // 2

                if dp_status == "ok" and rec_status == "ok":
                    mismatches = [
                        pair for pair in dp_result["supports"]
                        if dp_result["supports"][pair]
                        != rec_result["supports"][pair]
                    ]
                    match_count = pair_count - len(mismatches)
                    mismatch_count = len(mismatches)

                    for pair in dp_result["supports"]:
                        pair_rows.append({
                            "n": n,
                            "k": k,
                            "replicate": seed_index,
                            "seed": seed,
                            "u": pair[0],
                            "v": pair[1],
                            "dp_support_size": len(dp_result["supports"][pair]),
                            "recursive_support_size": len(rec_result["supports"][pair]),
                            "support_match": (
                                dp_result["supports"][pair]
                                == rec_result["supports"][pair]
                            ),
                        })

                summary_rows.append({
                    "n": n,
                    "k": k,
                    "replicate": seed_index,
                    "seed": seed,
                    "n_edges": G.number_of_edges(),
                    "n_pairs": pair_count,
                    "chordal": True,
                    "dp_status": dp_status,
                    "dp_runtime_s": dp_seconds,
                    "dp_pair_support_vector_count_sum": (
                        dp_result["pair_support_state_sum"]
                        if dp_result is not None else None
                    ),
                    "dp_max_pair_support_size": (
                        dp_result["max_pair_support_size"]
                        if dp_result is not None else None
                    ),
                    "recursive_status": rec_status,
                    "recursive_runtime_s": rec_seconds,
                    "recursive_peo_count": (
                        rec_result["peo_count"]
                        if rec_result is not None else None
                    ),
                    "recursive_prefix_count": (
                        rec_result["prefix_count"]
                        if rec_result is not None else None
                    ),
                    "support_match_pairs": match_count,
                    "support_mismatch_pairs": mismatch_count,
                    "all_pairs_exact_match": (
                        mismatch_count == 0
                        if mismatch_count is not None else None
                    ),
                })

                # Persist incrementally so an interrupted run keeps completed cases.
                pd.DataFrame(summary_rows).to_csv(
                    outdir / "random_ktree_summary.csv", index=False
                )
                pd.DataFrame(pair_rows).to_csv(
                    outdir / "random_ktree_pair_checks.csv", index=False
                )

                print(
                    f"  DP={dp_status} ({dp_seconds:.4f}s), "
                    f"recursive={rec_status} ({rec_seconds:.4f}s), "
                    f"PEOs={None if rec_result is None else rec_result['peo_count']}, "
                    f"pair mismatches={mismatch_count}",
                    flush=True,
                )

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        grouped = (
            summary.groupby(["n", "k"], dropna=False)
            .agg(
                n_instances=("seed", "count"),
                dp_completed=("dp_status", lambda x: int((x == "ok").sum())),
                recursive_completed=("recursive_status", lambda x: int((x == "ok").sum())),
                dp_runtime_median_s=("dp_runtime_s", "median"),
                dp_runtime_p90_s=("dp_runtime_s", lambda x: x.quantile(0.90)),
                recursive_runtime_median_s=("recursive_runtime_s", "median"),
                recursive_runtime_p90_s=("recursive_runtime_s", lambda x: x.quantile(0.90)),
                recursive_peo_median=("recursive_peo_count", "median"),
                recursive_prefix_median=("recursive_prefix_count", "median"),
                exact_match_instances=("all_pairs_exact_match", "sum"),
            )
            .reset_index()
        )
        grouped.to_csv(outdir / "random_ktree_grouped_summary.csv", index=False)

    print("\nFinished.")
    print(f"Output directory: {outdir.resolve()}")
    print(f"Summary rows: {len(summary_rows)}")
    print(f"Pair-check rows: {len(pair_rows)}")


if __name__ == "__main__":
    main()
