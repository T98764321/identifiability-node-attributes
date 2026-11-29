#!/usr/bin/env python3
"""
Benchmark exact joint direction-count support:
  1) full permutation + PEO filtering (small components only),
  2) recursive enumeration over currently simplicial vertices,
  3) the production subset-DP implementation.

UAV inputs are reconstructed from the original config, seed formula, generator,
and CPDAG conversion path. No existing experiment outputs are modified.
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import subprocess
import sys
import time
import tracemalloc
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from uavrec.generator.params import param_grid
from uavrec.generator.topology import generate_batch
from uavrec.graph.cpdag import to_cpdag
from uavrec.graph.direction_support import pair_direction_support_dp


def topology_seed(p, base):
    # Identical to run_sweep._seed_for and run_uav_exact_identifiability.topology_seed.
    return (
        base * 1_000_003
        + p.n_coord * 1009
        + p.branching * 101
        + p.depth * 11
        + int(p.backup) * 3
        + p.term_conc
    ) % (2 ** 32)


def cpdag_components(undirected_edges):
    """Return sorted nontrivial connected components and their induced edges."""
    adjacency = {}
    for u, v in undirected_edges:
        adjacency.setdefault(int(u), set()).add(int(v))
        adjacency.setdefault(int(v), set()).add(int(u))

    components = []
    seen = set()
    for root in sorted(adjacency):
        if root in seen:
            continue
        stack = [root]
        seen.add(root)
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adjacency[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comp = tuple(sorted(comp))
        if len(comp) > 1:
            cset = set(comp)
            edges = tuple(sorted(
                (min(int(u), int(v)), max(int(u), int(v)))
                for u, v in undirected_edges
                if int(u) in cset and int(v) in cset
            ))
            components.append((comp, edges))
    return components


def make_neighbors(nodes, edges):
    node_set = set(nodes)
    nbr = {v: set() for v in nodes}
    seen = set()
    for u, v in edges:
        if u not in node_set or v not in node_set or u == v:
            raise ValueError("Invalid component edge.")
        key = (min(u, v), max(u, v))
        if key in seen:
            continue
        seen.add(key)
        nbr[u].add(v)
        nbr[v].add(u)
    return nbr


def is_simplicial(w, remaining, neighbors):
    later = neighbors[w] & remaining
    for a, b in itertools.combinations(later, 2):
        if b not in neighbors[a]:
            return False
    return True


def recursive_peo_all_pair_supports(nodes, edges, pairs, max_prefix_nodes):
    """
    Enumerate all PEOs by branching only on currently simplicial vertices.
    At each complete PEO, update the exact joint support for every requested pair.
    """
    nodes = tuple(nodes)
    node_set = set(nodes)
    neighbors = make_neighbors(nodes, edges)
    supports = {pair: set() for pair in pairs}
    target_set = {v for pair in pairs for v in pair}
    x_values = {}
    stats = {
        "prefix_nodes": 0,
        "candidate_checks": 0,
        "valid_branches": 0,
        "complete_peos": 0,
        "max_depth": 0,
    }

    class LimitReached(Exception):
        pass

    def dfs(remaining, depth):
        stats["prefix_nodes"] += 1
        if stats["prefix_nodes"] > max_prefix_nodes:
            raise LimitReached
        stats["max_depth"] = max(stats["max_depth"], depth)

        if not remaining:
            stats["complete_peos"] += 1
            for pair in pairs:
                supports[pair].add((x_values[pair[0]], x_values[pair[1]]))
            return

        eliminated = node_set - remaining
        # Deterministic branch order; does not affect the set of PEOs.
        for w in sorted(remaining):
            stats["candidate_checks"] += 1
            if not is_simplicial(w, remaining, neighbors):
                continue
            stats["valid_branches"] += 1
            if w in target_set:
                x_values[w] = len(neighbors[w] & eliminated)
            dfs(remaining - {w}, depth + 1)
            x_values.pop(w, None)

    complete = True
    try:
        dfs(frozenset(nodes), 0)
    except LimitReached:
        complete = False

    return supports, stats, complete


def full_permutation_all_pair_supports(nodes, edges, pairs):
    """Factorial oracle: test every permutation and retain valid PEOs."""
    nodes = tuple(nodes)
    neighbors = make_neighbors(nodes, edges)
    supports = {pair: set() for pair in pairs}
    peo_count = 0
    permutation_count = 0

    for order in itertools.permutations(nodes):
        permutation_count += 1
        position = {v: i for i, v in enumerate(order)}
        valid = True

        for w in order:
            later = [u for u in neighbors[w] if position[u] > position[w]]
            for a, b in itertools.combinations(later, 2):
                if b not in neighbors[a]:
                    valid = False
                    break
            if not valid:
                break

        if not valid:
            continue

        peo_count += 1
        x = {
            v: sum(position[u] < position[v] for u in neighbors[v])
            for v in nodes
        }
        for pair in pairs:
            supports[pair].add((x[pair[0]], x[pair[1]]))

    return supports, {
        "permutations_tested": permutation_count,
        "complete_peos": peo_count,
    }


def instrumented_dp(nodes, edges, targets):
    """
    Instrumented mirror of production DP for state/transition counts.
    Correctness is checked against the imported production function.
    """
    nodes = tuple(sorted(nodes))
    node_set = set(nodes)
    neighbors = make_neighbors(nodes, edges)
    target_index = {v: i for i, v in enumerate(targets)}

    def simplicial(w, remaining):
        later = neighbors[w] & remaining
        return all(
            b in neighbors[a]
            for a, b in itertools.combinations(later, 2)
        )

    states = {(frozenset(nodes), tuple(None for _ in targets))}
    total_unique_states = 1
    candidate_checks = 0
    valid_transitions = 0
    layer_rows = []

    for depth in range(len(nodes)):
        next_states = set()
        checks = 0
        transitions = 0

        for remaining, values in states:
            eliminated = node_set - remaining
            for w in remaining:
                checks += 1
                if not simplicial(w, remaining):
                    continue
                transitions += 1
                new_values = list(values)
                if w in target_index:
                    new_values[target_index[w]] = len(neighbors[w] & eliminated)
                next_states.add((remaining - {w}, tuple(new_values)))

        if not next_states:
            raise ValueError("Graph is not chordal (no complete PEO).")

        candidate_checks += checks
        valid_transitions += transitions
        total_unique_states += len(next_states)
        layer_rows.append({
            "depth": depth + 1,
            "states_in": len(states),
            "candidate_checks": checks,
            "valid_transitions": transitions,
            "unique_states_out": len(next_states),
        })
        states = next_states

    support = {
        values for remaining, values in states
        if not remaining and all(v is not None for v in values)
    }
    return support, {
        "total_unique_states": total_unique_states,
        "candidate_checks": candidate_checks,
        "valid_transitions": valid_transitions,
        "layer_rows": layer_rows,
    }


def measure_callable(fn, repeats):
    times = []
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, statistics.median(times), peak


def synthetic_ktree(n, width):
    """Deterministic k-tree: chordal with maximal clique size width+1."""
    if n <= width:
        raise ValueError("n must exceed width")
    edges = set()
    for u in range(width + 1):
        for v in range(u + 1, width + 1):
            edges.add((u, v))
    for v in range(width + 1, n):
        for u in range(v - width, v):
            edges.add((u, v))
    return tuple(range(n)), tuple(sorted(edges))


def synthetic_target_pairs(nodes, edges):
    nodes = tuple(nodes)
    nbr = make_neighbors(nodes, edges)
    degree_order = sorted(nodes, key=lambda v: (-len(nbr[v]), v))
    candidates = [
        (nodes[0], nodes[-1]),
        tuple(sorted((degree_order[0], degree_order[-1]))),
        tuple(sorted((nodes[len(nodes)//2 - 1], nodes[len(nodes)//2]))),
    ]
    out = []
    for pair in candidates:
        if pair[0] != pair[1] and pair not in out:
            out.append(pair)
    return out


def _proc_rss_bytes(pid):
    """Read current resident set size from Linux /proc (not historical high-water)."""
    status = Path(f"/proc/{pid}/status")
    if not status.exists():
        return None
    for line in status.read_text().splitlines():
        if line.startswith("VmRSS:"):
            # Linux reports kB in /proc/<pid>/status.
            return int(line.split()[1]) * 1024
    return None


def rss_worker(algo, payload):
    """Wait for parent baseline, run one algorithm, then report support size."""
    nodes = tuple(payload["nodes"])
    edges = tuple(tuple(e) for e in payload["edges"])
    pairs = tuple(tuple(p) for p in payload["pairs"])
    # Parent samples RSS after imports and payload construction, then sends GO.
    print("READY", flush=True)
    if sys.stdin.readline().strip() != "GO":
        raise RuntimeError("RSS worker did not receive GO handshake")
    t0 = time.perf_counter()
    if algo == "recursive":
        result, _, complete = recursive_peo_all_pair_supports(
            nodes, edges, pairs, int(payload["max_prefix_nodes"])
        )
        if not complete:
            raise RuntimeError("RSS worker recursive enumeration hit its prefix cap")
        result_size = sum(len(v) for v in result.values())
    elif algo == "dp":
        result = {
            pair: pair_direction_support_dp(nodes, edges, pair)
            for pair in pairs
        }
        result_size = sum(len(v) for v in result.values())
    else:
        raise ValueError(algo)
    elapsed = time.perf_counter() - t0
    return {"runtime_s": elapsed, "total_support_values": result_size}


def measure_rss_subprocess(algo, nodes, edges, pairs, max_prefix_nodes):
    """Sample current RSS during execution; baseline is taken after imports.

    This avoids ru_maxrss, whose process-lifetime high-water mark can predate
    the algorithm (e.g. during Python/module imports). The 1 ms polling interval
    means very short tasks may have an under-sampled peak; tracemalloc remains
    the primary comparable metric for those cases.
    """
    if not Path("/proc/self/status").exists():
        return {
            "rss_measurement": "unavailable_non_linux_procfs",
            "baseline_rss_bytes": np.nan,
            "peak_rss_bytes": np.nan,
            "incremental_peak_rss_bytes": np.nan,
            "rss_poll_interval_ms": np.nan,
        }
    payload = {
        "nodes": list(nodes),
        "edges": [list(e) for e in edges],
        "pairs": [list(p) for p in pairs],
        "max_prefix_nodes": int(max_prefix_nodes),
    }
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--rss-worker", algo],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1,
    )
    try:
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()
        ready = proc.stdout.readline().strip()
        if ready != "READY":
            stderr = proc.stderr.read()
            raise RuntimeError(f"RSS worker failed before baseline: {ready}; {stderr}")
        baseline = _proc_rss_bytes(proc.pid)
        if baseline is None:
            raise RuntimeError("Could not read worker VmRSS from /proc")
        peak = baseline
        proc.stdin.write("GO\n")
        proc.stdin.flush()
        while proc.poll() is None:
            current = _proc_rss_bytes(proc.pid)
            if current is not None:
                peak = max(peak, current)
            time.sleep(0.001)
        # One final sample after process completion is unnecessary: the process
        # may already have exited, and all in-run samples have been retained.
        stdout_tail = proc.stdout.read().strip()
        stderr = proc.stderr.read()
        if proc.returncode != 0:
            raise RuntimeError(f"RSS worker exited {proc.returncode}: {stderr}")
        result = json.loads(stdout_tail)
        result.update({
            "rss_measurement": "linux_proc_vmRSS_1ms_poll",
            "baseline_rss_bytes": baseline,
            "peak_rss_bytes": peak,
            "incremental_peak_rss_bytes": max(0, peak - baseline),
            "rss_poll_interval_ms": 1,
        })
        return result
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

def choose_rss_sample_indices(components, per_dataset=6):
    """Deterministic evenly spaced RSS sample within each dataset."""
    by_dataset = {}
    for i, item in enumerate(components):
        by_dataset.setdefault(item[0]["dataset"], []).append(i)
    selected = set()
    for indices in by_dataset.values():
        if len(indices) <= per_dataset:
            selected.update(indices)
        elif per_dataset > 0:
            positions = np.linspace(0, len(indices) - 1, per_dataset, dtype=int)
            selected.update(indices[int(j)] for j in positions)
    return selected


def benchmark_component(meta, nodes, edges, pairs, args, rss_sample=False):
    n = len(nodes)
    edge_count = len(edges)

    # Production DP: all requested pairs, identical task for each pair.
    def run_dp_all():
        return {
            pair: pair_direction_support_dp(nodes, edges, pair)
            for pair in pairs
        }

    dp_result, dp_seconds, dp_peak = measure_callable(
        run_dp_all, args.repeats
    )

    # Instrument one pass to expose state merging and transitions.
    dp_stats = {}
    for pair in pairs:
        prod = pair_direction_support_dp(nodes, edges, pair)
        instr, stats = instrumented_dp(nodes, edges, pair)
        if set(prod) != set(instr):
            raise AssertionError(f"Instrumented DP mismatch: {meta}, {pair}")
        dp_stats[pair] = stats

    # Recursive enumeration is run once per component and supplies all pairs.
    def run_recursive():
        return recursive_peo_all_pair_supports(
            nodes, edges, pairs, args.max_prefix_nodes
        )

    (rec_supports, rec_stats, rec_complete), rec_seconds, rec_peak = (
        measure_callable(run_recursive, args.repeats)
    )

    if rec_complete:
        for pair in pairs:
            if set(rec_supports[pair]) != set(dp_result[pair]):
                raise AssertionError(
                    f"Recursive PEO / production DP mismatch: {meta}, {pair}"
                )

    # Fresh-process RSS is sampled separately from timing and tracemalloc.
    rss_recursive = rss_dp = None
    if rss_sample and rec_complete:
        rss_recursive = measure_rss_subprocess(
            "recursive", nodes, edges, pairs, args.max_prefix_nodes
        )
        rss_dp = measure_rss_subprocess(
            "dp", nodes, edges, pairs, args.max_prefix_nodes
        )
        if rss_recursive["total_support_values"] != sum(len(v) for v in rec_supports.values()):
            raise AssertionError("Recursive RSS worker support-size mismatch")
        if rss_dp["total_support_values"] != sum(len(v) for v in dp_result.values()):
            raise AssertionError("DP RSS worker support-size mismatch")

    # Full permutation filtering is a small-component oracle only.
    perm_supports = None
    perm_stats = {}
    perm_seconds = float("nan")
    perm_peak = float("nan")
    if n <= args.permutation_max_nodes:
        def run_perm():
            return full_permutation_all_pair_supports(nodes, edges, pairs)
        (perm_supports, perm_stats), perm_seconds, perm_peak = (
            measure_callable(run_perm, args.repeats)
        )
        for pair in pairs:
            if set(perm_supports[pair]) != set(dp_result[pair]):
                raise AssertionError(
                    f"Permutation oracle / production DP mismatch: {meta}, {pair}"
                )

    dp_total_states = sum(
        s["total_unique_states"] for s in dp_stats.values()
    )
    dp_total_transitions = sum(
        s["valid_transitions"] for s in dp_stats.values()
    )
    dp_total_checks = sum(
        s["candidate_checks"] for s in dp_stats.values()
    )

    component_row = {
        **meta,
        "n_nodes": n,
        "n_edges": edge_count,
        "n_target_pairs": len(pairs),
        "recursive_complete": rec_complete,
        "recursive_prefix_nodes": rec_stats["prefix_nodes"],
        "recursive_candidate_checks": rec_stats["candidate_checks"],
        "recursive_valid_branches": rec_stats["valid_branches"],
        "recursive_complete_peos": rec_stats["complete_peos"] if rec_complete else np.nan,
        "recursive_runtime_median_s": rec_seconds,
        "recursive_peak_python_bytes": rec_peak,
        "dp_total_unique_states_over_pairs": dp_total_states,
        "dp_total_candidate_checks_over_pairs": dp_total_checks,
        "dp_total_valid_transitions_over_pairs": dp_total_transitions,
        "dp_runtime_all_pairs_median_s": dp_seconds,
        "dp_amortized_runtime_per_pair_s": dp_seconds / len(pairs),
        "recursive_to_dp_speedup": (rec_seconds / dp_seconds) if dp_seconds > 0 else np.nan,
        "dp_peak_python_bytes": dp_peak,
        "recursive_rss_sampled": rss_recursive is not None,
        "recursive_rss_measurement": rss_recursive.get("rss_measurement") if rss_recursive else None,
        "recursive_rss_poll_interval_ms": rss_recursive.get("rss_poll_interval_ms", np.nan) if rss_recursive else np.nan,
        "recursive_process_baseline_rss_bytes": rss_recursive.get("baseline_rss_bytes", np.nan) if rss_recursive else np.nan,
        "recursive_process_peak_rss_bytes": rss_recursive.get("peak_rss_bytes", np.nan) if rss_recursive else np.nan,
        "recursive_process_incremental_peak_rss_bytes": rss_recursive.get("incremental_peak_rss_bytes", np.nan) if rss_recursive else np.nan,
        "dp_rss_measurement": rss_dp.get("rss_measurement") if rss_dp else None,
        "dp_rss_poll_interval_ms": rss_dp.get("rss_poll_interval_ms", np.nan) if rss_dp else np.nan,
        "dp_process_baseline_rss_bytes": rss_dp.get("baseline_rss_bytes", np.nan) if rss_dp else np.nan,
        "dp_process_peak_rss_bytes": rss_dp.get("peak_rss_bytes", np.nan) if rss_dp else np.nan,
        "dp_process_incremental_peak_rss_bytes": rss_dp.get("incremental_peak_rss_bytes", np.nan) if rss_dp else np.nan,
        "permutation_ran": perm_supports is not None,
        "permutation_count": perm_stats.get("permutations_tested", np.nan),
        "permutation_valid_peos": perm_stats.get("complete_peos", np.nan),
        "permutation_runtime_median_s": perm_seconds,
        "permutation_peak_python_bytes": perm_peak,
        "all_pair_supports_match": rec_complete,
    }

    pair_rows = []
    for pair in pairs:
        stats = dp_stats[pair]
        pair_rows.append({
            **meta,
            "n_nodes": n,
            "n_edges": edge_count,
            "target_u": pair[0],
            "target_v": pair[1],
            "dp_support_size": len(dp_result[pair]),
            "dp_unique_states": stats["total_unique_states"],
            "dp_candidate_checks": stats["candidate_checks"],
            "dp_valid_transitions": stats["valid_transitions"],
            "recursive_support_size": (
                len(rec_supports[pair]) if rec_complete else np.nan
            ),
            "recursive_support_matches_dp": (
                set(rec_supports[pair]) == set(dp_result[pair])
                if rec_complete else np.nan
            ),
            "permutation_support_matches_dp": (
                set(perm_supports[pair]) == set(dp_result[pair])
                if perm_supports is not None else np.nan
            ),
            # Enumeration is shared across all pairs; this is an amortized
            # per-pair allocation, not an independently timed pair run.
            "recursive_amortized_runtime_per_pair_s": (
                rec_seconds / len(pairs) if rec_complete else np.nan
            ),
        })

    return component_row, pair_rows


def reconstruct_uav(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    expected_per_point = int(cfg["topology_limit"])
    expected_batch = int(cfg["n_per_point"])
    all_components = []

    for p in param_grid(cfg):
        seed = topology_seed(p, int(cfg["seed"]))
        rng = np.random.default_rng(seed)
        adj_batch, _ = generate_batch(p, expected_batch, rng)

        if len(adj_batch) != expected_batch:
            raise AssertionError(
                f"Expected batch {expected_batch}, got {len(adj_batch)}"
            )
        if not 1 <= expected_per_point <= len(adj_batch):
            raise ValueError("Invalid topology_limit.")

        for topology_id in range(expected_per_point):
            directed, undirected = to_cpdag(adj_batch[topology_id])
            components = cpdag_components(undirected)
            for component_id, (nodes, edges) in enumerate(components):
                pairs = list(itertools.combinations(nodes, 2))
                meta = {
                    "dataset": "uav_reconstructed",
                    "branching": int(p.branching),
                    "topology_id": int(topology_id),
                    "component_id": int(component_id),
                    "topology_seed": int(seed),
                    "n_dag_nodes": int(adj_batch[topology_id].shape[0]),
                    "n_cpdag_directed_edges": len(directed),
                    "n_cpdag_undirected_edges": len(undirected),
                }
                all_components.append((meta, nodes, edges, pairs))

    expected_topologies = len(list(param_grid(cfg))) * expected_per_point
    if expected_topologies != 90:
        raise AssertionError(
            f"Expected the established 90-topology experiment, got {expected_topologies}"
        )
    return all_components


def build_synthetic():
    components = []
    for n in (8, 10, 12, 14, 16, 18, 20):
        for width in (1, 2, 3):
            if n <= width:
                continue
            nodes, edges = synthetic_ktree(n, width)
            pairs = synthetic_target_pairs(nodes, edges)
            meta = {
                "dataset": "synthetic_ktree",
                "branching": np.nan,
                "topology_id": np.nan,
                "component_id": f"n{n}_w{width}",
                "topology_seed": np.nan,
                "n_dag_nodes": n,
                "n_cpdag_directed_edges": 0,
                "n_cpdag_undirected_edges": len(edges),
                "synthetic_width": width,
            }
            components.append((meta, nodes, edges, pairs))
    return components


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--rss-worker":
        payload_line = sys.stdin.readline()
        if not payload_line:
            raise RuntimeError("RSS worker did not receive its JSON payload")
        payload = json.loads(payload_line)
        print(json.dumps(rss_worker(sys.argv[2], payload)))
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase_gap_longchain.yaml")
    ap.add_argument("--outdir", default="data/algorithm_benchmark")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--permutation-max-nodes", type=int, default=9)
    ap.add_argument("--max-prefix-nodes", type=int, default=5_000_000)
    ap.add_argument("--rss-sample-per-dataset", type=int, default=6)
    ap.add_argument("--skip-synthetic", action="store_true")
    args = ap.parse_args()

    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    components = reconstruct_uav(args.config)
    if not args.skip_synthetic:
        components.extend(build_synthetic())

    component_rows = []
    pair_rows = []
    total = len(components)
    rss_sample_indices = choose_rss_sample_indices(
        components, per_dataset=max(0, args.rss_sample_per_dataset)
    )

    print("=" * 88)
    print("PEO ENUMERATION vs JOINT-SUPPORT DP BENCHMARK")
    print("=" * 88)
    print(f"Components: {total}")
    print(f"Repeats: {args.repeats}")
    print(f"Full-permutation limit: {args.permutation_max_nodes} nodes")
    print(f"Recursive prefix cap: {args.max_prefix_nodes:,}")
    print("UAV topologies are reconstructed from the original config/seed/generator.")

    for i, (meta, nodes, edges, pairs) in enumerate(components, 1):
        print(
            f"[{i:03d}/{total:03d}] {meta['dataset']} "
            f"id={meta['topology_id']} comp={meta['component_id']} "
            f"m={len(nodes)} e={len(edges)} pairs={len(pairs)}",
            flush=True,
        )
        c_row, p_rows = benchmark_component(
            meta, nodes, edges, pairs, args, rss_sample=(i - 1 in rss_sample_indices)
        )
        component_rows.append(c_row)
        pair_rows.extend(p_rows)

    component_df = pd.DataFrame(component_rows)
    pair_df = pd.DataFrame(pair_rows)

    component_path = outdir / "peo_dp_component_benchmark.csv"
    pair_path = outdir / "peo_dp_pair_support_benchmark.csv"
    component_df.to_csv(component_path, index=False)
    pair_df.to_csv(pair_path, index=False)

    print("\n" + "=" * 88)
    print("SUMMARY BY DATASET")
    print("=" * 88)
    cols = [
        "n_components",
        "mean_nodes",
        "mean_edges",
        "recursive_complete_rate",
        "median_recursive_runtime_s",
        "median_dp_runtime_all_pairs_s",
        "median_recursive_prefix_nodes",
        "median_dp_unique_states_over_pairs",
        "permutation_run_rate",
    ]
    summary = component_df.groupby("dataset").agg(
        n_components=("dataset", "size"),
        mean_nodes=("n_nodes", "mean"),
        mean_edges=("n_edges", "mean"),
        recursive_complete_rate=("recursive_complete", "mean"),
        median_recursive_runtime_s=("recursive_runtime_median_s", "median"),
        median_dp_runtime_all_pairs_s=("dp_runtime_all_pairs_median_s", "median"),
        median_recursive_prefix_nodes=("recursive_prefix_nodes", "median"),
        median_dp_unique_states_over_pairs=("dp_total_unique_states_over_pairs", "median"),
        permutation_run_rate=("permutation_ran", "mean"),
    )
    print(summary.to_string())

    # Structure-specific summaries avoid pooling different component regimes.
    uav_rows = component_df[component_df["dataset"] == "uav_reconstructed"]
    if not uav_rows.empty:
        print("\nUAV SUMMARY BY BRANCHING")
        uav_summary = uav_rows.groupby("branching").agg(
            n_components=("branching", "size"),
            median_peos=("recursive_complete_peos", "median"),
            median_recursive_ms=("recursive_runtime_median_s", lambda x: 1000 * x.median()),
            median_dp_all_pairs_ms=("dp_runtime_all_pairs_median_s", lambda x: 1000 * x.median()),
            median_speedup=("recursive_to_dp_speedup", "median"),
            median_recursive_prefixes=("recursive_prefix_nodes", "median"),
            median_dp_states_all_pairs=("dp_total_unique_states_over_pairs", "median"),
        )
        print(uav_summary.to_string())

    syn_rows = component_df[component_df["dataset"] == "synthetic_ktree"]
    if not syn_rows.empty:
        print("\nSYNTHETIC SUMMARY BY SIZE AND CLIQUE WIDTH")
        syn_summary = syn_rows.groupby(["n_nodes", "synthetic_width"]).agg(
            n_components=("n_nodes", "size"),
            median_peos=("recursive_complete_peos", "median"),
            median_recursive_ms=("recursive_runtime_median_s", lambda x: 1000 * x.median()),
            median_dp_all_pairs_ms=("dp_runtime_all_pairs_median_s", lambda x: 1000 * x.median()),
            median_speedup=("recursive_to_dp_speedup", "median"),
            median_recursive_prefixes=("recursive_prefix_nodes", "median"),
            median_dp_states_all_pairs=("dp_total_unique_states_over_pairs", "median"),
        )
        print(syn_summary.to_string())

    completed = component_df[component_df["recursive_complete"]]
    if not completed["all_pair_supports_match"].all():
        raise AssertionError("A completed recursive enumeration failed support equality.")
    completed_pairs = pair_df[pair_df["recursive_support_matches_dp"].notna()]
    if not completed_pairs["recursive_support_matches_dp"].all():
        raise AssertionError("A completed pair-level enumeration failed support equality.")

    print("\nCorrectness:")
    print("  Production DP == instrumented DP: PASS")
    print(f"  Recursive PEO enumeration == production DP: PASS ({len(completed)} completed components)")
    incomplete_count = int((~component_df["recursive_complete"].astype(bool)).sum())
    if incomplete_count:
        print(f"  Recursive enumeration capped: {incomplete_count} components (not counted as correctness passes)")
    perm_rows = component_df[component_df["permutation_ran"]]
    print(
        "  Full permutation oracle == production DP: "
        + ("PASS" if len(perm_rows) else "NOT RUN")
    )
    rss_rows = component_df[component_df["recursive_rss_sampled"]]
    print(f"  Separate-process RSS samples: {len(rss_rows)} components")
    scaling_path = outdir / "peo_dp_scaling_summary.csv"
    group_frames = []
    if not uav_rows.empty:
        tmp = uav_rows.groupby("branching").agg(
            n_components=("branching", "size"),
            median_peos=("recursive_complete_peos", "median"),
            median_recursive_runtime_s=("recursive_runtime_median_s", "median"),
            median_dp_runtime_all_pairs_s=("dp_runtime_all_pairs_median_s", "median"),
            median_speedup=("recursive_to_dp_speedup", "median"),
            median_recursive_prefix_nodes=("recursive_prefix_nodes", "median"),
            median_dp_unique_states=("dp_total_unique_states_over_pairs", "median"),
        ).reset_index().rename(columns={"branching": "group_value"})
        tmp.insert(0, "dataset", "uav_reconstructed_by_branching")
        group_frames.append(tmp)
    if not syn_rows.empty:
        tmp = syn_rows.groupby(["n_nodes", "synthetic_width"]).agg(
            n_components=("n_nodes", "size"),
            median_peos=("recursive_complete_peos", "median"),
            median_recursive_runtime_s=("recursive_runtime_median_s", "median"),
            median_dp_runtime_all_pairs_s=("dp_runtime_all_pairs_median_s", "median"),
            median_speedup=("recursive_to_dp_speedup", "median"),
            median_recursive_prefix_nodes=("recursive_prefix_nodes", "median"),
            median_dp_unique_states=("dp_total_unique_states_over_pairs", "median"),
        ).reset_index().rename(columns={"n_nodes": "group_value", "synthetic_width": "clique_width"})
        tmp.insert(0, "dataset", "synthetic_ktree_by_size_width")
        group_frames.append(tmp)
    if group_frames:
        pd.concat(group_frames, ignore_index=True, sort=False).to_csv(scaling_path, index=False)
    print(f"\nSaved:\n  {component_path}\n  {pair_path}")
    if group_frames:
        print(f"  {scaling_path}")
    print("BENCHMARK COMPLETED.")


if __name__ == "__main__":
    main()
