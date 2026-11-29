#!/usr/bin/env python3
"""Unified all-pairs benchmark: production DP vs recursive PEO vs Chandran CAT.

All three methods receive exactly the same chordal graph and all unordered
vertex pairs. Existing Stage11 files are not modified. Timings are repeated
for completed methods; capped/timeout enumeration attempts are recorded as
censored and are never used to compute speedups.
"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import signal
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from benchmark_chandran_peo_vs_dp import Cap, Timeout, build_graph, run_limited
from chandran_peo import ChandranPEOGenerator
from direction_support_instrumented import pair_direction_support_dp


def is_simplicial(v, remaining, adjacency):
    nbrs = adjacency[v] & remaining
    return all(adjacency[a] >= {b} for a, b in itertools.combinations(nbrs, 2))


def recursive_all_pair_supports(G: nx.Graph, max_peos: int, stats_out=None):
    nodes = tuple(sorted(G.nodes()))
    adjacency = {v: set(G.neighbors(v)) for v in nodes}
    pairs = tuple(itertools.combinations(nodes, 2))
    supports = {p: set() for p in pairs}
    chosen_counts = {}
    stats = stats_out if stats_out is not None else {}
    stats.clear()
    stats.update({
        "prefix_nodes": 0,
        "candidate_checks": 0,
        "valid_branches": 0,
        "complete_peos": 0,
        "max_depth": 0,
    })

    def visit(remaining, eliminated, depth):
        stats["prefix_nodes"] += 1
        stats["max_depth"] = max(stats["max_depth"], depth)
        if not remaining:
            if stats["complete_peos"] >= max_peos:
                raise Cap(f"recursive PEO output cap {max_peos}")
            stats["complete_peos"] += 1
            for u, v in pairs:
                supports[(u, v)].add((chosen_counts[u], chosen_counts[v]))
            return

        simplicial = []
        for w in sorted(remaining):
            stats["candidate_checks"] += 1
            if is_simplicial(w, remaining, adjacency):
                simplicial.append(w)

        for w in simplicial:
            stats["valid_branches"] += 1
            chosen_counts[w] = len(adjacency[w] & eliminated)
            visit(remaining - {w}, eliminated | {w}, depth + 1)
            del chosen_counts[w]

    visit(set(nodes), set(), 0)
    return {"supports": supports, **stats}


def direction_counts(peo, nodes, edges):
    pos = {v: i for i, v in enumerate(peo)}
    x = {v: 0 for v in nodes}
    for u, v in edges:
        if pos[u] < pos[v]:
            x[v] += 1
        else:
            x[u] += 1
    return x


def chandran_all_pair_supports_instrumented(G: nx.Graph, max_peos: int, stats_out=None):
    nodes = tuple(sorted(G.nodes()))
    edges = tuple(sorted(tuple(sorted(e)) for e in G.edges()))
    pairs = tuple(itertools.combinations(nodes, 2))
    supports = {p: set() for p in pairs}

    t_init = time.perf_counter()
    gen = ChandranPEOGenerator(nodes, edges)
    init_time = time.perf_counter() - t_init
    iterator = iter(gen)

    stats = stats_out if stats_out is not None else {}
    stats.clear()
    stats.update({"init_time_s": init_time, "peo_count": 0, "pair_support_updates": 0,
                  "generator_next_time_s": 0.0, "support_update_time_s": 0.0})
    peo_count = 0
    pair_updates = 0
    generator_next_time = 0.0
    support_update_time = 0.0
    previous_x = None
    while True:
        t_gen = time.perf_counter()
        try:
            peo = next(iterator)
        except StopIteration:
            generator_next_time += time.perf_counter() - t_gen
            stats["generator_next_time_s"] = generator_next_time
            break
        generator_next_time += time.perf_counter() - t_gen
        stats["generator_next_time_s"] = generator_next_time

        if peo_count >= max_peos:
            raise Cap(f"Chandran PEO output cap {max_peos}")
        peo_count += 1
        stats["peo_count"] = peo_count

        t_update = time.perf_counter()
        x = direction_counts(peo, nodes, edges)
        if previous_x is None:
            touched = pairs
        else:
            changed = [v for v in nodes if x[v] != previous_x[v]]
            touched_set = set()
            for w in changed:
                for z in nodes:
                    if z == w:
                        continue
                    touched_set.add((w, z) if w < z else (z, w))
            touched = tuple(touched_set)
        for u, v in touched:
            supports[(u, v)].add((x[u], x[v]))
            pair_updates += 1
        previous_x = x
        support_update_time += time.perf_counter() - t_update
        stats["pair_support_updates"] = pair_updates
        stats["support_update_time_s"] = support_update_time

    return {
        "supports": supports,
        "peo_count": peo_count,
        "pair_support_updates": pair_updates,
        "init_time_s": init_time,
        "generator_next_time_s": generator_next_time,
        "support_update_time_s": support_update_time,
    }


def dp_all_pair_supports_instrumented(G: nx.Graph, stats_out=None):
    nodes = tuple(sorted(G.nodes()))
    edges = tuple(sorted(tuple(sorted(e)) for e in G.edges()))
    pairs = tuple(itertools.combinations(nodes, 2))
    supports = {}
    total_states = total_transition_candidates = total_merged = 0
    max_states = max_layer_states = 0
    partial = stats_out if stats_out is not None else {}
    partial.clear()
    for pair in pairs:
        raw, stats = pair_direction_support_dp(nodes, edges, pair, return_stats=True)
        supports[pair] = {tuple(x) for x in raw}
        total_states += stats["unique_states"]
        total_transition_candidates += stats["transition_candidates"]
        total_merged += stats["merged_transitions"]
        max_states = max(max_states, stats["unique_states"])
        max_layer_states = max(max_layer_states, stats["max_layer_states"])
        partial.update({"pairs_completed": len(supports), "dp_unique_states_sum": total_states,
                        "dp_transition_candidates_sum": total_transition_candidates,
                        "dp_merged_transitions_sum": total_merged, "dp_max_pair_unique_states": max_states,
                        "dp_max_pair_layer_states": max_layer_states})
    return {
        "supports": supports,
        "dp_unique_states_sum": total_states,
        "dp_transition_candidates_sum": total_transition_candidates,
        "dp_merged_transitions_sum": total_merged,
        "dp_max_pair_unique_states": max_states,
        "dp_max_pair_layer_states": max_layer_states,
    }


def repeated_measure(fn, timeout_s, repeats):
    times = []
    last_result = None
    status = "ok"
    peak = None
    for _ in range(repeats):
        result, elapsed, this_status, _ = run_limited(fn, timeout_s, False)
        if this_status != "ok":
            status = this_status
            if not times:
                times.append(elapsed)
            break
        times.append(elapsed)
        last_result = result
    if status == "ok":
        q1, q3 = np.quantile(times, [0.25, 0.75])
        p90 = float(np.quantile(times, 0.90))
        med = statistics.median(times)
        iqr = float(q3 - q1)
    else:
        med = iqr = p90 = float("nan")
    return last_result, status, times, med, iqr, p90, peak


def memory_measure(fn, timeout_s):
    result, elapsed, status, peak = run_limited(fn, timeout_s, True)
    return status, peak


def make_instances(sizes, families, split_cores, widths):
    out = []
    for n in sizes:
        for family in families:
            params = [None] if family in ("complete", "star") else (
                split_cores if family == "split" else widths
            )
            for p in params:
                if p is not None and not 1 <= p < n:
                    continue
                G = build_graph(family, n, p)
                key = f"fixed:{family}:n{n}:p{p}"
                out.append((key, family, p, n, G))
    return out


def env_text():
    try:
        import psutil
        ram = psutil.virtual_memory().total
    except Exception:
        ram = "unavailable"
    return "\n".join([
        f"timestamp_utc={datetime.now(timezone.utc).isoformat()}",
        f"python={sys.version}",
        f"platform={platform.platform()}",
        f"processor={platform.processor()}",
        f"cpu_count={__import__('os').cpu_count()}",
        f"ram_bytes={ram}",
        f"networkx={nx.__version__}",
        f"numpy={np.__version__}",
        f"pandas={pd.__version__}",
    ]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="8,10,12")
    ap.add_argument("--families", default="complete,star,split,clique_chain")
    ap.add_argument("--split-cores", default="2,3,4")
    ap.add_argument("--widths", default="1,2,3")
    ap.add_argument("--max-peos", type=int, default=2_000_000)
    ap.add_argument("--dp-timeout", type=float, default=300)
    ap.add_argument("--peo-timeout", type=float, default=180)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--checkpoint-every", type=int, default=5)
    ap.add_argument("--outdir", default="data/algorithm_benchmark_stage13/three_way_fixed_n8_n12_20261127")
    ap.add_argument("--rerun-existing", action="store_true")
    args = ap.parse_args()
    if args.repeats < 1 or args.checkpoint_every < 1:
        raise ValueError("repeats and checkpoint-every must be positive")

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "run_summary.csv"
    pair_path = out / "pair_checks.csv"
    manifest_path = out / "instance_manifest.csv"
    aggregate_path = out / "aggregate.csv"
    log_path = out / "run.log"
    (out / "environment.txt").write_text(env_text(), encoding="utf-8")
    (out / "experiment_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    (out / "README.md").write_text(
        "# Three-way all-pairs support benchmark\n\n"
        "Compares production target-pair DP, recursive simplicial-vertex PEO enumeration, "
        "and the direct Python Chandran/GenPEO CAT-style generator on identical fixed chordal graphs.\n\n"
        "All methods compute support for every unordered vertex pair. DP runs once per pair; "
        "the two enumerators share each PEO traversal across all pairs. Completed support sets "
        "are compared exactly against DP. Capped and timed-out runs are censored and excluded "
        "from speedup calculations.\n\n"
        "The Chandran implementation is the project's direct Python GenPEO/adjacent-transposition "
        "implementation, not the original authors' optimized code and not a claim of their full "
        "linear-time clique-tree initialization. Its initialization, generator-next, and support-update "
        "times are reported separately.\n\n"
        "Memory fields are tracemalloc Python-allocation peaks on representative clique-chain "
        "instances only; they are not total process RSS.\n",
        encoding="utf-8"
    )

    instances = make_instances(
        [int(x) for x in args.sizes.split(",")],
        [x.strip() for x in args.families.split(",") if x.strip()],
        [int(x) for x in args.split_cores.split(",")],
        [int(x) for x in args.widths.split(",")],
    )
    manifest = []
    for key, fam, p, n, G in instances:
        manifest.append({
            "key": key, "family": fam, "parameter": p, "n": n,
            "m": G.number_of_edges(), "n_pairs": n * (n - 1) // 2,
            "chordal": nx.is_chordal(G),
        })
    pd.DataFrame(manifest).to_csv(manifest_path, index=False)

    rows = []
    pair_rows = []
    if summary_path.exists() and not args.rerun_existing:
        rows = pd.read_csv(summary_path).to_dict("records")
        if pair_path.exists():
            pair_rows = pd.read_csv(pair_path).to_dict("records")
    completed_keys = {r["key"] for r in rows}

    def log(msg):
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log("=" * 88)
    log("THREE-WAY ALL-PAIRS SUPPORT BENCHMARK")
    log(f"instances={len(instances)} repeats={args.repeats} max_peos={args.max_peos}")
    log(f"dp_timeout={args.dp_timeout}s peo_timeout={args.peo_timeout}s")

    pending = 0
    for index, (key, family, parameter, n, G) in enumerate(instances, 1):
        if key in completed_keys and not args.rerun_existing:
            continue
        if not nx.is_chordal(G):
            raise RuntimeError(f"Non-chordal graph generated: {key}")
        log(f"\n[{index}/{len(instances)}] {key} n={n} m={G.number_of_edges()}")

        dp_metrics, rec_metrics, cha_metrics = {}, {}, {}
        dp_fn = lambda G=G: dp_all_pair_supports_instrumented(G, dp_metrics)
        rec_fn = lambda G=G: recursive_all_pair_supports(G, args.max_peos, rec_metrics)
        cha_fn = lambda G=G: chandran_all_pair_supports_instrumented(G, args.max_peos, cha_metrics)

        dp_res, dp_status, dp_times, dp_med, dp_iqr, dp_p90, _ = repeated_measure(
            dp_fn, args.dp_timeout, args.repeats
        )
        rec_res, rec_status, rec_times, rec_med, rec_iqr, rec_p90, _ = repeated_measure(
            rec_fn, args.peo_timeout, args.repeats
        )
        cha_res, cha_status, cha_times, cha_med, cha_iqr, cha_p90, _ = repeated_measure(
            cha_fn, args.peo_timeout, args.repeats
        )

        # Tracemalloc is deliberately measured separately from wall-clock timings.
        memory_sample = family == "clique_chain" and parameter == 1
        mem = {}
        if memory_sample:
            for name, fn, timeout in (
                ("dp", dp_fn, args.dp_timeout),
                ("recursive", rec_fn, args.peo_timeout),
                ("chandran", cha_fn, args.peo_timeout),
            ):
                ms, peak = memory_measure(fn, timeout)
                mem[f"{name}_memory_status"] = ms
                mem[f"{name}_peak_tracemalloc_bytes"] = peak

        mismatch_rec = mismatch_cha = None
        triple_exact = None
        peo_count_equal = None
        if dp_status == rec_status == cha_status == "ok":
            bad_rec = [p for p in dp_res["supports"] if dp_res["supports"][p] != rec_res["supports"][p]]
            bad_cha = [p for p in dp_res["supports"] if dp_res["supports"][p] != cha_res["supports"][p]]
            mismatch_rec, mismatch_cha = len(bad_rec), len(bad_cha)
            peo_count_equal = rec_res["complete_peos"] == cha_res["peo_count"]
            triple_exact = mismatch_rec == 0 and mismatch_cha == 0
            for u, v in dp_res["supports"]:
                pair_rows.append({
                    "key": key, "u": u, "v": v,
                    "dp_support_size": len(dp_res["supports"][(u, v)]),
                    "recursive_support_size": len(rec_res["supports"][(u, v)]),
                    "chandran_support_size": len(cha_res["supports"][(u, v)]),
                    "recursive_matches_dp": dp_res["supports"][(u, v)] == rec_res["supports"][(u, v)],
                    "chandran_matches_dp": dp_res["supports"][(u, v)] == cha_res["supports"][(u, v)],
                    "recursive_matches_chandran": rec_res["supports"][(u, v)] == cha_res["supports"][(u, v)],
                })

        row = {
            "key": key, "family": family, "parameter": parameter,
            "n": n, "m": G.number_of_edges(), "n_pairs": n * (n - 1) // 2,
            "dp_status": dp_status, "dp_runtime_median_s": dp_med,
            "dp_runtime_iqr_s": dp_iqr, "dp_runtime_p90_s": dp_p90,
            "dp_unique_states_sum": dp_res["dp_unique_states_sum"] if dp_res else dp_metrics.get("dp_unique_states_sum", np.nan),
            "dp_transition_candidates_sum": dp_res["dp_transition_candidates_sum"] if dp_res else dp_metrics.get("dp_transition_candidates_sum", np.nan),
            "dp_merged_transitions_sum": dp_res["dp_merged_transitions_sum"] if dp_res else dp_metrics.get("dp_merged_transitions_sum", np.nan),
            "dp_max_pair_unique_states": dp_res["dp_max_pair_unique_states"] if dp_res else dp_metrics.get("dp_max_pair_unique_states", np.nan),
            "recursive_status": rec_status, "recursive_runtime_median_s": rec_med,
            "recursive_runtime_iqr_s": rec_iqr, "recursive_runtime_p90_s": rec_p90,
            "recursive_peo_count": rec_res["complete_peos"] if rec_res else rec_metrics.get("complete_peos", np.nan),
            "recursive_prefix_nodes": rec_res["prefix_nodes"] if rec_res else rec_metrics.get("prefix_nodes", np.nan),
            "recursive_candidate_checks": rec_res["candidate_checks"] if rec_res else rec_metrics.get("candidate_checks", np.nan),
            "recursive_valid_branches": rec_res["valid_branches"] if rec_res else rec_metrics.get("valid_branches", np.nan),
            "chandran_status": cha_status, "chandran_runtime_median_s": cha_med,
            "chandran_runtime_iqr_s": cha_iqr, "chandran_runtime_p90_s": cha_p90,
            "chandran_peo_count": cha_res["peo_count"] if cha_res else cha_metrics.get("peo_count", np.nan),
            "chandran_pair_support_updates": cha_res["pair_support_updates"] if cha_res else cha_metrics.get("pair_support_updates", np.nan),
            "chandran_init_time_s": cha_res["init_time_s"] if cha_res else cha_metrics.get("init_time_s", np.nan),
            "chandran_generator_next_time_s": cha_res["generator_next_time_s"] if cha_res else cha_metrics.get("generator_next_time_s", np.nan),
            "chandran_support_update_time_s": cha_res["support_update_time_s"] if cha_res else cha_metrics.get("support_update_time_s", np.nan),
            "recursive_mismatch_pairs": mismatch_rec,
            "chandran_mismatch_pairs": mismatch_cha,
            "triple_support_exact": triple_exact,
            "recursive_chandran_peo_count_equal": peo_count_equal,
            "dp_runtime_repeats_json": json.dumps(dp_times),
            "recursive_runtime_repeats_json": json.dumps(rec_times),
            "chandran_runtime_repeats_json": json.dumps(cha_times),
            "memory_sample": memory_sample,
            **mem,
        }
        rows.append(row)
        completed_keys.add(key)
        pending += 1

        log(
            f"  DP={dp_status} {dp_med:.4f}s; Recursive={rec_status} {rec_med:.4f}s "
            f"PEOs={row['recursive_peo_count']}; Chandran={cha_status} {cha_med:.4f}s "
            f"PEOs={row['chandran_peo_count']}; triple_exact={triple_exact}"
        )
        if pending >= args.checkpoint_every or index == len(instances):
            pd.DataFrame(rows).to_csv(summary_path, index=False)
            pd.DataFrame(pair_rows).to_csv(pair_path, index=False)
            pending = 0
            log(f"[checkpoint] saved {len(rows)} instances")

    # Final save and grouped summary. Speedups are computed only on triple-complete rows.
    summary = pd.DataFrame(rows)
    summary.to_csv(summary_path, index=False)
    pd.DataFrame(pair_rows).to_csv(pair_path, index=False)
    complete = summary[
        (summary["dp_status"] == "ok")
        & (summary["recursive_status"] == "ok")
        & (summary["chandran_status"] == "ok")
        & (summary["triple_support_exact"] == True)
    ].copy()
    if not complete.empty:
        complete["recursive_over_dp"] = complete["recursive_runtime_median_s"] / complete["dp_runtime_median_s"]
        complete["chandran_over_dp"] = complete["chandran_runtime_median_s"] / complete["dp_runtime_median_s"]
        complete["chandran_over_recursive"] = complete["chandran_runtime_median_s"] / complete["recursive_runtime_median_s"]
    else:
        complete["recursive_over_dp"] = []
        complete["chandran_over_dp"] = []
        complete["chandran_over_recursive"] = []

    aggregate = summary.groupby(["family", "parameter", "n"], dropna=False).agg(
        instances=("key", "nunique"),
        dp_completed=("dp_status", lambda s: int((s == "ok").sum())),
        recursive_completed=("recursive_status", lambda s: int((s == "ok").sum())),
        chandran_completed=("chandran_status", lambda s: int((s == "ok").sum())),
        triple_exact=("triple_support_exact", lambda s: int((s == True).sum())),
    ).reset_index()
    triple = summary[
        (summary["dp_status"] == "ok")
        & (summary["recursive_status"] == "ok")
        & (summary["chandran_status"] == "ok")
        & (summary["triple_support_exact"] == True)
    ].copy()
    if not triple.empty:
        triple["recursive_over_dp"] = triple["recursive_runtime_median_s"] / triple["dp_runtime_median_s"]
        triple["chandran_over_dp"] = triple["chandran_runtime_median_s"] / triple["dp_runtime_median_s"]
        triple["chandran_over_recursive"] = triple["chandran_runtime_median_s"] / triple["recursive_runtime_median_s"]
        t_agg = triple.groupby(["family", "parameter", "n"], dropna=False).agg(
            triple_dp_median_s=("dp_runtime_median_s", "median"),
            triple_recursive_median_s=("recursive_runtime_median_s", "median"),
            triple_chandran_median_s=("chandran_runtime_median_s", "median"),
            median_recursive_over_dp=("recursive_over_dp", "median"),
            median_chandran_over_dp=("chandran_over_dp", "median"),
            median_chandran_over_recursive=("chandran_over_recursive", "median"),
        ).reset_index()
        aggregate = aggregate.merge(t_agg, on=["family", "parameter", "n"], how="left")
    aggregate.to_csv(aggregate_path, index=False)

    log("\nFINAL STATUS COUNTS")
    log(summary[["dp_status", "recursive_status", "chandran_status"]].to_string(index=False))
    log(f"Triple exact instances: {int((summary['triple_support_exact'] == True).sum())}/{len(summary)}")
    log(f"Output: {out.resolve()}")


if __name__ == "__main__":
    main()
