#!/usr/bin/env python3
"""Stage 12 full PEO-set and all-pairs support equivalence audit.

Runs the legacy and clique-tree-initialized Chandran generators on the exact
77-instance Stage 12 cohort. Does not modify Stage 11 outputs.

A result is PASS_EXACT only if both generators finish below the PEO cap and
wall-clock limit, produce the same complete PEO set, and produce identical
all-pairs support sets.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import signal
import time
from pathlib import Path

from chandran_peo import iter_chandran_peos
from chandran_peo_cliquetree import iter_cliquetree_chandran_peos
from benchmark_chandran_peo_vs_dp import build_graph
from benchmark_chandran_random_ktree import random_growth_ktree


class AuditTimeout(RuntimeError):
    pass


class AuditCap(RuntimeError):
    pass


def _alarm_handler(signum, frame):
    raise AuditTimeout("wall_clock_timeout")


def valid_peo(G, order):
    if len(order) != len(G) or len(set(order)) != len(G):
        return False
    pos = {v: i for i, v in enumerate(order)}
    for v in G:
        later = [u for u in G[v] if pos[u] > pos[v]]
        for a, b in itertools.combinations(later, 2):
            if not G.has_edge(a, b):
                return False
    return True


def support_signature(order, nodes, edges):
    """Return outward-neighbor counts, with later endpoint as edge tail."""
    pos = {v: i for i, v in enumerate(order)}
    x = {v: 0 for v in nodes}
    for u, v in edges:
        if pos[u] < pos[v]:
            x[v] += 1
        else:
            x[u] += 1
    return x


def run_one_generator(G, generator_fn, max_peos, timeout_s, check_validity):
    nodes = tuple(sorted(G.nodes()))
    edges = tuple(sorted(tuple(sorted(e)) for e in G.edges()))
    pairs = tuple(itertools.combinations(nodes, 2))
    peo_set = set()
    supports = {pair: set() for pair in pairs}
    emitted = 0
    invalid = 0
    duplicates = 0
    status = "ok"
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    t0 = time.perf_counter()
    try:
        for order in generator_fn(nodes, edges):
            if emitted >= max_peos:
                raise AuditCap(f"peo_cap_{max_peos}")
            emitted += 1
            order = tuple(order)
            if check_validity and not valid_peo(G, order):
                invalid += 1
                raise RuntimeError("invalid_peo_emitted")
            # All Stage 12 vertex IDs are 0..13; bytes stores each PEO
            # much more compactly than a Python tuple of Python integers.
            encoded_order = bytes(order)
            if encoded_order in peo_set:
                duplicates += 1
            peo_set.add(encoded_order)
            x = support_signature(order, nodes, edges)
            for u, v in pairs:
                supports[(u, v)].add((x[u], x[v]))
    except AuditTimeout:
        status = "timeout"
    except AuditCap as exc:
        status = f"capped:{exc}"
    except Exception as exc:
        status = f"error:{type(exc).__name__}:{exc}"
    finally:
        elapsed = time.perf_counter() - t0
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)

    complete = status == "ok"
    return {
        "status": status,
        "complete": complete,
        "elapsed_s": elapsed,
        "emitted_peos": emitted,
        "unique_peos": len(peo_set),
        "duplicate_peos": duplicates,
        "invalid_peos": invalid,
        "peo_set": peo_set if complete else None,
        "supports": supports if complete else None,
    }


def build_instances():
    instances = []
    for n in (8, 10, 12, 14):
        for fam in ("complete", "star", "split", "clique_chain"):
            params = [None] if fam in ("complete", "star") else (
                [2, 3, 4] if fam == "split" else [1, 2, 3]
            )
            for p in params:
                if p is not None and not 1 <= p < n:
                    continue
                instances.append((f"fixed:{fam}:n{n}:p{p}", build_graph(fam, n, p)))
    for n in (8, 10, 12):
        for k in (1, 2, 3):
            for seed in range(20261101, 20261106):
                G = random_growth_ktree(n, k, seed)
                instances.append((f"random_ktree:n{n}:k{k}:seed{seed}", G))
    return instances


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-peos", type=int, default=2_000_000)
    ap.add_argument("--timeout", type=float, default=180.0,
                    help="wall-clock limit per generator per instance")
    ap.add_argument("--outdir", default="data/algorithm_benchmark_stage12/full_support_audit")
    ap.add_argument("--check-validity", action="store_true")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "instance_summary.csv"
    pair_path = out / "pair_supports.csv"
    log_path = out / "audit_log.txt"

    summary_rows = []
    pair_rows = []
    log_lines = []
    instances = build_instances()
    print(f"Instances: {len(instances)}; max_peos={args.max_peos}; timeout={args.timeout}s")

    for idx, (key, G) in enumerate(instances, 1):
        print(f"[{idx}/{len(instances)}] {key}", flush=True)
        t0 = time.perf_counter()
        old = run_one_generator(
            G, iter_chandran_peos, args.max_peos, args.timeout, args.check_validity
        )
        tree = run_one_generator(
            G, iter_cliquetree_chandran_peos, args.max_peos, args.timeout, args.check_validity
        )

        set_match = ""
        support_match = ""
        status = "INCOMPLETE"
        support_mismatch_pairs = ""
        if old["complete"] and tree["complete"]:
            set_match = old["peo_set"] == tree["peo_set"]
            mismatches = []
            for pair in itertools.combinations(sorted(G.nodes()), 2):
                a = old["supports"][pair]
                b = tree["supports"][pair]
                if a != b:
                    mismatches.append(pair)
                pair_rows.append({
                    "key": key, "u": pair[0], "v": pair[1],
                    "old_support_size": len(a), "tree_support_size": len(b),
                    "support_equal": a == b,
                    "old_supports_json": json.dumps(sorted(a)),
                    "tree_supports_json": json.dumps(sorted(b)),
                })
            support_match = len(mismatches) == 0
            support_mismatch_pairs = json.dumps(mismatches)
            if not set_match:
                status = "FAIL_SET"
            elif not support_match:
                status = "FAIL_SUPPORT"
            elif old["invalid_peos"] or tree["invalid_peos"]:
                status = "FAIL_INVALID_PEO"
            else:
                status = "PASS_EXACT"

        row = {
            "key": key, "n": len(G), "m": G.number_of_edges(),
            "old_status": old["status"], "tree_status": tree["status"],
            "old_elapsed_s": old["elapsed_s"], "tree_elapsed_s": tree["elapsed_s"],
            "old_emitted_peos": old["emitted_peos"],
            "tree_emitted_peos": tree["emitted_peos"],
            "old_unique_peos": old["unique_peos"],
            "tree_unique_peos": tree["unique_peos"],
            "old_duplicate_peos": old["duplicate_peos"],
            "tree_duplicate_peos": tree["duplicate_peos"],
            "old_invalid_peos": old["invalid_peos"],
            "tree_invalid_peos": tree["invalid_peos"],
            "complete_peo_set_equal": set_match,
            "all_pair_supports_equal": support_match,
            "support_mismatch_pairs": support_mismatch_pairs,
            "audit_status": status,
            "wall_elapsed_s": time.perf_counter() - t0,
        }
        summary_rows.append(row)
        log_lines.append(json.dumps(row, ensure_ascii=False))
        print(
            f"  old={old['status']} ({old['emitted_peos']} emitted), "
            f"tree={tree['status']} ({tree['emitted_peos']} emitted), "
            f"result={status}",
            flush=True,
        )

        # Checkpoint after every instance so interrupted runs retain completed work.
        with summary_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
        if pair_rows:
            with pair_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
                w.writeheader()
                w.writerows(pair_rows)
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    counts = {}
    for r in summary_rows:
        counts[r["audit_status"]] = counts.get(r["audit_status"], 0) + 1
    report = [
        "STAGE 12 FULL SUPPORT EQUIVALENCE AUDIT",
        f"instances={len(summary_rows)}",
        f"status_counts={json.dumps(counts, sort_keys=True)}",
        f"max_peos={args.max_peos}",
        f"timeout_per_generator_s={args.timeout}",
        "PASS_EXACT requires complete PEO-set equality and all-pairs support equality.",
        "CAPPED/TIMEOUT/ERROR are incomplete and are not counted as passes.",
    ]
    (out / "audit_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
