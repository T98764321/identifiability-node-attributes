#!/usr/bin/env python3
"""
Exhaustive small-chordal-graph study of joint PEO outward-count supports.

For each connected labeled chordal graph on n <= max_n vertices and each
unordered target pair (u,v), compute X_uv exactly using the paper's
(S,p,q) target-pair DP. Then record row/column convexity, row lengths,
boundary functions, and discrete second differences.

No per-instance disk writes: all outputs are written in batches at the end.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

def is_connected(adj, n):
    seen = 1
    frontier = 1
    while frontier:
        bit = frontier & -frontier
        frontier ^= bit
        v = bit.bit_length() - 1
        new = adj[v] & ~seen
        seen |= new
        frontier |= new
    return seen == (1 << n) - 1

def is_chordal(adj, n):
    # Maximum Cardinality Search; a graph is chordal iff every vertex's
    # earlier-numbered neighbors in the resulting MCS order form a clique.
    weights = [0] * n
    selected = [False] * n
    order = []
    for _ in range(n):
        candidates = [v for v in range(n) if not selected[v]]
        v = max(candidates, key=lambda z: (weights[z], -z))
        selected[v] = True
        order.append(v)
        x = adj[v]
        while x:
            bit = x & -x
            x ^= bit
            w = bit.bit_length() - 1
            if not selected[w]:
                weights[w] += 1
    pos = {v: i for i, v in enumerate(order)}
    for v in range(n):
        earlier = [w for w in range(n) if (adj[v] >> w) & 1 and pos[w] < pos[v]]
        if len(earlier) <= 1:
            continue
        parent = max(earlier, key=lambda w: pos[w])
        for w in earlier:
            if w != parent and not ((adj[parent] >> w) & 1):
                return False
    return True

def pair_support(adj, n, u, v):
    full = (1 << n) - 1
    initial = (full, -1, -1)
    seen = {initial}
    stack = [initial]
    transitions = 0
    while stack:
        S, p, q = stack.pop()
        if S == 0:
            continue
        T = S
        while T:
            bit = T & -T
            T ^= bit
            w = bit.bit_length() - 1
            N = adj[w] & S
            # w is simplicial in the current induced graph H[S]
            x = N
            simplicial = True
            while x:
                b = x & -x
                x ^= b
                z = b.bit_length() - 1
                if (N ^ b) & ~adj[z]:
                    simplicial = False
                    break
            if not simplicial:
                continue
            r = (adj[w] & (full ^ S)).bit_count()
            nxt = (S ^ bit, r if w == u else p, r if w == v else q)
            transitions += 1
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    support = sorted((p, q) for S, p, q in seen if S == 0)
    if not support:
        raise RuntimeError("No terminal PEO state for a graph declared chordal")
    return support, len(seen), transitions

def convexity_profile(support):
    rows = defaultdict(set)
    cols = defaultdict(set)
    for p, q in support:
        rows[p].add(q)
        cols[q].add(p)
    row_ok = all(len(vals) == max(vals) - min(vals) + 1 for vals in rows.values())
    col_ok = all(len(vals) == max(vals) - min(vals) + 1 for vals in cols.values())
    row_lengths = [len(rows[p]) for p in sorted(rows)]
    col_lengths = [len(cols[q]) for q in sorted(cols)]
    L = {p: min(vals) for p, vals in rows.items()}
    U = {p: max(vals) for p, vals in rows.items()}
    def second_diffs(boundary):
        keys = sorted(boundary)
        if len(keys) < 3 or any(keys[i+1] != keys[i] + 1 for i in range(len(keys)-1)):
            return []
        vals = [boundary[k] for k in keys]
        return [vals[i+1] - 2*vals[i] + vals[i-1] for i in range(1, len(vals)-1)]
    return {
        "row_convex": row_ok, "column_convex": col_ok,
        "row_lengths": row_lengths, "column_lengths": col_lengths,
        "row_lower_boundary": L, "row_upper_boundary": U,
        "lower_second_differences": second_diffs(L),
        "upper_second_differences": second_diffs(U),
        "row_count": len(rows), "column_count": len(cols),
    }

def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-n", type=int, default=6)
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("data/joint_support_structure_experiment"))
    args = ap.parse_args()
    if args.min_n < 2 or args.max_n < args.min_n or args.max_n > 7:
        ap.error("Require 2 <= min-n <= max-n <= 7. n=7 may take substantially longer.")
    args.out.mkdir(parents=True, exist_ok=True)
    instance_rows, row_rows, counter_rows = [], [], []
    graph_counts = Counter()
    pair_counts = Counter()
    first_counterexample = {}
    t0 = time.time()

    for n in range(args.min_n, args.max_n + 1):
        edges = list(itertools.combinations(range(n), 2))
        total_graphs = 1 << len(edges)
        for mask in range(total_graphs):
            adj = [0] * n
            edge_list = []
            for k, (a, b) in enumerate(edges):
                if (mask >> k) & 1:
                    adj[a] |= 1 << b
                    adj[b] |= 1 << a
                    edge_list.append((a, b))
            if not is_connected(adj, n) or not is_chordal(adj, n):
                continue
            graph_counts[n] += 1
            graph_hash = hashlib.sha256(
                (str(n) + "|" + ";".join(f"{a}-{b}" for a,b in edge_list)).encode()
            ).hexdigest()
            m = len(edge_list)
            for u, v in itertools.combinations(range(n), 2):
                support, states, transitions = pair_support(adj, n, u, v)
                prof = convexity_profile(support)
                adjacent = bool((adj[u] >> v) & 1)
                typ = "adjacent" if adjacent else "nonadjacent"
                pair_counts[(n, typ, "pairs")] += 1
                pair_counts[(n, typ, "row_fail")] += not prof["row_convex"]
                pair_counts[(n, typ, "column_fail")] += not prof["column_convex"]
                pair_counts[(n, typ, "both_pass")] += prof["row_convex"] and prof["column_convex"]
                instance_rows.append({
                    "n": n, "m": m, "graph_hash": graph_hash,
                    "edges": ";".join(f"{a}-{b}" for a,b in edge_list),
                    "u": u, "v": v, "target_adjacency": typ,
                    "support_size": len(support),
                    "support": ";".join(f"{p}:{q}" for p,q in support),
                    "row_convex": prof["row_convex"],
                    "column_convex": prof["column_convex"],
                    "row_count": prof["row_count"],
                    "column_count": prof["column_count"],
                    "row_lengths": ";".join(map(str, prof["row_lengths"])),
                    "column_lengths": ";".join(map(str, prof["column_lengths"])),
                    "row_lower_boundary": json.dumps(prof["row_lower_boundary"], sort_keys=True),
                    "row_upper_boundary": json.dumps(prof["row_upper_boundary"], sort_keys=True),
                    "lower_second_differences": ";".join(map(str, prof["lower_second_differences"])),
                    "upper_second_differences": ";".join(map(str, prof["upper_second_differences"])),
                    "dp_states": states, "dp_transitions": transitions,
                })
                for p in sorted(prof["row_lower_boundary"]):
                    vals = sorted(q for pp,q in support if pp == p)
                    row_rows.append({
                        "n": n, "m": m, "graph_hash": graph_hash,
                        "u": u, "v": v, "target_adjacency": typ,
                        "p": p, "q_min": min(vals), "q_max": max(vals),
                        "row_length": len(vals),
                        "row_is_interval": len(vals) == max(vals)-min(vals)+1,
                        "q_values": ";".join(map(str, vals)),
                    })
                for kind, ok in (("row", prof["row_convex"]), ("column", prof["column_convex"])):
                    if not ok:
                        key = (n, typ, kind)
                        if key not in first_counterexample:
                            first_counterexample[key] = {
                                "n": n, "m": m, "graph_hash": graph_hash,
                                "edges": ";".join(f"{a}-{b}" for a,b in edge_list),
                                "u": u, "v": v, "target_adjacency": typ,
                                "failed_property": kind,
                                "support": ";".join(f"{p}:{q}" for p,q in support),
                                "row_lengths": ";".join(map(str, prof["row_lengths"])),
                                "row_lower_boundary": json.dumps(prof["row_lower_boundary"], sort_keys=True),
                                "row_upper_boundary": json.dumps(prof["row_upper_boundary"], sort_keys=True),
                            }

    for key, row in sorted(first_counterexample.items()):
        counter_rows.append(row)
    write_csv(args.out / "instance_pair_summary.csv", instance_rows)
    write_csv(args.out / "row_level_statistics.csv", row_rows)
    write_csv(args.out / "minimal_counterexamples.csv", counter_rows)

    aggregate = []
    for key in sorted(pair_counts):
        n, typ, metric = key
        aggregate.append({"n": n, "target_adjacency": typ, "metric": metric, "count": pair_counts[key]})
    write_csv(args.out / "aggregate_counts.csv", aggregate)
    manifest = {
        "experiment": "exhaustive connected labeled chordal graphs; exact target-pair PEO DP",
        "min_n": args.min_n, "max_n": args.max_n,
        "graph_counts_by_n": {str(k): v for k,v in sorted(graph_counts.items())},
        "pair_count": len(instance_rows),
        "row_record_count": len(row_rows),
        "counterexample_categories": len(counter_rows),
        "elapsed_seconds": round(time.time()-t0, 3),
        "python": sys.version, "platform": platform.platform(),
        "algorithm": "DP states (remaining vertex mask, target-u outward count, target-v outward count); simplicial elimination transitions",
        "orientation_convention": "outward count equals number of target neighbors eliminated earlier",
        "outputs": ["instance_pair_summary.csv", "row_level_statistics.csv", "minimal_counterexamples.csv", "aggregate_counts.csv"],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print("\nAggregate counts:")
    for r in aggregate:
        print(r)
    print(f"\nWrote results to: {args.out.resolve()}")

if __name__ == "__main__":
    main()
