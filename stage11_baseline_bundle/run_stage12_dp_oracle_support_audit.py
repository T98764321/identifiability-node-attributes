#!/usr/bin/env python3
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
from direction_support_instrumented import pair_direction_support_dp


class Timeout(Exception):
    pass


def alarm_handler(signum, frame):
    raise Timeout("timeout")


def valid_peo(G, order):
    if len(order) != len(G) or set(order) != set(G.nodes()):
        return False
    if len(set(order)) != len(order):
        return False
    pos = {v: i for i, v in enumerate(order)}
    for v in G:
        later = [u for u in G[v] if pos[u] > pos[v]]
        for a, b in itertools.combinations(later, 2):
            if not G.has_edge(a, b):
                return False
    return True


def direction_counts(order, nodes, edges):
    pos = {v: i for i, v in enumerate(order)}
    x = dict.fromkeys(nodes, 0)
    for u, v in edges:
        if pos[u] < pos[v]:
            x[v] += 1
        else:
            x[u] += 1
    return x


def timed_call(fn, timeout):
    old = signal.signal(signal.SIGALRM, alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    t0 = time.perf_counter()
    try:
        result = fn()
        return result, "ok", time.perf_counter() - t0
    except Timeout:
        return None, "timeout", time.perf_counter() - t0
    except Exception as exc:
        return None, f"error:{type(exc).__name__}:{exc}", time.perf_counter() - t0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def build_instances():
    out = []
    for n in (8, 10, 12, 14):
        for fam in ("complete", "star", "split", "clique_chain"):
            params = [None] if fam in ("complete", "star") else (
                [2, 3, 4] if fam == "split" else [1, 2, 3]
            )
            for p in params:
                if p is not None and not 1 <= p < n:
                    continue
                out.append((f"fixed:{fam}:n{n}:p{p}", build_graph(fam, n, p)))

    for n in (8, 10, 12):
        for k in (1, 2, 3):
            for seed in range(20261101, 20261106):
                out.append((
                    f"random_ktree:n{n}:k{k}:seed{seed}",
                    random_growth_ktree(n, k, seed)
                ))

    # Stage12 extension: n=14 random k-trees, five new seeds.
    for n in (14,):
        for k in (1, 2, 3):
            for seed in range(20261201, 20261206):
                out.append((
                    f"random_ktree:n{n}:k{k}:seed{seed}",
                    random_growth_ktree(n, k, seed)
                ))
    return out


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dp_oracle(nodes, edges, pairs):
    oracle = {}
    stats_rows = []
    for i, (u, v) in enumerate(pairs, 1):
        support, stats = pair_direction_support_dp(
            nodes, edges, (u, v), return_stats=True
        )
        oracle[(u, v)] = set(support)
        stats_rows.append({
            "u": u, "v": v,
            "support_size": len(support),
            "unique_states": stats["unique_states"],
            "transition_candidates": stats["transition_candidates"],
            "merged_transitions": stats["merged_transitions"],
            "max_layer_states": stats["max_layer_states"],
        })
        if i % 20 == 0 or i == len(pairs):
            print(f"    DP pairs: {i}/{len(pairs)}", flush=True)
    return oracle, stats_rows


def audit_generator(G, generator, oracle, max_peos, timeout):
    nodes = tuple(sorted(G.nodes()))
    edges = tuple(sorted(tuple(sorted(e)) for e in G.edges()))
    pairs = tuple(itertools.combinations(nodes, 2))
    observed = {p: set() for p in pairs}
    completed = set()
    emitted = invalid = 0
    mismatch = None

    def run():
        nonlocal emitted, invalid, mismatch
        for raw_order in generator(nodes, edges):
            if emitted >= max_peos:
                return "capped"
            emitted += 1
            order = tuple(raw_order)

            if not valid_peo(G, order):
                invalid += 1
                return "invalid_peo"

            x = direction_counts(order, nodes, edges)
            for pair in pairs:
                value = (x[pair[0]], x[pair[1]])
                if value not in oracle[pair]:
                    mismatch = (pair, value)
                    return "outside_dp_oracle"
                observed[pair].add(value)
                if observed[pair] == oracle[pair]:
                    completed.add(pair)

            if len(completed) == len(pairs):
                return "support_complete"
        return "exhausted"

    result, status, elapsed = timed_call(run, timeout)
    if status == "ok":
        status = result

    missing_total = sum(
        len(oracle[p] - observed[p]) for p in pairs
    )
    pair_rows = [{
        "u": u,
        "v": v,
        "oracle_support_size": len(oracle[(u, v)]),
        "observed_support_size": len(observed[(u, v)]),
        "missing_count": len(oracle[(u, v)] - observed[(u, v)]),
        "support_equal": observed[(u, v)] == oracle[(u, v)],
        "oracle_supports": json.dumps(sorted(oracle[(u, v)])),
        "observed_supports": json.dumps(sorted(observed[(u, v)])),
        "missing_supports": json.dumps(sorted(oracle[(u, v)] - observed[(u, v)])),
    } for u, v in pairs]

    return {
        "status": status,
        "support_complete": len(completed) == len(pairs),
        "elapsed_s": elapsed,
        "emitted_peos": emitted,
        "invalid_peos": invalid,
        "completed_pairs": len(completed),
        "total_pairs": len(pairs),
        "missing_support_total": missing_total,
        "mismatch": repr(mismatch),
        "pair_rows": pair_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-peos", type=int, default=2_000_000)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--dp-timeout", type=float, default=900)
    ap.add_argument("--max-instances", type=int, default=0,
                    help="0 means all remaining instances")
    ap.add_argument("--include-keys", default="",
                    help="Comma-separated exact instance keys to include")
    ap.add_argument("--checkpoint-every", type=int, default=5)
    ap.add_argument("--outdir", default=(
        "data/algorithm_benchmark_stage12/dp_oracle_support_audit"
    ))
    ap.add_argument("--baseline-summary", default=(
        "data/algorithm_benchmark_stage12/full_support_audit/instance_summary.csv"
    ))
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "instance_summary.csv"
    pairs_path = out / "pair_supports.csv"
    dp_path = out / "dp_oracle_stats.csv"
    log_path = out / "audit_log.txt"

    baseline = read_csv(Path(args.baseline_summary))
    baseline_pass = {
        r["key"] for r in baseline
        if r.get("audit_status") == "PASS_EXACT"
    }

    summary_rows = read_csv(summary_path)
    # Skip only terminal outcomes. INCOMPLETE outcomes can be retried.
    terminal_statuses = {
        "SUPPORT_EXACT",
        "FAIL_SUPPORT_OUTSIDE_ORACLE",
        "FAIL_INVALID_PEO",
    }
    done = {
        r["key"] for r in summary_rows
        if r.get("audit_status") in terminal_statuses
    }
    pair_rows = read_csv(pairs_path)
    dp_rows = read_csv(dp_path)

    instances = build_instances()
    todo = [
        (key, G) for key, G in instances
        if key not in baseline_pass and key not in done
    ]

    if args.include_keys.strip():
        requested = {
            key.strip()
            for key in args.include_keys.split(",")
            if key.strip()
        }
        available = {key for key, _ in instances}
        unknown = requested - available
        if unknown:
            raise SystemExit(
                "Unknown instance keys: " + ", ".join(sorted(unknown))
            )
        todo = [(key, G) for key, G in todo if key in requested]

        already_done = requested & done
        baseline_done = requested & baseline_pass
        print("Requested keys:", len(requested))
        print("Already terminal:", len(already_done))
        print("Baseline PASS_EXACT:", len(baseline_done))

    if args.max_instances:
        todo = todo[:args.max_instances]

    print(f"Total instances: {len(instances)}")
    print(f"Previous PASS_EXACT skipped: {len(baseline_pass)}")
    print(f"Already audited here skipped: {len(done)}")
    print(f"Instances in this run: {len(todo)}")
    print(f"PEO cap={args.max_peos}; generator timeout={args.timeout}s")
    print(f"DP timeout={args.dp_timeout}s", flush=True)

    pending = 0
    log_lines = []

    for idx, (key, G) in enumerate(todo, 1):
        # Remove previous retryable rows before writing the new attempt.
        # Keep audit_log append-only as an execution history.
        summary_rows[:] = [r for r in summary_rows if r.get("key") != key]
        pair_rows[:] = [r for r in pair_rows if r.get("key") != key]
        dp_rows[:] = [r for r in dp_rows if r.get("key") != key]
        print(f"\n[{idx}/{len(todo)}] {key}", flush=True)
        nodes = tuple(sorted(G.nodes()))
        edges = tuple(sorted(tuple(sorted(e)) for e in G.edges()))
        pairs = tuple(itertools.combinations(nodes, 2))

        oracle, dp_status, dp_elapsed = timed_call(
            lambda: dp_oracle(nodes, edges, pairs),
            args.dp_timeout
        )

        if dp_status != "ok":
            row = {
                "key": key, "n": len(G), "m": G.number_of_edges(),
                "dp_status": dp_status, "dp_elapsed_s": dp_elapsed,
                "old_status": "not_run", "tree_status": "not_run",
                "old_emitted_peos": 0, "tree_emitted_peos": 0,
                "old_completed_pairs": 0, "tree_completed_pairs": 0,
                "total_pairs": len(pairs),
                "audit_status": "DP_ORACLE_INCOMPLETE",
            }
        else:
            oracle, stats = oracle
            dp_rows.extend({"key": key, **s} for s in stats)

            old = audit_generator(
                G, iter_chandran_peos, oracle, args.max_peos, args.timeout
            )
            tree = audit_generator(
                G, iter_cliquetree_chandran_peos,
                oracle, args.max_peos, args.timeout
            )

            pair_rows.extend(
                {"key": key, "generator": "old", **r}
                for r in old["pair_rows"]
            )
            pair_rows.extend(
                {"key": key, "generator": "cliquetree", **r}
                for r in tree["pair_rows"]
            )

            if old["support_complete"] and tree["support_complete"]:
                result = "SUPPORT_EXACT"
            elif old["status"] == "outside_dp_oracle" or tree["status"] == "outside_dp_oracle":
                result = "FAIL_SUPPORT_OUTSIDE_ORACLE"
            elif old["status"] == "invalid_peo" or tree["status"] == "invalid_peo":
                result = "FAIL_INVALID_PEO"
            else:
                result = "INCOMPLETE"

            row = {
                "key": key, "n": len(G), "m": G.number_of_edges(),
                "dp_status": "ok", "dp_elapsed_s": dp_elapsed,
                "old_status": old["status"],
                "tree_status": tree["status"],
                "old_emitted_peos": old["emitted_peos"],
                "tree_emitted_peos": tree["emitted_peos"],
                "old_elapsed_s": old["elapsed_s"],
                "tree_elapsed_s": tree["elapsed_s"],
                "old_completed_pairs": old["completed_pairs"],
                "tree_completed_pairs": tree["completed_pairs"],
                "total_pairs": len(pairs),
                "old_missing_support_total": old["missing_support_total"],
                "tree_missing_support_total": tree["missing_support_total"],
                "old_invalid_peos": old["invalid_peos"],
                "tree_invalid_peos": tree["invalid_peos"],
                "old_mismatch": old["mismatch"],
                "tree_mismatch": tree["mismatch"],
                "audit_status": result,
            }
            print(
                f"  DP={dp_elapsed:.2f}s; "
                f"old={old['status']} {old['completed_pairs']}/{len(pairs)} "
                f"({old['emitted_peos']} PEOs); "
                f"tree={tree['status']} {tree['completed_pairs']}/{len(pairs)} "
                f"({tree['emitted_peos']} PEOs); {result}",
                flush=True,
            )

        summary_rows.append(row)
        log_lines.append(json.dumps(row, ensure_ascii=False))
        pending += 1

        if pending >= args.checkpoint_every:
            write_csv(summary_path, summary_rows)
            write_csv(pairs_path, pair_rows)
            write_csv(dp_path, dp_rows)
            with log_path.open("a", encoding="utf-8") as f:
                f.write("\n".join(log_lines) + "\n")
            log_lines.clear()
            pending = 0
            print(f"  [checkpoint] saved {len(summary_rows)} instances", flush=True)

    # Final batch save.
    write_csv(summary_path, summary_rows)
    write_csv(pairs_path, pair_rows)
    write_csv(dp_path, dp_rows)
    if log_lines:
        with log_path.open("a", encoding="utf-8") as f:
            f.write("\n".join(log_lines) + "\n")

    print("\nFINAL STATUS COUNTS")
    counts = {}
    for r in summary_rows:
        counts[r["audit_status"]] = counts.get(r["audit_status"], 0) + 1
    print(json.dumps(counts, indent=2))
    print("Output:", out.resolve())


if __name__ == "__main__":
    main()
