#!/usr/bin/env python3
"""Verify graph-level deduplication for the Stage13 three-way fixed benchmark.

This is a metadata/graph-construction check only. It does NOT run DP, PEO
enumeration, or any benchmark. Run from the project root:

    python stage11_baseline_bundle/verify_stage13_graph_hash_dedup.py

The script rebuilds each named fixed graph through the same deterministic
build_graph() used by the Stage11/12/13 benchmark scripts, then hashes the
canonical node/edge representation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

from benchmark_chandran_peo_vs_dp import build_graph

ROOT = Path(__file__).resolve().parents[1]
STAGE13 = ROOT / "stage11_baseline_bundle/data/algorithm_benchmark_stage13/three_way_fixed_n8_n12_20261127"
STAGE11 = ROOT / "stage11_baseline_bundle/data/algorithm_benchmark_stage11/chandran_cross_size_n8_n14/combined_instance_summary.csv"
STAGE12_FULL = ROOT / "stage11_baseline_bundle/data/algorithm_benchmark_stage12/full_support_audit/instance_summary.csv"
STAGE12_DP = ROOT / "stage11_baseline_bundle/data/algorithm_benchmark_stage12/dp_oracle_support_audit_merged/instance_summary.csv"
OUT = STAGE13 / "graph_hash_dedup_report"


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def clean_param(value):
    if value is None:
        return None
    s = str(value).strip()
    if not s or s.lower() in {"none", "nan", "null"}:
        return None
    try:
        x = float(s)
        if x.is_integer():
            return int(x)
    except ValueError:
        pass
    return s


def key_from_stage11_row(row):
    family = str(row["family"]).strip()
    n = int(float(row["n"]))
    p = clean_param(row.get("parameter"))
    return f"fixed:{family}:n{n}:p{p}"


def graph_from_key(key):
    m = re.fullmatch(r"fixed:([^:]+):n(\d+):p([^:]+)", key)
    if not m:
        raise ValueError(f"Unsupported fixed-graph key: {key}")
    family, n_s, p_s = m.groups()
    n = int(n_s)
    p = clean_param(p_s)
    G = build_graph(family, n, p)
    nodes = sorted(G.nodes())
    edges = sorted([list(e) for e in (tuple(sorted(x)) for x in G.edges())])
    payload = json.dumps(
        {"nodes": nodes, "edges": edges},
        sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return G, hashlib.sha256(payload).hexdigest()


def add_rows(out, cohort, keys):
    for key in sorted(set(keys)):
        G, digest = graph_from_key(key)
        out.append({
            "cohort": cohort,
            "key": key,
            "n": G.number_of_nodes(),
            "m": G.number_of_edges(),
            "sha256_nodes_edges": digest,
        })


def main():
    stage13_rows = read_csv(STAGE13 / "instance_manifest.csv")
    if not stage13_rows:
        raise FileNotFoundError(f"Missing Stage13 instance manifest: {STAGE13 / 'instance_manifest.csv'}")
    stage13_keys = [r["key"] for r in stage13_rows]

    stage11_rows = read_csv(STAGE11)
    if not stage11_rows:
        raise FileNotFoundError(f"Missing Stage11 canonical summary: {STAGE11}")
    stage11_keys = [key_from_stage11_row(r) for r in stage11_rows]

    stage12_full_rows = read_csv(STAGE12_FULL)
    stage12_dp_rows = read_csv(STAGE12_DP)
    stage12_full_keys = [r["key"] for r in stage12_full_rows if r.get("key", "").startswith("fixed:")]
    stage12_dp_keys = [r["key"] for r in stage12_dp_rows if r.get("key", "").startswith("fixed:")]

    rows = []
    add_rows(rows, "stage13_three_way", stage13_keys)
    add_rows(rows, "stage11_canonical_32", stage11_keys)
    if stage12_full_keys:
        add_rows(rows, "stage12_full_support_audit", stage12_full_keys)
    if stage12_dp_keys:
        add_rows(rows, "stage12_dp_oracle_merged", stage12_dp_keys)

    # One canonical hash per key; the graph constructor is deterministic.
    hashes = {}
    for r in rows:
        old = hashes.setdefault(r["key"], r["sha256_nodes_edges"])
        if old != r["sha256_nodes_edges"]:
            raise AssertionError(f"Hash inconsistency for same key {r['key']}")

    cohorts = {
        "stage13_three_way": set(stage13_keys),
        "stage11_canonical_32": set(stage11_keys),
        "stage12_full_support_audit": set(stage12_full_keys),
        "stage12_dp_oracle_merged": set(stage12_dp_keys),
    }
    s13 = cohorts["stage13_three_way"]
    lines = [
        "STAGE13 GRAPH-HASH DEDUPLICATION REPORT",
        f"stage13_instances={len(s13)}",
        f"stage11_canonical_instances={len(cohorts['stage11_canonical_32'])}",
        f"stage12_full_support_instances={len(cohorts['stage12_full_support_audit'])}",
        f"stage12_dp_oracle_merged_instances={len(cohorts['stage12_dp_oracle_merged'])}",
        "",
    ]
    for name, keys in cohorts.items():
        if name == "stage13_three_way":
            continue
        overlap = s13 & keys
        missing = s13 - keys
        lines.append(
            f"stage13_vs_{name}: key_overlap={len(overlap)}/{len(s13)} "
            f"missing_from_comparator={len(missing)}"
        )
        if missing:
            lines.append("  missing: " + ", ".join(sorted(missing)))

    # Stage11 and Stage13 are expected to share the n=8,10,12 subset of the
    # canonical 32-graph cohort. Stage12 source cohorts may be partial.
    stage11_overlap = s13 & cohorts["stage11_canonical_32"]
    if stage11_overlap != s13:
        raise AssertionError("Stage13 keys are not a complete subset of Stage11 canonical fixed cohort")
    if len(s13) != 24:
        raise AssertionError(f"Expected 24 Stage13 keys, found {len(s13)}")

    OUT.mkdir(parents=True, exist_ok=True)
    crosswalk = OUT / "graph_hash_crosswalk.csv"
    with crosswalk.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "cohort", "key", "n", "m", "sha256_nodes_edges"
        ])
        writer.writeheader()
        writer.writerows(rows)

    # Compact one-row-per-Stage13-instance crosswalk with prior cohort presence.
    by_key = {key: {"key": key, "sha256_nodes_edges": hashes[key]} for key in sorted(s13)}
    for key, item in by_key.items():
        G, _ = graph_from_key(key)
        item["n"] = G.number_of_nodes()
        item["m"] = G.number_of_edges()
        item["in_stage11_canonical_32"] = key in cohorts["stage11_canonical_32"]
        item["in_stage12_full_support_audit"] = key in cohorts["stage12_full_support_audit"]
        item["in_stage12_dp_oracle_merged"] = key in cohorts["stage12_dp_oracle_merged"]
    compact = OUT / "stage13_dedup_by_instance.csv"
    with compact.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(by_key.values())).keys()))
        writer.writeheader()
        writer.writerows(by_key.values())

    report = "\n".join(lines) + "\n"
    (OUT / "report.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Crosswalk: {crosswalk}")
    print(f"Per-instance: {compact}")


if __name__ == "__main__":
    main()
