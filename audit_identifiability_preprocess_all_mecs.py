"""Full regression audit of CPDAG preprocessing over all 5-node MECs."""

import runpy
from collections import Counter

from uavrec.mec.identifiability import preprocess_cpdag


print("=" * 72)
print("LOADING EXISTING EXACT MEC / PEO BASELINE")
print("=" * 72)

base = runpy.run_path("verify_all_peo_global_extensions.py")

N = base["N"]
mec_classes = base["mec_classes"]
mec_to_cpdag = base["mec_to_cpdag"]
old_get_components = base["get_chain_components"]

assert N == 5

print("Baseline MECs:", len(mec_classes))
print("Baseline CPDAG mappings:", len(mec_to_cpdag))


# Independent counters.
mec_count = 0
total_dags = 0

degree_failures = 0
component_failures = 0
coverage_failures = 0
chordality_failures = 0
edge_failures = 0
preprocess_exceptions = 0

component_size_distribution = Counter()
isolated_node_count = 0
total_nodes_checked = 0

examples = []


def record_failure(kind, mec_index, detail):
    if len(examples) < 10:
        examples.append({
            "kind": kind,
            "mec": mec_index,
            "detail": detail,
        })


for signature, dags in mec_classes.items():
    mec_count += 1
    total_dags += len(dags)

    directed_raw, undirected_raw = mec_to_cpdag[signature]

    # Normalize endpoint types explicitly for the public module interface.
    directed = [(int(u), int(v)) for u, v in directed_raw]
    undirected = [(int(u), int(v)) for u, v in undirected_raw]

    try:
        result = preprocess_cpdag(
            n=N,
            directed_edges=directed,
            undirected_edges=undirected,
        )
    except Exception as exc:
        preprocess_exceptions += 1
        record_failure(
            "preprocess_exception",
            mec_count,
            repr(exc),
        )
        continue

    # ------------------------------------------------------------
    # 1. Independently recompute a, b, k.
    # ------------------------------------------------------------
    a_ref = [0] * N
    b_ref = [0] * N
    k_ref = [0] * N

    for u, v in directed:
        b_ref[u] += 1
        a_ref[v] += 1

    for u, v in undirected:
        k_ref[u] += 1
        k_ref[v] += 1

    if (
        tuple(a_ref) != result["a"]
        or tuple(b_ref) != result["b"]
        or tuple(k_ref) != result["k"]
    ):
        degree_failures += 1
        record_failure(
            "degree_mismatch",
            mec_count,
            {
                "reference": (a_ref, b_ref, k_ref),
                "module": (
                    result["a"],
                    result["b"],
                    result["k"],
                ),
            },
        )

    total_nodes_checked += N

    # ------------------------------------------------------------
    # 2. Compare nontrivial components with the old implementation.
    #    The old helper omits isolated vertices by design.
    # ------------------------------------------------------------
    old_components = {
        tuple(sorted(comp))
        for comp in old_get_components(undirected)
    }

    new_nontrivial_components = {
        tuple(comp)
        for comp in result["chain_components"]
        if len(comp) > 1
    }

    if old_components != new_nontrivial_components:
        component_failures += 1
        record_failure(
            "component_mismatch",
            mec_count,
            {
                "old": sorted(old_components),
                "new": sorted(new_nontrivial_components),
            },
        )

    # ------------------------------------------------------------
    # 3. Every node must occur in exactly one component.
    # ------------------------------------------------------------
    flattened = [
        v
        for comp in result["chain_components"]
        for v in comp
    ]

    if (
        len(flattened) != N
        or sorted(flattened) != list(range(N))
        or len(set(flattened)) != N
    ):
        coverage_failures += 1
        record_failure(
            "component_coverage",
            mec_count,
            result["chain_components"],
        )

    # Independently count isolated nodes.
    degree_zero_nodes = {
        v for v in range(N) if k_ref[v] == 0
    }
    singleton_components = {
        comp[0]
        for comp in result["chain_components"]
        if len(comp) == 1
    }

    if degree_zero_nodes != singleton_components:
        coverage_failures += 1
        record_failure(
            "isolated_node_mismatch",
            mec_count,
            {
                "expected": sorted(degree_zero_nodes),
                "actual": sorted(singleton_components),
            },
        )

    isolated_node_count += len(degree_zero_nodes)

    # ------------------------------------------------------------
    # 4. Every undirected chain component must be chordal.
    # ------------------------------------------------------------
    if not result["all_components_chordal"]:
        chordality_failures += 1
        record_failure(
            "non_chordal_component",
            mec_count,
            result["non_chordal_components"],
        )

    # ------------------------------------------------------------
    # 5. Check component metadata and edge normalization.
    # ------------------------------------------------------------
    if (
        result["directed_edges"] != tuple(sorted(directed))
        or result["undirected_edges"] != tuple(sorted(
            (min(u, v), max(u, v))
            for u, v in undirected
        ))
    ):
        edge_failures += 1
        record_failure(
            "edge_normalization",
            mec_count,
            {
                "directed": result["directed_edges"],
                "undirected": result["undirected_edges"],
            },
        )

    for info in result["component_info"]:
        component_size_distribution[info["size"]] += 1

        if not info["is_chordal"]:
            chordality_failures += 1
            record_failure(
                "component_metadata_chordality",
                mec_count,
                info,
            )

    if mec_count % 1000 == 0:
        print(
            f"Processed MECs: {mec_count}/{len(mec_classes)}"
        )


# ------------------------------------------------------------
# Final audit.
# ------------------------------------------------------------
print("\n" + "=" * 72)
print("FULL CPDAG PREPROCESSING REGRESSION AUDIT")
print("=" * 72)

print("MECs processed:", mec_count)
print("DAGs represented:", total_dags)
print("Nodes checked:", total_nodes_checked)
print("Isolated-node occurrences:", isolated_node_count)

print("\nFailure counts:")
print("Preprocessing exceptions:", preprocess_exceptions)
print("Degree mismatches:", degree_failures)
print("Chain-component mismatches:", component_failures)
print("Component coverage failures:", coverage_failures)
print("Chordality failures:", chordality_failures)
print("Edge normalization failures:", edge_failures)

print("\nChain-component size distribution:")
for size in sorted(component_size_distribution):
    print(
        f"  size={size}: "
        f"{component_size_distribution[size]}"
    )

if examples:
    print("\nFailure examples:")
    for item in examples:
        print(item)

passed = (
    mec_count == 8782
    and total_dags == 29281
    and total_nodes_checked == 8782 * N
    and preprocess_exceptions == 0
    and degree_failures == 0
    and component_failures == 0
    and coverage_failures == 0
    and chordality_failures == 0
    and edge_failures == 0
)

print("\n" + "=" * 72)
if passed:
    print("PASS: All 8,782 CPDAGs passed preprocessing regression.")
    print("PASS: All a_v, b_v, k_v values match independent counts.")
    print("PASS: Chain components match the independent baseline.")
    print("PASS: Every component is chordal and covers nodes correctly.")
else:
    print("FAIL: Preprocessing regression requires investigation.")
print("=" * 72)

assert passed
