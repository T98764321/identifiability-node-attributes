import runpy
from collections import Counter

import numpy as np

from uavrec.mec.functional_identifiability import (
    analyze_functional_identifiability,
    role_system_a,
    role_system_b,
)


def partition_signature(labels):
    """Canonical unlabeled partition of the node set."""
    groups = {}
    for v, label in enumerate(labels):
        groups.setdefault(label, []).append(v)
    return tuple(sorted(tuple(group) for group in groups.values()))


def dag_edges(adj):
    return [
        (int(u), int(v))
        for u, v in zip(*np.where(adj != 0))
    ]


def get_role_vectors(dags, n):
    vectors_a = []
    vectors_b = []
    for adj in dags:
        indeg = np.asarray(adj).sum(axis=0).astype(int)
        outdeg = np.asarray(adj).sum(axis=1).astype(int)
        vectors_a.append(tuple(
            role_system_a(int(indeg[v]), int(outdeg[v]))
            for v in range(n)
        ))
        vectors_b.append(tuple(
            role_system_b(int(indeg[v]), int(outdeg[v]))
            for v in range(n)
        ))
    return vectors_a, vectors_b


def oracle_statistics(vectors, n):
    node_support = {
        v: frozenset(vec[v] for vec in vectors)
        for v in range(n)
    }
    pair_support = {}
    for u in range(n):
        for v in range(u + 1, n):
            pair_support[(u, v)] = frozenset(
                vec[u] == vec[v] for vec in vectors
            )
    node_stable = all(len(s) == 1 for s in node_support.values())
    partition_stable = all(
        len(s) == 1 for s in pair_support.values()
    )
    return node_support, pair_support, node_stable, partition_stable


def find_witness(dags, vectors):
    """Find two DAGs with different labels but identical unlabeled partition."""
    groups = {}
    for adj, vec in zip(dags, vectors):
        sig = partition_signature(vec)
        if sig in groups and groups[sig][1] != vec:
            old_adj, old_vec = groups[sig]
            return old_adj, old_vec, adj, vec, sig
        groups[sig] = (adj, vec)
    return None


print("=" * 72)
print("FULL MEC FUNCTIONAL IDENTIFIABILITY ANALYSIS")
print("=" * 72)

base = runpy.run_path("verify_all_peo_global_extensions.py")
N = base["N"]
mec_classes = base["mec_classes"]
mec_to_cpdag = base["mec_to_cpdag"]

assert len(mec_classes) == 8782, len(mec_classes)

# One exact DP run evaluates both role systems simultaneously.
def combined_roles(indeg, outdeg):
    return (
        role_system_a(indeg, outdeg),
        role_system_b(indeg, outdeg),
    )


counts = {
    "A_node_stable": 0,
    "A_partition_stable": 0,
    "A_node_unstable_partition_stable": 0,
    "A_node_stable_partition_unstable": 0,
    "B_node_stable": 0,
    "B_partition_stable": 0,
    "B_node_unstable_partition_stable": 0,
    "B_node_stable_partition_unstable": 0,
    "A_B_partition_disagreement": 0,
    "A_B_node_stability_disagreement": 0,
}

failures = Counter()
witnesses = {"A": None, "B": None}
minimum_witness_key = {"A": None, "B": None}
partition_stability_counts = Counter()
node_stability_counts = Counter()

for index, (signature, dags) in enumerate(mec_classes.items(), 1):
    directed, undirected = mec_to_cpdag[signature]

    result = analyze_functional_identifiability(
        N, directed, undirected, combined_roles
    )

    vectors_a, vectors_b = get_role_vectors(dags, N)

    oracle_a = oracle_statistics(vectors_a, N)
    oracle_b = oracle_statistics(vectors_b, N)

    # Project the joint attribute supports onto A and B.
    node_support_a = {
        v: frozenset(value[0]
                     for value in result["node_attribute_support"][v])
        for v in range(N)
    }
    node_support_b = {
        v: frozenset(value[1]
                     for value in result["node_attribute_support"][v])
        for v in range(N)
    }

    pair_support_a = {}
    pair_support_b = {}
    for pair, support in result["pair_attribute_support"].items():
        pair_support_a[pair] = frozenset(
            left[0] == right[0] for left, right in support
        )
        pair_support_b[pair] = frozenset(
            left[1] == right[1] for left, right in support
        )

    stable_node_a = all(len(s) == 1 for s in node_support_a.values())
    stable_node_b = all(len(s) == 1 for s in node_support_b.values())
    stable_part_a = all(len(s) == 1 for s in pair_support_a.values())
    stable_part_b = all(len(s) == 1 for s in pair_support_b.values())

    # Independent full-MEC DAG oracle.
    if node_support_a != oracle_a[0]:
        failures["A_node_support"] += 1
    if pair_support_a != oracle_a[1]:
        failures["A_pair_support"] += 1
    if node_support_b != oracle_b[0]:
        failures["B_node_support"] += 1
    if pair_support_b != oracle_b[1]:
        failures["B_pair_support"] += 1

    if stable_node_a != oracle_a[2]:
        failures["A_node_stability"] += 1
    if stable_part_a != oracle_a[3]:
        failures["A_partition_stability"] += 1
    if stable_node_b != oracle_b[2]:
        failures["B_node_stability"] += 1
    if stable_part_b != oracle_b[3]:
        failures["B_partition_stability"] += 1

    # A stable node labeling must imply a stable partition.
    if stable_node_a and not stable_part_a:
        failures["A_logic"] += 1
    if stable_node_b and not stable_part_b:
        failures["B_logic"] += 1

    counts["A_node_stable"] += int(stable_node_a)
    counts["A_partition_stable"] += int(stable_part_a)
    counts["A_node_unstable_partition_stable"] += int(
        not stable_node_a and stable_part_a
    )
    counts["A_node_stable_partition_unstable"] += int(
        stable_node_a and not stable_part_a
    )

    counts["B_node_stable"] += int(stable_node_b)
    counts["B_partition_stable"] += int(stable_part_b)
    counts["B_node_unstable_partition_stable"] += int(
        not stable_node_b and stable_part_b
    )
    counts["B_node_stable_partition_unstable"] += int(
        stable_node_b and not stable_part_b
    )

    counts["A_B_partition_disagreement"] += int(
        stable_part_a != stable_part_b
    )
    counts["A_B_node_stability_disagreement"] += int(
        stable_node_a != stable_node_b
    )

    node_stability_counts[("A", stable_node_a)] += 1
    node_stability_counts[("B", stable_node_b)] += 1
    partition_stability_counts[("A", stable_part_a)] += 1
    partition_stability_counts[("B", stable_part_b)] += 1

    # Find the smallest-edge MEC witnessing changing labels but
    # an invariant unlabeled partition.
    edge_count = len(directed) + len(undirected)
    for name, stable_node, stable_part, vectors in (
        ("A", stable_node_a, stable_part_a, vectors_a),
        ("B", stable_node_b, stable_part_b, vectors_b),
    ):
        if not stable_node and stable_part and witnesses[name] is None:
            witness = find_witness(dags, vectors)
            if witness is not None:
                key = (edge_count, tuple(directed), tuple(undirected))
                if (minimum_witness_key[name] is None
                        or key < minimum_witness_key[name]):
                    minimum_witness_key[name] = key
                    witnesses[name] = (
                        tuple(directed), tuple(undirected), witness
                    )

    if index % 1000 == 0:
        print(f"Processed MECs: {index}/{len(mec_classes)}")

print("\n" + "=" * 72)
print("EXACT RESULTS")
print("=" * 72)
print("MECs:", len(mec_classes))
print("DAGs:", sum(len(dags) for dags in mec_classes.values()))

for key, value in counts.items():
    print(f"{key:42s}: {value}")

print("\nIndependent oracle failures:")
for key in sorted(failures):
    print(f"{key:30s}: {failures[key]}")
if not failures:
    print("None")

print("\n" + "=" * 72)
print("SMALLEST NONTRIVIAL COUNTEREXAMPLES")
print("=" * 72)

for name in ("A", "B"):
    print(f"\nRole system {name}:")
    item = witnesses[name]
    if item is None:
        print("No counterexample found in this MEC collection.")
        continue

    directed, undirected, witness = item
    adj1, vec1, adj2, vec2, partition = witness

    print("Directed CPDAG edges:", directed)
    print("Undirected CPDAG edges:", undirected)
    print("DAG 1 edges:", dag_edges(adj1))
    print("DAG 1 role vector:", vec1)
    print("DAG 2 edges:", dag_edges(adj2))
    print("DAG 2 role vector:", vec2)
    print("Shared unlabeled partition:", partition)

print("\n" + "=" * 72)
print("FINAL VALIDATION")
print("=" * 72)

assert not failures, dict(failures)
assert counts["A_node_stable_partition_unstable"] == 0
assert counts["B_node_stable_partition_unstable"] == 0

print("PASS: DP supports match exhaustive MEC DAG enumeration.")
print("PASS: Node identifiability implies partition identifiability.")
print("FULL MEC FUNCTIONAL ANALYSIS PASSED.")
