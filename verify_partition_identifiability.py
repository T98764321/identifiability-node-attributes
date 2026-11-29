import itertools
import json
from collections import Counter

import numpy as np

from uavrec.graph.cpdag import to_cpdag
from uavrec.mec.role import COORD, RELAY, TERM, derive_roles


N = 5

ROLE_NAMES = {
    int(COORD): "COORD",
    int(RELAY): "RELAY",
    int(TERM): "TERM",
}


def is_dag(adj):
    n = len(adj)
    indeg = adj.sum(axis=0).astype(int)
    queue = [int(v) for v in np.where(indeg == 0)[0]]
    visited = 0

    while queue:
        v = queue.pop()
        visited += 1

        for w in np.where(adj[v] != 0)[0]:
            indeg[w] -= 1
            if indeg[w] == 0:
                queue.append(int(w))

    return visited == n


def vstructures(adj):
    result = set()

    for v in range(len(adj)):
        parents = np.where(adj[:, v] != 0)[0].tolist()

        for u, w in itertools.combinations(parents, 2):
            if adj[u, w] == 0 and adj[w, u] == 0:
                result.add((min(u, w), v, max(u, w)))

    return result


def normalize_cpdag(directed, undirected):
    d = tuple(sorted((int(u), int(v)) for u, v in directed))
    und = tuple(sorted(
        (min(int(u), int(v)), max(int(u), int(v)))
        for u, v in undirected
    ))
    return d, und


def pure_sink_roles(adj):
    indeg = adj.sum(axis=0).astype(int)
    outdeg = adj.sum(axis=1).astype(int)

    roles = np.full(len(adj), RELAY, dtype=np.int8)

    for v in range(len(adj)):
        if indeg[v] == 0 and outdeg[v] >= 1:
            roles[v] = COORD
        elif outdeg[v] == 0 and indeg[v] >= 1:
            roles[v] = TERM

    return roles


def canonical_partition(roles):
    """
    Convert labeled roles into a canonical unlabeled partition.

    Example:
      roles = [0, 0, 1, 1]
      partition = ((0, 1), (2, 3))

    Category names are deliberately discarded.
    """
    groups = {}

    for v, role in enumerate(roles):
        groups.setdefault(int(role), []).append(v)

    return tuple(sorted(
        tuple(nodes) for nodes in groups.values()
    ))


def dag_edges(adj):
    return [
        (int(u), int(v))
        for u in range(len(adj))
        for v in range(len(adj))
        if adj[u, v] != 0
    ]


def enumerate_mec_extensions(directed, undirected, original_adj):
    base = np.zeros((N, N), dtype=np.int8)

    for u, v in directed:
        base[u, v] = 1

    original_vs = vstructures(original_adj)
    m = len(undirected)

    result = {
        "count": 0,
        "A_vectors": set(),
        "B_vectors": set(),
        "A_partitions": set(),
        "B_partitions": set(),
        "A_vector_witnesses": {},
        "B_vector_witnesses": {},
        "A_partition_witnesses": {},
        "B_partition_witnesses": {},
        "A_node_supports": [set() for _ in range(N)],
        "B_node_supports": [set() for _ in range(N)],
    }

    for mask in range(1 << m):
        adj = base.copy()

        for i, (u, v) in enumerate(undirected):
            if (mask >> i) & 1:
                adj[u, v] = 1
            else:
                adj[v, u] = 1

        if not is_dag(adj):
            continue

        if vstructures(adj) != original_vs:
            continue

        result["count"] += 1

        roles_A = tuple(int(x) for x in derive_roles(adj))
        roles_B = tuple(int(x) for x in pure_sink_roles(adj))

        partition_A = canonical_partition(roles_A)
        partition_B = canonical_partition(roles_B)

        edges = dag_edges(adj)

        result["A_vectors"].add(roles_A)
        result["B_vectors"].add(roles_B)
        result["A_partitions"].add(partition_A)
        result["B_partitions"].add(partition_B)

        result["A_vector_witnesses"].setdefault(
            roles_A, edges
        )
        result["B_vector_witnesses"].setdefault(
            roles_B, edges
        )
        result["A_partition_witnesses"].setdefault(
            partition_A, edges
        )
        result["B_partition_witnesses"].setdefault(
            partition_B, edges
        )

        for v in range(N):
            result["A_node_supports"][v].add(roles_A[v])
            result["B_node_supports"][v].add(roles_B[v])

    return result


def names_vector(vector):
    return [ROLE_NAMES[x] for x in vector]


def names_partition(partition, vector=None):
    """
    Partition is represented by node sets.
    If vector is supplied, also show category names for interpretation.
    """
    output = []

    for group in partition:
        item = {"nodes": list(group)}

        if vector is not None:
            item["category"] = ROLE_NAMES[vector[group[0]]]

        output.append(item)

    return output


def make_example(cpdag_index, directed, undirected, result, system):
    if system == "A":
        vectors = result["A_vectors"]
        partitions = result["A_partitions"]
        vector_witnesses = result["A_vector_witnesses"]
        partition_witnesses = result["A_partition_witnesses"]
        supports = result["A_node_supports"]
    else:
        vectors = result["B_vectors"]
        partitions = result["B_partitions"]
        vector_witnesses = result["B_vector_witnesses"]
        partition_witnesses = result["B_partition_witnesses"]
        supports = result["B_node_supports"]

    vectors = sorted(vectors)
    partitions = sorted(partitions)

    return {
        "system": system,
        "cpdag_index": cpdag_index,
        "directed_edges": [list(e) for e in directed],
        "undirected_edges": [list(e) for e in undirected],
        "extension_count": result["count"],
        "number_of_distinct_labeled_vectors": len(vectors),
        "number_of_distinct_unlabeled_partitions": len(partitions),
        "all_nodes_individually_unstable": all(
            len(s) > 1 for s in supports
        ),
        "node_role_supports": {
            str(v): sorted(ROLE_NAMES[x] for x in supports[v])
            for v in range(N)
        },
        "labeled_vectors": [
            {
                "roles": names_vector(vector),
                "witness_dag": vector_witnesses[vector],
            }
            for vector in vectors
        ],
        "unlabeled_partitions": [
            {
                "groups": [list(group) for group in partition],
                "witness_dag": partition_witnesses[partition],
            }
            for partition in partitions
        ],
    }


def main():
    pairs = list(itertools.combinations(range(N), 2))
    representatives = {}

    total_dags = 0

    print(f"Generating all DAGs on {N} nodes...", flush=True)

    for states in itertools.product(range(3), repeat=len(pairs)):
        adj = np.zeros((N, N), dtype=np.int8)

        for (u, v), state in zip(pairs, states):
            if state == 1:
                adj[u, v] = 1
            elif state == 2:
                adj[v, u] = 1

        if not is_dag(adj):
            continue

        total_dags += 1

        directed, undirected = to_cpdag(adj)
        key = normalize_cpdag(directed, undirected)

        if key not in representatives:
            representatives[key] = adj.copy()

    print("Valid DAGs:", total_dags)
    print("Unique CPDAGs:", len(representatives))

    total_extensions = 0

    stats = {
        "A_vector_identifiable": 0,
        "A_partition_identifiable": 0,
        "A_partition_only_identifiable": 0,
        "A_all_nodes_unstable_partition_stable": 0,
        "A_partition_unidentifiable": 0,
        "B_vector_identifiable": 0,
        "B_partition_identifiable": 0,
        "B_partition_only_identifiable": 0,
        "B_all_nodes_unstable_partition_stable": 0,
        "B_partition_unidentifiable": 0,
    }

    extension_distribution = Counter()
    partition_count_distribution_A = Counter()
    partition_count_distribution_B = Counter()

    examples = {
        "A_partition_only": None,
        "B_partition_only": None,
        "A_all_nodes_unstable": None,
        "B_all_nodes_unstable": None,
        "A_partition_unstable": None,
        "B_partition_unstable": None,
    }

    for cpdag_index, ((directed, undirected), original_adj) in enumerate(
        representatives.items(), start=1
    ):
        result = enumerate_mec_extensions(
            directed, undirected, original_adj
        )

        total_extensions += result["count"]
        extension_distribution[result["count"]] += 1

        for system in ("A", "B"):
            if system == "A":
                vectors = result["A_vectors"]
                partitions = result["A_partitions"]
                supports = result["A_node_supports"]
                prefix = "A"
            else:
                vectors = result["B_vectors"]
                partitions = result["B_partitions"]
                supports = result["B_node_supports"]
                prefix = "B"

            vector_stable = len(vectors) == 1
            partition_stable = len(partitions) == 1
            all_nodes_unstable = all(
                len(s) > 1 for s in supports
            )

            partition_count_distribution = (
                partition_count_distribution_A
                if system == "A"
                else partition_count_distribution_B
            )
            partition_count_distribution[len(partitions)] += 1

            if vector_stable:
                stats[f"{prefix}_vector_identifiable"] += 1

            if partition_stable:
                stats[f"{prefix}_partition_identifiable"] += 1
            else:
                stats[f"{prefix}_partition_unidentifiable"] += 1

            if not vector_stable and partition_stable:
                stats[f"{prefix}_partition_only_identifiable"] += 1

                key = f"{prefix}_partition_only"
                if examples[key] is None:
                    examples[key] = make_example(
                        cpdag_index, directed, undirected,
                        result, system
                    )

            if all_nodes_unstable and partition_stable:
                stats[f"{prefix}_all_nodes_unstable_partition_stable"] += 1

                key = f"{prefix}_all_nodes_unstable"
                if examples[key] is None:
                    examples[key] = make_example(
                        cpdag_index, directed, undirected,
                        result, system
                    )

            if not partition_stable:
                key = f"{prefix}_partition_unstable"
                if examples[key] is None:
                    examples[key] = make_example(
                        cpdag_index, directed, undirected,
                        result, system
                    )

        if cpdag_index % 1000 == 0:
            print(
                f"Processed CPDAGs: {cpdag_index}/{len(representatives)}",
                flush=True
            )

    print("\n========== PARTITION IDENTIFIABILITY AUDIT ==========")
    print("DAGs:", total_dags)
    print("Unique CPDAGs:", len(representatives))
    print("MEC extensions enumerated:", total_extensions)

    print("\n--- Identifiability counts (MECs) ---")
    for key, value in stats.items():
        print(f"{key}: {value}")

    print("\n--- Number of distinct partitions per MEC ---")
    print("System A:", dict(sorted(partition_count_distribution_A.items())))
    print("System B:", dict(sorted(partition_count_distribution_B.items())))

    print("\n--- MEC extension-count distribution ---")
    print(dict(sorted(extension_distribution.items())))

    print("\n========== REPRESENTATIVE EXAMPLES ==========")
    for key, example in examples.items():
        print(f"\n[{key}]")
        if example is None:
            print("NONE")
        else:
            print(json.dumps(example, indent=2, ensure_ascii=False))

    with open(
        "partition_identifiability_examples.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)

    print("\nSaved: partition_identifiability_examples.json")

    passed = (
        total_dags == 29281
        and len(representatives) == 8782
        and total_extensions == total_dags
    )

    print("\n========== RESULT ==========")
    print("ENUMERATION PASS" if passed else "CHECK REQUIRED")


if __name__ == "__main__":
    main()
