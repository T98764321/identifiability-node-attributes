import itertools
import json
from collections import Counter, defaultdict

import numpy as np

from uavrec.graph.cpdag import to_cpdag
from uavrec.mec.role import COORD, RELAY, TERM, derive_roles


N = 5

ROLE_NAMES = {
    COORD: "COORD",
    RELAY: "RELAY",
    TERM: "TERM",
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
    n = len(adj)

    for v in range(n):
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


def maximum_clique_size(vertices, undirected_set):
    vertices = list(vertices)
    best = 0

    for r in range(1, len(vertices) + 1):
        for subset in itertools.combinations(vertices, r):
            if all(
                (min(u, v), max(u, v)) in undirected_set
                for u, v in itertools.combinations(subset, 2)
            ):
                best = max(best, r)

    return best


def pure_sink_role(indeg, outdeg):
    """System B: source / pure sink / relay."""
    if indeg == 0 and outdeg >= 1:
        return COORD
    elif outdeg == 0 and indeg >= 1:
        return TERM
    return RELAY


def role_names(role_set):
    return sorted(ROLE_NAMES[int(r)] for r in role_set)


def edge_list(adj):
    return [
        (int(u), int(v))
        for u in range(len(adj))
        for v in range(len(adj))
        if adj[u, v] != 0
    ]


def enumerate_mec_extensions(directed, undirected, original_adj):
    """
    Enumerate all consistent DAG extensions of one CPDAG.

    Returns:
      count
      actual_x[v]: observed numbers of outgoing undirected edges
      actual_A[v]: original three-class role support
      actual_B[v]: pure-sink role support
      witnesses_A/B[v][role]: one DAG witness for each role
    """
    base = np.zeros((N, N), dtype=np.int8)

    for u, v in directed:
        base[u, v] = 1

    original_vs = vstructures(original_adj)
    m = len(undirected)

    actual_x = [set() for _ in range(N)]
    actual_A = [set() for _ in range(N)]
    actual_B = [set() for _ in range(N)]

    witnesses_A = [dict() for _ in range(N)]
    witnesses_B = [dict() for _ in range(N)]

    count = 0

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

        count += 1
        indeg = adj.sum(axis=0).astype(int)
        outdeg = adj.sum(axis=1).astype(int)

        roles_A = derive_roles(adj)
        dag_edges = edge_list(adj)

        for v in range(N):
            x = sum(
                int(adj[v, w] + adj[w, v] > 0 and adj[v, w] > 0)
                for u, w in undirected
                if u == v
            ) + sum(
                int(adj[v, u] > 0)
                for u, w in undirected
                if w == v
            )

            role_A = int(roles_A[v])
            role_B = int(pure_sink_role(int(indeg[v]), int(outdeg[v])))

            actual_x[v].add(x)
            actual_A[v].add(role_A)
            actual_B[v].add(role_B)

            if role_A not in witnesses_A[v]:
                witnesses_A[v][role_A] = dag_edges

            if role_B not in witnesses_B[v]:
                witnesses_B[v][role_B] = dag_edges

    return (
        count, actual_x, actual_A, actual_B,
        witnesses_A, witnesses_B
    )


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

    direction_failures = []
    support_A_failures = []
    support_B_failures = []
    criterion_A_failures = []
    criterion_B_failures = []

    differing_identifiability = []
    differing_support_sets = []

    omega_distribution = Counter()
    pattern_counts = Counter()

    for cpdag_index, ((directed, undirected), original_adj) in enumerate(
        representatives.items(), start=1
    ):
        (
            extension_count,
            actual_x,
            actual_A,
            actual_B,
            witnesses_A,
            witnesses_B,
        ) = enumerate_mec_extensions(directed, undirected, original_adj)

        total_extensions += extension_count

        undirected_set = set(undirected)

        a = [0] * N
        b = [0] * N
        k = [0] * N
        omega = [0] * N

        for u, v in directed:
            b[u] += 1
            a[v] += 1

        for u, v in undirected:
            k[u] += 1
            k[v] += 1

        for v in range(N):
            neighbors = [
                w for w in range(N)
                if w != v
                and (min(v, w), max(v, w)) in undirected_set
            ]

            omega[v] = maximum_clique_size(neighbors, undirected_set)
            omega_distribution[omega[v]] += 1

            expected_x = set(range(k[v] - omega[v], k[v] + 1))

            if actual_x[v] != expected_x:
                direction_failures.append({
                    "cpdag_index": cpdag_index,
                    "node": v,
                    "a": a[v],
                    "b": b[v],
                    "k": k[v],
                    "omega": omega[v],
                    "actual_x": sorted(actual_x[v]),
                    "expected_x": sorted(expected_x),
                })

            expected_A = {
                int(
                    derive_roles(
                        np.zeros((N, N), dtype=np.int8)
                    )[0]
                )
            }
            expected_A = {
                int(
                    # Evaluate the original role rule on the implied degrees.
                    (
                        COORD if (a[v] + k[v] - x == 0
                                  and b[v] + x >= 1)
                        else TERM if (b[v] + x == 0
                                      and a[v] + k[v] - x >= 1)
                        else TERM if (a[v] + k[v] - x >= 2)
                        else RELAY
                    )
                )
                for x in expected_x
            }

            expected_B = {
                int(pure_sink_role(
                    a[v] + k[v] - x,
                    b[v] + x
                ))
                for x in expected_x
            }

            if actual_A[v] != expected_A:
                support_A_failures.append({
                    "cpdag_index": cpdag_index,
                    "node": v,
                    "a": a[v],
                    "b": b[v],
                    "k": k[v],
                    "omega": omega[v],
                    "actual": role_names(actual_A[v]),
                    "predicted": role_names(expected_A),
                })

            if actual_B[v] != expected_B:
                support_B_failures.append({
                    "cpdag_index": cpdag_index,
                    "node": v,
                    "a": a[v],
                    "b": b[v],
                    "k": k[v],
                    "omega": omega[v],
                    "actual": role_names(actual_B[v]),
                    "predicted": role_names(expected_B),
                })

            identifiable_A = len(actual_A[v]) == 1
            identifiable_B = len(actual_B[v]) == 1

            predicted_A = (k[v] == 0 or a[v] >= 2)
            predicted_B = (
                k[v] == 0
                or (
                    a[v] >= 1
                    and (b[v] >= 1 or omega[v] < k[v])
                )
            )

            if identifiable_A != predicted_A:
                criterion_A_failures.append({
                    "cpdag_index": cpdag_index,
                    "node": v,
                    "a": a[v],
                    "b": b[v],
                    "k": k[v],
                    "omega": omega[v],
                    "actual_identifiable": identifiable_A,
                    "predicted_identifiable": predicted_A,
                })

            if identifiable_B != predicted_B:
                criterion_B_failures.append({
                    "cpdag_index": cpdag_index,
                    "node": v,
                    "a": a[v],
                    "b": b[v],
                    "k": k[v],
                    "omega": omega[v],
                    "actual_identifiable": identifiable_B,
                    "predicted_identifiable": predicted_B,
                })

            if identifiable_A != identifiable_B:
                differing_identifiability.append({
                    "cpdag_index": cpdag_index,
                    "node": v,
                    "a": a[v],
                    "b": b[v],
                    "k": k[v],
                    "omega": omega[v],
                    "A_roles": role_names(actual_A[v]),
                    "B_roles": role_names(actual_B[v]),
                    "directed": directed,
                    "undirected": undirected,
                    "witnesses_A": {
                        ROLE_NAMES[r]: witnesses_A[v][r]
                        for r in actual_A[v]
                    },
                    "witnesses_B": {
                        ROLE_NAMES[r]: witnesses_B[v][r]
                        for r in actual_B[v]
                    },
                })

            if actual_A[v] != actual_B[v]:
                differing_support_sets.append({
                    "cpdag_index": cpdag_index,
                    "node": v,
                    "a": a[v],
                    "b": b[v],
                    "k": k[v],
                    "omega": omega[v],
                    "A_roles": role_names(actual_A[v]),
                    "B_roles": role_names(actual_B[v]),
                })

            ac = "0" if a[v] == 0 else "1" if a[v] == 1 else "2+"
            bc = "0" if b[v] == 0 else "1+"
            kc = "0" if k[v] == 0 else "1" if k[v] == 1 else "2+"
            wc = "0" if omega[v] == 0 else "1" if omega[v] == 1 else "2+"
            pattern_counts[(ac, bc, kc, wc)] += 1

        if cpdag_index % 1000 == 0:
            print(
                f"Processed CPDAGs: {cpdag_index}/{len(representatives)}",
                flush=True
            )

    print("\n========== PURE-SINK EXHAUSTIVE AUDIT ==========")
    print("DAGs:", total_dags)
    print("Unique CPDAGs:", len(representatives))
    print("MEC extensions enumerated:", total_extensions)

    print("\n--- Exact support-set validation ---")
    print("Direction support failures:", len(direction_failures))
    print("Original-role support failures:", len(support_A_failures))
    print("Pure-sink support failures:", len(support_B_failures))

    print("\n--- Identifiability criterion validation ---")
    print("Original-role criterion failures:", len(criterion_A_failures))
    print("Pure-sink criterion failures:", len(criterion_B_failures))

    print("\n--- Comparison of the two role systems ---")
    print(
        "Nodes with different identifiability:",
        len(differing_identifiability)
    )
    print(
        "Nodes with different complete role support sets:",
        len(differing_support_sets)
    )

    print("\nOmega distribution:", dict(sorted(omega_distribution.items())))

    print("\nBoundary pattern counts (a,b,k,omega):")
    for key, value in sorted(pattern_counts.items()):
        print(key, value)

    # Prefer a small and simple CPDAG as the representative difference.
    if differing_identifiability:
        differing_identifiability.sort(
            key=lambda item: (
                len(item["directed"]) + len(item["undirected"]),
                len(item["undirected"]),
                item["cpdag_index"],
                item["node"],
            )
        )

        example = differing_identifiability[0]

        print("\n========== MINIMAL IDENTIFIABILITY COUNTEREXAMPLE ==========")
        print(json.dumps(example, indent=2, ensure_ascii=False))

        with open(
            "pure_sink_identifiability_counterexample.json",
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(example, f, indent=2, ensure_ascii=False)

        print(
            "\nSaved: pure_sink_identifiability_counterexample.json"
        )
    else:
        print("\nNo identifiability difference found.")

    if differing_support_sets:
        print("\nFirst 10 support-set differences:")
        for item in differing_support_sets[:10]:
            print(item)

    print("\n========== RESULT ==========")

    passed = (
        total_dags == 29281
        and len(representatives) == 8782
        and total_extensions == total_dags
        and not direction_failures
        and not support_A_failures
        and not support_B_failures
        and not criterion_A_failures
        and not criterion_B_failures
    )

    print("PASS" if passed else "CHECK REQUIRED")


if __name__ == "__main__":
    main()
