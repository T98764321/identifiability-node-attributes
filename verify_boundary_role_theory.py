import itertools
from collections import Counter, defaultdict, deque

import numpy as np

from uavrec.graph.cpdag import to_cpdag
from uavrec.mec.role import COORD, RELAY, TERM, derive_roles


N = 5


def is_dag(adj):
    n = len(adj)
    indeg = adj.sum(axis=0).astype(int)
    q = deque(np.where(indeg == 0)[0].tolist())
    visited = 0

    while q:
        v = q.popleft()
        visited += 1
        for w in np.where(adj[v] != 0)[0]:
            indeg[w] -= 1
            if indeg[w] == 0:
                q.append(int(w))

    return visited == n


def vstructures(adj):
    n = len(adj)
    result = set()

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
    best = 0
    vertices = list(vertices)

    for r in range(1, len(vertices) + 1):
        for subset in itertools.combinations(vertices, r):
            if all(
                (min(u, v), max(u, v)) in undirected_set
                for u, v in itertools.combinations(subset, 2)
            ):
                best = max(best, r)

    return best


def maximal_clique_count(vertices, undirected_set):
    vertices = list(vertices)
    cliques = []

    for r in range(1, len(vertices) + 1):
        for subset in itertools.combinations(vertices, r):
            if all(
                (min(u, v), max(u, v)) in undirected_set
                for u, v in itertools.combinations(subset, 2)
            ):
                cliques.append(frozenset(subset))

    maximal = [
        c for c in cliques
        if not any(c < other for other in cliques)
    ]
    return len(maximal)


def role_from_degrees(indeg, outdeg):
    if indeg == 0 and outdeg >= 1:
        return COORD
    elif outdeg == 0 and indeg >= 1:
        return TERM
    elif indeg >= 2:
        return TERM
    return RELAY


def undirected_components(n, undirected):
    graph = [[] for _ in range(n)]

    for u, v in undirected:
        graph[u].append(v)
        graph[v].append(u)

    comp = [-1] * n
    cid = 0

    for start in range(n):
        if comp[start] >= 0:
            continue

        q = deque([start])
        comp[start] = cid

        while q:
            v = q.popleft()
            for w in graph[v]:
                if comp[w] < 0:
                    comp[w] = cid
                    q.append(w)

        cid += 1

    sizes = Counter(comp)
    nontrivial = sum(s >= 2 for s in sizes.values())
    return comp, nontrivial


def enumerate_extensions(n, directed, undirected, original_adj):
    base = np.zeros((n, n), dtype=np.int8)

    for u, v in directed:
        base[u, v] = 1

    original_vs = vstructures(original_adj)
    m = len(undirected)

    actual_x = [set() for _ in range(n)]
    actual_roles = [set() for _ in range(n)]
    extension_count = 0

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

        extension_count += 1
        roles = derive_roles(adj)

        for v in range(n):
            actual_roles[v].add(int(roles[v]))

            x = sum(
                int(adj[v, w])
                for edge in undirected
                for w in [edge[1] if edge[0] == v
                          else edge[0] if edge[1] == v
                          else -1]
                if w >= 0
            )
            actual_x[v].add(x)

    return extension_count, actual_x, actual_roles


def main():
    pairs = list(itertools.combinations(range(N), 2))
    representatives = {}

    total_dags = 0

    print("Generating all DAGs on", N, "nodes...")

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
    role_failures = []
    global_failures = []

    node_patterns = Counter()
    omega_counts = Counter()
    multi_max_clique_nodes = 0
    multi_component_cpdag = 0
    directed_between_components = 0

    checked_cpdag = 0

    for (directed, undirected), original_adj in representatives.items():
        checked_cpdag += 1

        count, actual_x, actual_roles = enumerate_extensions(
            N, directed, undirected, original_adj
        )
        total_extensions += count

        und_set = set(undirected)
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
                if (min(v, w), max(v, w)) in und_set
            ]

            omega[v] = maximum_clique_size(neighbors, und_set)
            omega_counts[omega[v]] += 1

            if maximal_clique_count(neighbors, und_set) > 1:
                multi_max_clique_nodes += 1

            ac = "0" if a[v] == 0 else "1" if a[v] == 1 else "2+"
            bc = "0" if b[v] == 0 else "1+"
            kc = "0" if k[v] == 0 else "1" if k[v] == 1 else "2+"
            wc = "0" if omega[v] == 0 else "1" if omega[v] == 1 else "2+"

            node_patterns[(ac, bc, kc, wc)] += 1

            expected_x = set(range(k[v] - omega[v], k[v] + 1))

            if actual_x[v] != expected_x:
                direction_failures.append({
                    "cpdag": checked_cpdag,
                    "node": v,
                    "a": a[v],
                    "b": b[v],
                    "k": k[v],
                    "omega": omega[v],
                    "actual": sorted(actual_x[v]),
                    "expected": sorted(expected_x),
                })

            predicted_roles = {
                role_from_degrees(
                    a[v] + k[v] - x,
                    b[v] + x
                )
                for x in expected_x
            }

            if actual_roles[v] != predicted_roles:
                role_failures.append({
                    "cpdag": checked_cpdag,
                    "node": v,
                    "a": a[v],
                    "b": b[v],
                    "k": k[v],
                    "omega": omega[v],
                    "actual": sorted(actual_roles[v]),
                    "expected": sorted(predicted_roles),
                })

        actual_global = all(len(s) == 1 for s in actual_roles)
        predicted_global = all(
            k[v] == 0 or a[v] >= 2
            for v in range(N)
        )

        if actual_global != predicted_global:
            global_failures.append({
                "cpdag": checked_cpdag,
                "actual": actual_global,
                "predicted": predicted_global,
            })

        comp, nontrivial = undirected_components(N, undirected)

        if nontrivial >= 2:
            multi_component_cpdag += 1

        if any(comp[u] != comp[v] for u, v in directed):
            directed_between_components += 1

    print("\n========== EXHAUSTIVE BOUNDARY AUDIT ==========")
    print("DAGs:", total_dags)
    print("Unique CPDAGs:", len(representatives))
    print("MEC extensions enumerated:", total_extensions)
    print("Direction support failures:", len(direction_failures))
    print("Role support failures:", len(role_failures))
    print("Global criterion failures:", len(global_failures))
    print("CPDAGs with multiple nontrivial undirected components:",
          multi_component_cpdag)
    print("CPDAGs with directed edges between undirected components:",
          directed_between_components)
    print("Nodes with multiple maximal cliques in H_v:",
          multi_max_clique_nodes)

    print("\nOmega distribution:", dict(sorted(omega_counts.items())))

    print("\nNode boundary patterns (a,b,k,omega):")
    for key, value in sorted(node_patterns.items()):
        print(key, value)

    if direction_failures:
        print("\nFirst direction failures:")
        for item in direction_failures[:10]:
            print(item)

    if role_failures:
        print("\nFirst role failures:")
        for item in role_failures[:10]:
            print(item)

    if global_failures:
        print("\nFirst global failures:")
        for item in global_failures[:10]:
            print(item)

    print("\n========== RESULT ==========")

    if (
        total_dags == 29281
        and total_extensions == total_dags
        and not direction_failures
        and not role_failures
        and not global_failures
    ):
        print("PASS")
    else:
        print("CHECK REQUIRED")


if __name__ == "__main__":
    main()
