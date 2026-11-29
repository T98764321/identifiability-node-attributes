import itertools
from collections import defaultdict, deque

import numpy as np

from uavrec.graph.cpdag import to_cpdag


def all_dags_n4():
    n = 4
    pairs = list(itertools.combinations(range(n), 2))

    for states in itertools.product((0, 1, 2), repeat=len(pairs)):
        adj = np.zeros((n, n), dtype=np.int8)

        for (u, v), state in zip(pairs, states):
            if state == 1:
                adj[u, v] = 1
            elif state == 2:
                adj[v, u] = 1

        indeg = adj.sum(axis=0)
        frontier = [i for i in range(n) if indeg[i] == 0]
        visited = 0

        while frontier:
            u = frontier.pop()
            visited += 1
            for v in np.where(adj[u] == 1)[0]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    frontier.append(int(v))

        if visited == n:
            yield adj


def cpdag_key(directed, undirected):
    return (
        tuple(sorted(tuple(e) for e in directed)),
        tuple(sorted(tuple(sorted(e)) for e in undirected)),
    )


def dag_key(adj):
    return tuple(map(int, adj.flatten()))


def is_covered_edge(adj, u, v):
    """Check whether u -> v is a covered edge."""
    parents_u = set(np.where(adj[:, u] == 1)[0])
    parents_v = set(np.where(adj[:, v] == 1)[0])
    return parents_v == parents_u | {u}


def covered_reversals(adj):
    """Generate all DAGs obtained by reversing one covered edge."""
    n = adj.shape[0]

    for u in range(n):
        for v in range(n):
            if adj[u, v] != 1:
                continue

            if not is_covered_edge(adj, u, v):
                continue

            new_adj = adj.copy()
            new_adj[u, v] = 0
            new_adj[v, u] = 1

            yield new_adj, (u, v)


def main():
    classes = defaultdict(dict)

    for adj in all_dags_n4():
        directed, undirected = to_cpdag(adj)
        key = cpdag_key(directed, undirected)
        classes[key][dag_key(adj)] = adj

    total_dags = sum(len(dags) for dags in classes.values())

    print("Total DAGs:", total_dags)
    print("Total MEC classes:", len(classes))

    disconnected = []
    invalid_reversals = 0
    total_transitions = 0
    max_component_count = 0

    for mec_id, (mec_key, dags) in enumerate(classes.items()):
        dag_keys = set(dags.keys())
        graph = {k: set() for k in dag_keys}

        for source_key, adj in dags.items():
            for new_adj, edge in covered_reversals(adj):
                total_transitions += 1

                new_directed, new_undirected = to_cpdag(new_adj)
                new_mec_key = cpdag_key(new_directed, new_undirected)

                if new_mec_key != mec_key:
                    invalid_reversals += 1
                    continue

                target_key = dag_key(new_adj)

                if target_key not in dag_keys:
                    invalid_reversals += 1
                    continue

                graph[source_key].add(target_key)
                graph[target_key].add(source_key)

        unseen = set(dag_keys)
        components = []

        while unseen:
            start = next(iter(unseen))
            queue = deque([start])
            unseen.remove(start)
            size = 0

            while queue:
                current = queue.popleft()
                size += 1

                for neighbor in graph[current]:
                    if neighbor in unseen:
                        unseen.remove(neighbor)
                        queue.append(neighbor)

            components.append(size)

        max_component_count = max(
            max_component_count, len(components)
        )

        if len(components) != 1:
            disconnected.append({
                "mec_id": mec_id,
                "extensions": len(dags),
                "components": components,
            })

    print("\n--- Covered reversal verification ---")
    print("Total directed reversal transitions:", total_transitions)
    print("Invalid MEC transitions:", invalid_reversals)
    print("Disconnected MEC classes:", len(disconnected))
    print("Maximum components in one MEC:", max_component_count)

    if disconnected:
        print("\nDisconnected examples:")
        for item in disconnected[:10]:
            print(item)

    print("\nAll MECs connected:",
          len(disconnected) == 0 and invalid_reversals == 0)


if __name__ == "__main__":
    main()
