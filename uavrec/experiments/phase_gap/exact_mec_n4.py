import itertools
from collections import defaultdict

import numpy as np

from uavrec.graph.cpdag import to_cpdag
from uavrec.mec.role import derive_roles, partition_mismatch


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


def main():
    classes = defaultdict(list)
    total = 0

    for adj in all_dags_n4():
        total += 1
        directed, undirected = to_cpdag(adj)
        key = cpdag_key(directed, undirected)
        classes[key].append(adj)

    print("Total DAGs:", total)
    print("Total MEC classes:", len(classes))

    exact_gaps = []
    max_extensions = 0

    for key, dags in classes.items():
        max_extensions = max(max_extensions, len(dags))

        for original in dags:
            roles_orig = derive_roles(original)
            mismatches = [
                partition_mismatch(roles_orig, derive_roles(other))
                for other in dags
            ]
            exact_gaps.append(float(np.mean(mismatches)))

    print("Total exact DAG-level gaps:", len(exact_gaps))
    print("Maximum MEC extension count:", max_extensions)
    print("Exact mean gap:", float(np.mean(exact_gaps)))
    print("Exact gap std:", float(np.std(exact_gaps)))
    print("Exact gap P90:", float(np.percentile(exact_gaps, 90)))


if __name__ == "__main__":
    main()
