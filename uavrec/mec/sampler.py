
"""Sample a consistent DAG extension of a CPDAG using Dor-Tarsi.

The algorithm repeatedly removes a simplicial sink:
- no outgoing directed edges;
- undirected neighbors form a clique;
- every undirected neighbor is adjacent to every parent.

All undirected edges incident to the selected node are oriented
towards that node before it is removed.
"""

import numpy as np


def sample_equivalent_dag(
    directed_edges,
    undirected_edges,
    n: int,
    rng: np.random.Generator
) -> np.ndarray:
    """Construct a consistent DAG extension of a CPDAG.

    Returns:
        An n x n adjacency matrix, or None if no valid elimination
        vertex can be found.
    """

    directed = np.zeros((n, n), dtype=np.int8)
    undirected = np.zeros((n, n), dtype=np.int8)
    skeleton = np.zeros((n, n), dtype=np.int8)

    # Preserve compelled directed edges.
    for u, v in directed_edges:
        directed[u, v] = 1
        skeleton[u, v] = 1
        skeleton[v, u] = 1

    # Record undirected edges.
    for u, v in undirected_edges:
        undirected[u, v] = 1
        undirected[v, u] = 1
        skeleton[u, v] = 1
        skeleton[v, u] = 1

    active = set(range(n))

    while active:
        candidates = []

        for x in active:

            # Condition 1: x must have no outgoing directed edges.
            children = [
                v for v in active
                if directed[x, v] == 1
            ]

            if children:
                continue

            neighbors = [
                v for v in active
                if undirected[x, v] == 1
            ]

            parents = [
                v for v in active
                if directed[v, x] == 1
            ]

            # Condition 2: undirected neighbors must form a clique.
            clique_ok = True

            for i in range(len(neighbors)):
                for j in range(i + 1, len(neighbors)):
                    u, v = neighbors[i], neighbors[j]

                    if skeleton[u, v] == 0:
                        clique_ok = False
                        break

                if not clique_ok:
                    break

            if not clique_ok:
                continue

            # Condition 3: every undirected neighbor must be
            # adjacent to every existing parent of x.
            parent_ok = True

            for p in parents:
                for u in neighbors:
                    if skeleton[p, u] == 0:
                        parent_ok = False
                        break

                if not parent_ok:
                    break

            if not parent_ok:
                continue

            candidates.append(x)

        # No valid elimination vertex: extension failed.
        if not candidates:
            return None

        # Randomize among valid elimination vertices.
        x = candidates[int(rng.integers(len(candidates)))]

        # Orient all remaining undirected edges into x.
        neighbors = [
            v for v in active
            if undirected[v, x] == 1
        ]

        for v in neighbors:
            directed[v, x] = 1
            undirected[v, x] = 0
            undirected[x, v] = 0

        # Remove x from the active graph.
        active.remove(x)

    return directed
