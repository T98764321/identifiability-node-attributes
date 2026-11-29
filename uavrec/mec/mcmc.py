import numpy as np


def is_covered_edge(adj, u, v):
    parents_u = set(np.where(adj[:, u] == 1)[0])
    parents_v = set(np.where(adj[:, v] == 1)[0])
    return parents_v == parents_u | {u}


def _step(adj, edges, rng):
    if rng.random() < 0.5 or not edges:
        return adj

    u, v = edges[rng.integers(len(edges))]

    if adj[u, v]:
        tail, head = u, v
    else:
        tail, head = v, u

    if not is_covered_edge(adj, tail, head):
        return adj

    new_adj = adj.copy()
    new_adj[tail, head] = 0
    new_adj[head, tail] = 1
    return new_adj


def mcmc_step(adj, rng):
    n = adj.shape[0]
    edges = [
        (u, v)
        for u in range(n)
        for v in range(u + 1, n)
        if adj[u, v] or adj[v, u]
    ]
    return _step(adj, edges, rng)


def sample_equivalent_dags_mcmc(adj, burn_in, n_samples, rng):
    if burn_in < 0 or n_samples < 1:
        raise ValueError("Invalid burn_in or n_samples")

    current = np.asarray(adj, dtype=np.int8).copy()
    n = current.shape[0]

    # Skeleton is invariant under covered edge reversals.
    edges = [
        (u, v)
        for u in range(n)
        for v in range(u + 1, n)
        if current[u, v] or current[v, u]
    ]

    for _ in range(burn_in):
        current = _step(current, edges, rng)

    samples = []
    for _ in range(n_samples):
        current = _step(current, edges, rng)
        samples.append(current.copy())

    return samples
