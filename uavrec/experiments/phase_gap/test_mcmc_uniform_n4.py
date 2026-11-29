import itertools
from collections import defaultdict, Counter

import numpy as np

from uavrec.graph.cpdag import to_cpdag
from uavrec.mec.role import derive_roles, partition_mismatch


BURN_IN = 5000
N_SAMPLES = 20000
SEED = 20261125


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


def mcmc_step(adj, rng):
    # Laziness guarantees aperiodicity.
    if rng.random() < 0.5:
        return adj

    n = adj.shape[0]
    edges = [
        (u, v)
        for u in range(n)
        for v in range(u + 1, n)
        if adj[u, v] or adj[v, u]
    ]

    if not edges:
        return adj

    u, v = edges[rng.integers(len(edges))]

    if adj[u, v]:
        tail, head = u, v
    else:
        tail, head = v, u

    parents_tail = set(np.where(adj[:, tail] == 1)[0])
    parents_head = set(np.where(adj[:, head] == 1)[0])

    if parents_head != parents_tail | {tail}:
        return adj

    new_adj = adj.copy()
    new_adj[tail, head] = 0
    new_adj[head, tail] = 1

    return new_adj


def main():
    rng = np.random.default_rng(SEED)

    classes = defaultdict(dict)

    for adj in all_dags_n4():
        directed, undirected = to_cpdag(adj)
        key = cpdag_key(directed, undirected)
        classes[key][dag_key(adj)] = adj

    print("DAGs:", sum(len(x) for x in classes.values()))
    print("MEC classes:", len(classes))
    print("Burn-in:", BURN_IN)
    print("Samples per MEC:", N_SAMPLES)

    all_tv = []
    exact_gaps = []
    estimated_gaps = []

    for mec_key, dags in classes.items():
        keys = list(dags.keys())
        m = len(keys)

        # Start from one valid DAG in this MEC.
        current = dags[keys[0]].copy()

        counts = Counter()

        for _ in range(BURN_IN):
            current = mcmc_step(current, rng)

        for _ in range(N_SAMPLES):
            current = mcmc_step(current, rng)
            counts[dag_key(current)] += 1

        # Empirical distribution versus uniform distribution.
        tv = 0.5 * sum(
            abs(counts[k] / N_SAMPLES - 1.0 / m)
            for k in keys
        )
        all_tv.append(tv)

        # Estimate Gap for every original DAG in this MEC.
        sampled_dags = [
            (dags[k], counts[k] / N_SAMPLES)
            for k in keys
        ]

        for original in dags.values():
            original_roles = derive_roles(original)

            exact_gap = np.mean([
                partition_mismatch(
                    original_roles, derive_roles(other)
                )
                for other in dags.values()
            ])

            estimated_gap = sum(
                weight * partition_mismatch(
                    original_roles, derive_roles(other)
                )
                for other, weight in sampled_dags
            )

            exact_gaps.append(float(exact_gap))
            estimated_gaps.append(float(estimated_gap))

    errors = np.array(estimated_gaps) - np.array(exact_gaps)

    print("\n--- MCMC distribution diagnostics ---")
    print("Mean TV distance:", float(np.mean(all_tv)))
    print("Median TV distance:", float(np.median(all_tv)))
    print("P90 TV distance:", float(np.percentile(all_tv, 90)))
    print("Maximum TV distance:", float(np.max(all_tv)))

    print("\n--- Gap estimation versus exact uniform result ---")
    print("Exact mean Gap:", float(np.mean(exact_gaps)))
    print("MCMC estimated mean Gap:", float(np.mean(estimated_gaps)))
    print("Mean signed error:", float(np.mean(errors)))
    print("Mean absolute error:", float(np.mean(np.abs(errors))))
    print("RMSE:", float(np.sqrt(np.mean(errors ** 2))))
    print("Maximum absolute error:", float(np.max(np.abs(errors))))


if __name__ == "__main__":
    main()
