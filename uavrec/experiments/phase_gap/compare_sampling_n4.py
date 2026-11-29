import itertools
from collections import defaultdict

import numpy as np

from uavrec.graph.cpdag import to_cpdag
from uavrec.mec.role import derive_roles, partition_mismatch
from uavrec.mec.sampler import sample_equivalent_dag


K = 200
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


def main():
    classes = defaultdict(list)

    for adj in all_dags_n4():
        d_edges, u_edges = to_cpdag(adj)
        classes[cpdag_key(d_edges, u_edges)].append(
            (adj, d_edges, u_edges)
        )

    rng = np.random.default_rng(SEED)

    exact_values = []
    sampled_values = []
    failures = 0

    for dags in classes.values():
        # MEC 内全部扩展的角色标签
        all_roles = [derive_roles(adj) for adj, _, _ in dags]

        for i, (adj, d_edges, u_edges) in enumerate(dags):
            roles_orig = all_roles[i]

            # 精确 Gap：MEC 内全部扩展均匀平均
            exact_gap = float(np.mean([
                partition_mismatch(roles_orig, roles)
                for roles in all_roles
            ]))

            # 抽样 Gap：复现原实验 K_mec=20
            mismatches = []
            for _ in range(K):
                eq = sample_equivalent_dag(
                    d_edges, u_edges, adj.shape[0], rng
                )
                if eq is None:
                    failures += 1
                    continue
                mismatches.append(
                    partition_mismatch(roles_orig, derive_roles(eq))
                )

            sampled_gap = (
                float(np.mean(mismatches))
                if mismatches else float("nan")
            )

            exact_values.append(exact_gap)
            sampled_values.append(sampled_gap)

    exact = np.asarray(exact_values)
    sampled = np.asarray(sampled_values)
    valid = np.isfinite(sampled)

    diff = sampled[valid] - exact[valid]
    abs_diff = np.abs(diff)

    print("DAGs:", len(exact))
    print("MEC classes:", len(classes))
    print("K_mec:", K)
    print("Sampling failures:", failures)
    print("Valid DAG comparisons:", int(valid.sum()))

    print("\n--- Aggregate comparison ---")
    print("Exact mean:", float(np.mean(exact)))
    print("Sampled mean:", float(np.mean(sampled[valid])))
    print("Mean signed error:", float(np.mean(diff)))
    print("Mean absolute error:", float(np.mean(abs_diff)))
    print("RMSE:", float(np.sqrt(np.mean(diff ** 2))))
    print("Max absolute error:", float(np.max(abs_diff)))
    print("Absolute error P90:", float(np.percentile(abs_diff, 90)))

    print("\n--- Error distribution ---")
    print("Sampled gap < exact gap:", int(np.sum(diff < 0)))
    print("Sampled gap = exact gap:", int(np.sum(diff == 0)))
    print("Sampled gap > exact gap:", int(np.sum(diff > 0)))


if __name__ == "__main__":
    main()
