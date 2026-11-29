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


def adj_key(adj):
    return tuple(map(tuple, adj.tolist()))


def enumerate_dt_distribution(directed_edges, undirected_edges, n):
    directed = np.zeros((n, n), dtype=np.int8)
    undirected = np.zeros((n, n), dtype=np.int8)
    skeleton = np.zeros((n, n), dtype=np.int8)

    for u, v in directed_edges:
        directed[u, v] = 1
        skeleton[u, v] = skeleton[v, u] = 1

    for u, v in undirected_edges:
        undirected[u, v] = undirected[v, u] = 1
        skeleton[u, v] = skeleton[v, u] = 1

    distribution = defaultdict(float)
    path_counts = defaultdict(int)
    path_count = 0

    def recurse(d, u, active, probability):
        nonlocal path_count

        if not active:
            path_count += 1
            key = adj_key(d)
            distribution[key] += probability
            path_counts[key] += 1
            return

        candidates = []

        for x in active:
            children = [v for v in active if d[x, v] == 1]
            if children:
                continue

            neighbors = [v for v in active if u[x, v] == 1]
            parents = [v for v in active if d[v, x] == 1]

            clique_ok = all(
                skeleton[a, b] == 1
                for a, b in itertools.combinations(neighbors, 2)
            )
            if not clique_ok:
                continue

            parent_ok = all(
                skeleton[p, v] == 1
                for p in parents
                for v in neighbors
            )
            if not parent_ok:
                continue

            candidates.append(x)

        if not candidates:
            raise RuntimeError(
                f"Dor-Tarsi got stuck with active nodes {sorted(active)}"
            )

        branch_probability = probability / len(candidates)

        for x in candidates:
            d2 = d.copy()
            u2 = u.copy()

            neighbors = [v for v in active if u2[v, x] == 1]

            for v in neighbors:
                d2[v, x] = 1
                u2[v, x] = 0
                u2[x, v] = 0

            recurse(
                d2,
                u2,
                active - {x},
                branch_probability
            )

    recurse(
        directed,
        undirected,
        set(range(n)),
        1.0
    )

    return dict(distribution), dict(path_counts), path_count


def main():
    classes = defaultdict(list)

    for adj in all_dags_n4():
        d_edges, u_edges = to_cpdag(adj)
        classes[cpdag_key(d_edges, u_edges)].append(adj)

    exact_gaps = []
    dt_gaps = []
    probability_mass_errors = []
    tv_distances = []
    max_path_count = 0
    total_paths = 0
    max_extension_probability_ratio = 0.0
    all_path_counts = []
    all_path_probabilities = []
    all_per_path_probabilities = []

    for dags in classes.values():
        representative = dags[0]
        d_edges, u_edges = to_cpdag(representative)

        distribution, path_counts, path_count = enumerate_dt_distribution(
            d_edges, u_edges, representative.shape[0]
        )

        max_path_count = max(max_path_count, path_count)
        total_paths += path_count

        exact_keys = {adj_key(d) for d in dags}
        dt_keys = set(distribution)

        if exact_keys != dt_keys:
            raise RuntimeError(
                "Dor-Tarsi extensions do not match exhaustive MEC"
            )

        mass = sum(distribution.values())
        probability_mass_errors.append(abs(mass - 1.0))

        uniform_probability = 1.0 / len(dags)
        tv = 0.5 * sum(
            abs(distribution[k] - uniform_probability)
            for k in exact_keys
        )
        tv_distances.append(tv)

        probs = [distribution[k] for k in exact_keys]
        if min(probs) > 0:
            max_extension_probability_ratio = max(
                max_extension_probability_ratio,
                max(probs) / min(probs)
            )

        for k in exact_keys:
            all_path_counts.append(path_counts[k])
            all_path_probabilities.append(distribution[k])
            all_per_path_probabilities.append(
                distribution[k] / path_counts[k]
            )

        roles = [derive_roles(d) for d in dags]

        for i, original in enumerate(dags):
            exact_gap = float(np.mean([
                partition_mismatch(roles[i], r)
                for r in roles
            ]))

            dt_gap = float(sum(
                distribution[adj_key(other)]
                * partition_mismatch(roles[i], roles[j])
                for j, other in enumerate(dags)
            ))

            exact_gaps.append(exact_gap)
            dt_gaps.append(dt_gap)

    exact = np.asarray(exact_gaps)
    dt = np.asarray(dt_gaps)
    diff = dt - exact
    abs_diff = np.abs(diff)

    print("DAGs:", len(exact))
    print("MEC classes:", len(classes))
    print("Total elimination paths:", total_paths)
    print("Maximum paths in one MEC:", max_path_count)

    print("\n--- Probability verification ---")
    print("Maximum probability mass error:",
          float(max(probability_mass_errors)))
    print("Maximum TV distance from uniform:",
          float(max(tv_distances)))
    print("Mean TV distance from uniform:",
          float(np.mean(tv_distances)))
    print("Maximum extension probability ratio:",
          float(max_extension_probability_ratio))

    from collections import Counter
    print("Path-count histogram:",
          dict(sorted(Counter(all_path_counts).items())))
    print("Correlation(path count, DAG probability):",
          float(np.corrcoef(all_path_counts, all_path_probabilities)[0, 1]))
    print("Per-path probability min:",
          float(min(all_per_path_probabilities)))
    print("Per-path probability max:",
          float(max(all_per_path_probabilities)))

    print("\n--- Exact Dor-Tarsi expectation vs uniform Gap ---")
    print("Uniform exact mean:", float(np.mean(exact)))
    print("Dor-Tarsi expected mean:", float(np.mean(dt)))
    print("Mean signed bias:", float(np.mean(diff)))
    print("Mean absolute systematic bias:", float(np.mean(abs_diff)))
    print("RMSE:", float(np.sqrt(np.mean(diff ** 2))))
    print("Maximum absolute bias:", float(np.max(abs_diff)))
    print("Absolute bias P90:", float(np.percentile(abs_diff, 90)))

    print("\n--- Bias distribution ---")
    print("DT expectation < uniform:", int(np.sum(diff < -1e-12)))
    print("DT expectation = uniform:",
          int(np.sum(np.abs(diff) <= 1e-12)))
    print("DT expectation > uniform:", int(np.sum(diff > 1e-12)))


if __name__ == "__main__":
    main()
