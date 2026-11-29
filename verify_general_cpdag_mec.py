import numpy as np
from itertools import combinations
from collections import defaultdict

from uavrec.graph.cpdag import to_cpdag


SEED = 20261125
N_RANDOM = 100
MAX_UNDIRECTED_EDGES = 18


def make_random_dag(n, p, rng):
    order = rng.permutation(n)
    adj = np.zeros((n, n), dtype=np.int8)

    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                adj[order[i], order[j]] = 1

    return adj


def is_dag(adj):
    n = len(adj)
    indeg = adj.sum(axis=0).astype(int).tolist()
    queue = [i for i in range(n) if indeg[i] == 0]
    visited = 0

    while queue:
        u = queue.pop()
        visited += 1

        for v in np.flatnonzero(adj[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(int(v))

    return visited == n


def skeleton(adj):
    return (adj + adj.T) > 0


def vstructures(adj):
    n = len(adj)
    skel = skeleton(adj)
    result = set()

    for child in range(n):
        parents = np.flatnonzero(adj[:, child])

        for u, w in combinations(parents, 2):
            u, w = int(u), int(w)

            if not skel[u, w]:
                result.add((min(u, w), child, max(u, w)))

    return result


def clique_number(neighbors, undirected_adj):
    neighbors = list(neighbors)
    m = len(neighbors)
    best = 0

    for mask in range(1 << m):
        size = mask.bit_count()

        if size <= best:
            continue

        selected = [
            neighbors[i]
            for i in range(m)
            if mask & (1 << i)
        ]

        if all(
            undirected_adj[u, v]
            for u, v in combinations(selected, 2)
        ):
            best = size

    return best


def role_from_degrees(indeg, outdeg):
    if indeg == 0 and outdeg >= 1:
        return 0
    elif outdeg == 0 and indeg >= 1:
        return 2
    elif indeg >= 2:
        return 2
    return 1


def verify_one_dag(adj):
    n = len(adj)

    directed, undirected = to_cpdag(adj)

    directed = [(int(u), int(v)) for u, v in directed]
    undirected = [(int(u), int(v)) for u, v in undirected]

    if len(undirected) > MAX_UNDIRECTED_EDGES:
        return None

    # 验证 CPDAG 骨架与原 DAG 骨架一致
    cpdag_skeleton = set()

    for u, v in directed + undirected:
        cpdag_skeleton.add((min(u, v), max(u, v)))

    original_skeleton = {
        (u, v)
        for u, v in combinations(range(n), 2)
        if adj[u, v] or adj[v, u]
    }

    if cpdag_skeleton != original_skeleton:
        raise AssertionError("CPDAG skeleton mismatch")

    original_v = vstructures(adj)

    # CPDAG 无向邻接矩阵
    uadj = np.zeros((n, n), dtype=bool)

    for u, v in undirected:
        uadj[u, v] = True
        uadj[v, u] = True

    k = uadj.sum(axis=1).astype(int)

    a = np.zeros(n, dtype=int)
    b = np.zeros(n, dtype=int)

    for u, v in directed:
        b[u] += 1
        a[v] += 1

    omega = np.zeros(n, dtype=int)

    for v in range(n):
        neighbors = np.flatnonzero(uadj[v])
        omega[v] = clique_number(neighbors, uadj)

    expected_x = [
        set(range(k[v] - omega[v], k[v] + 1))
        for v in range(n)
    ]

    observed_x = [set() for _ in range(n)]
    valid_extensions = 0

    # 固定 CPDAG 有向边，穷举无向边的全部定向
    m = len(undirected)

    for mask in range(1 << m):
        candidate = np.zeros((n, n), dtype=np.int8)

        for u, v in directed:
            candidate[u, v] = 1

        for i, (u, v) in enumerate(undirected):
            if mask & (1 << i):
                candidate[u, v] = 1
            else:
                candidate[v, u] = 1

        if not is_dag(candidate):
            continue

        if vstructures(candidate) != original_v:
            continue

        valid_extensions += 1

        x = np.zeros(n, dtype=int)

        for u, v in undirected:
            if candidate[u, v]:
                x[u] += 1
            else:
                x[v] += 1

        for v in range(n):
            observed_x[v].add(int(x[v]))

    if valid_extensions == 0:
        raise AssertionError("No valid MEC extension found")

    # 比较精确方向支持集与理论公式
    direction_failures = []

    # 比较精确角色支持集与理论公式
    role_failures = []

    for v in range(n):
        if observed_x[v] != expected_x[v]:
            direction_failures.append({
                "node": v,
                "k": int(k[v]),
                "omega": int(omega[v]),
                "expected": sorted(expected_x[v]),
                "observed": sorted(observed_x[v]),
            })

        theory_roles = {
            role_from_degrees(
                int(a[v] + k[v] - x),
                int(b[v] + x)
            )
            for x in expected_x[v]
        }

        observed_roles = {
            role_from_degrees(
                int(a[v] + k[v] - x),
                int(b[v] + x)
            )
            for x in observed_x[v]
        }

        if theory_roles != observed_roles:
            role_failures.append({
                "node": v,
                "expected": sorted(theory_roles),
                "observed": sorted(observed_roles),
            })

    return {
        "n": n,
        "m_undirected": m,
        "valid_extensions": valid_extensions,
        "max_omega": int(omega.max()),
        "nodes_omega_ge_2": int((omega >= 2).sum()),
        "direction_failures": direction_failures,
        "role_failures": role_failures,
    }


def main():
    rng = np.random.default_rng(SEED)

    cases = []

    # 完全 DAG：其 CPDAG 是完全无向图，确保出现 omega >= 2
    for n in [4, 5, 6]:
        adj = np.zeros((n, n), dtype=np.int8)

        for i in range(n):
            for j in range(i + 1, n):
                adj[i, j] = 1

        cases.append((f"complete_n{n}", adj))

    # 随机 DAG
    for i in range(N_RANDOM):
        n = int(rng.integers(4, 7))
        p = float(rng.choice([0.25, 0.4, 0.55, 0.75]))
        adj = make_random_dag(n, p, rng)
        cases.append((f"random_{i}", adj))

    results = []
    skipped = 0

    print("Cases:", len(cases))

    for name, adj in cases:
        result = verify_one_dag(adj)

        if result is None:
            skipped += 1
            continue

        result["case"] = name
        results.append(result)

        if result["direction_failures"] or result["role_failures"]:
            print("\nCOUNTEREXAMPLE:", name)
            print(result)

    total_direction_failures = sum(
        len(r["direction_failures"]) for r in results
    )

    total_role_failures = sum(
        len(r["role_failures"]) for r in results
    )

    total_extensions = sum(
        r["valid_extensions"] for r in results
    )

    omega_ge_2_graphs = sum(
        r["nodes_omega_ge_2"] > 0 for r in results
    )

    omega_ge_2_nodes = sum(
        r["nodes_omega_ge_2"] for r in results
    )

    print("\n========== FINAL SUMMARY ==========")
    print("Cases tested:", len(results))
    print("Cases skipped:", skipped)
    print("Valid MEC extensions enumerated:", total_extensions)
    print("Cases containing omega >= 2:", omega_ge_2_graphs)
    print("Nodes with omega >= 2:", omega_ge_2_nodes)
    print("Direction support failures:", total_direction_failures)
    print("Role support failures:", total_role_failures)

    if total_direction_failures == 0 and total_role_failures == 0:
        print("RESULT: PASS")
    else:
        print("RESULT: FAIL")


if __name__ == "__main__":
    main()
