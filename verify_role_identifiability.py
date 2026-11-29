import itertools
import numpy as np
from collections import Counter

from uavrec.graph.cpdag import to_cpdag
from uavrec.mec.role import derive_roles


N = 4
COORD, RELAY, TERM = 0, 1, 2


def is_dag(adj):
    """Kahn 算法检查有向图是否无环。"""
    n = adj.shape[0]
    indeg = adj.sum(axis=0).astype(int)
    queue = [v for v in range(n) if indeg[v] == 0]
    visited = 0

    while queue:
        v = queue.pop()
        visited += 1
        for w in np.flatnonzero(adj[v]):
            indeg[w] -= 1
            if indeg[w] == 0:
                queue.append(int(w))

    return visited == n


def enumerate_dags(n):
    """枚举所有 n 节点简单有向 DAG。"""
    pairs = list(itertools.combinations(range(n), 2))
    dags = []

    # 0: 无边；1: i -> j；2: j -> i
    for choices in itertools.product(range(3), repeat=len(pairs)):
        adj = np.zeros((n, n), dtype=np.int8)

        for (i, j), choice in zip(pairs, choices):
            if choice == 1:
                adj[i, j] = 1
            elif choice == 2:
                adj[j, i] = 1

        if is_dag(adj):
            dags.append(adj)

    return dags



def cpdag_matrices(adj):
    """兼容 to_cpdag 返回边列表或邻接矩阵的情况。"""
    n = adj.shape[0]
    raw_directed, raw_undirected = to_cpdag(adj)

    def as_matrix(raw, symmetric=False):
        arr = np.asarray(raw)
        mat = np.zeros((n, n), dtype=np.int8)

        if arr.size == 0:
            return mat

        if arr.shape == (n, n):
            mat = arr.astype(np.int8).copy()
            if symmetric:
                mat = np.triu(mat, 1)
                mat = mat + mat.T
            return mat

        edges = arr.reshape(-1, 2).astype(int)
        for u, v in edges:
            mat[u, v] = 1
            if symmetric:
                mat[v, u] = 1
        return mat

    directed = as_matrix(raw_directed)
    undirected = as_matrix(raw_undirected, symmetric=True)
    return directed, undirected


def cpdag_signature(adj):
    """使用 CPDAG 邻接矩阵构造 MEC 分组键。"""
    directed, undirected = cpdag_matrices(adj)
    upper = np.triu(undirected, 1)
    undirected_edges = tuple(
        (int(u), int(v))
        for u, v in zip(*np.where(upper))
    )
    return (
        directed.shape,
        directed.tobytes(),
        undirected_edges,
    )


def role_from_counts(indeg, outdeg):
    """严格复现项目 derive_roles 的判定顺序。"""
    if indeg == 0 and outdeg >= 1:
        return COORD
    elif outdeg == 0 and indeg >= 1:
        return TERM
    elif indeg >= 2:
        return TERM
    return RELAY


def analyze_mec(members):
    """比较实际角色集合与 CPDAG 度数判据预测的角色集合。"""
    representative = members[0]
    directed, undirected = cpdag_matrices(representative)

    n = representative.shape[0]

    a = directed.sum(axis=0).astype(int)  # 确定性入度
    b = directed.sum(axis=1).astype(int)  # 确定性出度
    k = np.zeros(n, dtype=int)

    neighbors = [[] for _ in range(n)]
    for u, v in zip(*np.where(np.triu(undirected, 1))):
        u, v = int(u), int(v)
        k[u] += 1
        k[v] += 1
        neighbors[u].append(v)
        neighbors[v].append(u)

    actual_role_sets = [set() for _ in range(n)]
    x_sets = [set() for _ in range(n)]

    for adj in members:
        roles = derive_roles(adj)

        for v in range(n):
            actual_role_sets[v].add(int(roles[v]))

            # 当前合法 DAG 扩展中，v 指向的无向边数量
            x = sum(int(adj[v, w]) for w in neighbors[v])
            x_sets[v].add(x)

    predicted_role_sets = []

    for v in range(n):
        predicted = set()

        for x in x_sets[v]:
            indeg = int(a[v] + k[v] - x)
            outdeg = int(b[v] + x)

            predicted.add(role_from_counts(indeg, outdeg))

        predicted_role_sets.append(predicted)

    mismatches = []

    for v in range(n):
        if actual_role_sets[v] != predicted_role_sets[v]:
            mismatches.append({
                "node": v,
                "actual": actual_role_sets[v],
                "predicted": predicted_role_sets[v],
                "x_values": x_sets[v],
                "a": int(a[v]),
                "b": int(b[v]),
                "k": int(k[v]),
            })

    actual_stable = all(len(s) == 1 for s in actual_role_sets)
    predicted_stable = all(len(s) == 1 for s in predicted_role_sets)

    return {
        "size": len(members),
        "undirected_edges": len(undirected),
        "actual_stable": actual_stable,
        "predicted_stable": predicted_stable,
        "mismatches": mismatches,
        "actual_role_sets": actual_role_sets,
        "predicted_role_sets": predicted_role_sets,
    }


def main():
    dags = enumerate_dags(N)

    mec_groups = {}
    for adj in dags:
        key = cpdag_signature(adj)
        mec_groups.setdefault(key, []).append(adj)

    results = [
        analyze_mec(members)
        for members in mec_groups.values()
    ]

    mismatch_count = sum(
        len(r["mismatches"]) for r in results
    )

    stability_mismatch = sum(
        r["actual_stable"] != r["predicted_stable"]
        for r in results
    )

    actual_stable_count = sum(
        r["actual_stable"] for r in results
    )

    print("=" * 60)
    print("EXHAUSTIVE ROLE IDENTIFIABILITY VALIDATION")
    print("=" * 60)

    print(f"Number of DAGs: {len(dags)}")
    print(f"Number of MECs: {len(mec_groups)}")
    print(f"Expected for n=4: 543 DAGs, 185 MECs")

    print("\nMEC size distribution:")
    print(dict(sorted(Counter(r["size"] for r in results).items())))

    print("\nRole partition stability:")
    print(f"Actual stable MECs: {actual_stable_count}/{len(results)}")
    print(f"Predicted stable MECs: "
          f"{sum(r['predicted_stable'] for r in results)}/{len(results)}")

    print("\nNode-level formula mismatches:", mismatch_count)
    print("MEC-level stability mismatches:", stability_mismatch)

    if mismatch_count:
        print("\nFirst node-level counterexamples:")
        shown = 0
        for mec_id, result in enumerate(results):
            for item in result["mismatches"]:
                print(f"MEC {mec_id}: {item}")
                shown += 1
                if shown >= 10:
                    break
            if shown >= 10:
                break

    print("\nFinal result:")
    if len(dags) != 543 or len(mec_groups) != 185:
        print("WARNING: DAG/MEC counts differ from the known n=4 baseline.")
        print("Check CPDAG conversion and MEC grouping.")
    elif mismatch_count == 0 and stability_mismatch == 0:
        print("PASS: The degree-set formula matches derive_roles "
              "for every enumerated MEC.")
    else:
        print("FAIL: Counterexamples found. The theoretical criterion "
              "needs revision.")


if __name__ == "__main__":
    main()
