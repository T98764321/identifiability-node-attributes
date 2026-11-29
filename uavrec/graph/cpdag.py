"""给定合法 DAG 邻接矩阵，构造 CPDAG。

实际构造路径使用内置 Meek R1-R4 规则：
1. 初始化原 DAG 中的所有非屏蔽碰撞；
2. 迭代应用 Meek R1-R4，直到达到定向闭包。

注意：当前 to_cpdag() 不调用 pyAgrum。
返回格式：(directed_edges, undirected_edges)。
"""
import numpy as np

try:
    import pyagrum as gum
    _HAS_PYAGRUM = True
except Exception:
    _HAS_PYAGRUM = False


def _to_cpdag_pyagrum(adj: np.ndarray):
    n = adj.shape[0]
    bn = gum.BayesNet()
    for i in range(n):
        bn.add(gum.LabelizedVariable(f"X{i}", f"X{i}", 2))
    for u in range(n):
        for v in np.where(adj[u] > 0)[0]:
            bn.addArc(f"X{u}", f"X{v}")
    cp = gum.EssentialGraph(bn).pdag()
    # pyagrum CPDAG API：arcs() 返回 compelled 有向边，edges() 返回无向边
    directed = [(int(u), int(v)) for (u, v) in cp.arcs()]
    undirected = [(int(u), int(v)) for (u, v) in cp.edges()]
    return directed, undirected




def _validate_dag_adjacency(adj):
    """Validate and normalize a binary DAG adjacency matrix."""
    A = np.asarray(adj)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("DAG adjacency matrix must be square.")

    try:
        finite = np.all(np.isfinite(A))
    except TypeError as exc:
        raise ValueError(
            "DAG adjacency matrix must contain numeric values."
        ) from exc

    if not finite:
        raise ValueError(
            "DAG adjacency matrix must contain finite values."
        )

    if not np.all(np.isin(A, [0, 1])):
        raise ValueError(
            "DAG adjacency matrix must be binary (0/1)."
        )

    A = A.astype(np.int8, copy=False)

    if np.any(np.diag(A)):
        raise ValueError(
            "DAG adjacency matrix must not contain self-loops."
        )

    if np.any((A > 0) & (A.T > 0)):
        raise ValueError(
            "DAG adjacency matrix contains reciprocal edges."
        )

    # Kahn's algorithm.
    n = A.shape[0]
    indegree = A.sum(axis=0).astype(int)
    queue = [
        int(v) for v in range(n)
        if indegree[v] == 0
    ]

    visited = 0
    head = 0

    while head < len(queue):
        u = queue[head]
        head += 1
        visited += 1

        for v in np.flatnonzero(A[u]):
            v = int(v)
            indegree[v] -= 1

            if indegree[v] == 0:
                queue.append(v)

    if visited != n:
        raise ValueError(
            "Input adjacency matrix contains a directed cycle."
        )

    return A


def _to_cpdag_meek(adj: np.ndarray):
    n = adj.shape[0]
    skel = ((adj + adj.T) > 0).astype(np.int8)
    directed = np.zeros((n, n), dtype=np.int8)  # directed[u,v]=1 表示 u->v

    # Step 1: 固定所有 v-structure
    for v in range(n):
        parents = np.where(adj[:, v] > 0)[0]
        for i in range(len(parents)):
            for j in range(i + 1, len(parents)):
                u, w = int(parents[i]), int(parents[j])
                if skel[u, w] == 0:
                    directed[u, v] = 1
                    directed[w, v] = 1

    def undirected_pair(a, b):
        return skel[a, b] and not directed[a, b] and not directed[b, a]

    # Step 2: Meek 规则 R1-R4 迭代至收敛
    changed = True
    while changed:
        changed = False
        for u in range(n):
            for v in range(n):
                if not undirected_pair(u, v):
                    continue
                # R1: 存在 w 使 w->u 且 w 与 v 不相邻
                if any(directed[w, u] and skel[w, v] == 0 for w in range(n)):
                    directed[u, v] = 1; changed = True; continue
                # R2: 存在 w 使 u->w->v
                if any(directed[u, w] and directed[w, v] for w in range(n)):
                    directed[u, v] = 1; changed = True; continue
                # R3:
                # u-v, u-c, u-d 无向；
                # c->v, d->v；
                # c,d 不相邻 → u->v
                hit = False
                for c in range(n):
                    if not undirected_pair(u, c):
                        continue
                    if not directed[c, v]:
                        continue

                    for d in range(n):
                        if d == c or d == u or d == v:
                            continue
                        if not undirected_pair(u, d):
                            continue
                        if not directed[d, v]:
                            continue
                        if skel[c, d] == 0:
                            directed[u, v] = 1
                            changed = True
                            hit = True
                            break

                    if hit:
                        break

                if hit:
                    continue
                # R4: u-v, u-c 无向；
                # c->d->v，且 c 与 v 不相邻 → u->v
                for c in range(n):
                    if not undirected_pair(u, c):
                        continue
                    if skel[c, v] != 0:
                        continue

                    for d in range(n):
                        if d == u or d == c or d == v:
                            continue
                        if directed[c, d] and directed[d, v]:
                            directed[u, v] = 1
                            changed = True
                            break

                    if directed[u, v]:
                        break

    d_edges = [(u, v) for u in range(n) for v in range(n) if directed[u, v]]
    u_edges = [(u, v) for u in range(n) for v in range(u + 1, n)
               if skel[u, v] and not directed[u, v] and not directed[v, u]]
    return d_edges, u_edges


def to_cpdag(adj: np.ndarray):
    """Construct a CPDAG from a validated DAG adjacency matrix."""
    adj = _validate_dag_adjacency(adj)
    return _to_cpdag_meek(adj)
