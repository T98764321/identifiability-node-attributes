"""DAG 基础工具：邻接矩阵上的拓扑排序、无环校验、骨架提取。"""
import numpy as np


def topological_sort(adj: np.ndarray):
    n = adj.shape[0]
    indeg = adj.sum(axis=0).astype(int)
    stack = [i for i in range(n) if indeg[i] == 0]
    order = []
    while stack:
        u = stack.pop()
        order.append(u)
        for v in np.where(adj[u] > 0)[0]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    if len(order) != n:
        raise ValueError("graph contains a cycle")
    return order


def is_dag(adj: np.ndarray) -> bool:
    try:
        topological_sort(adj)
        return True
    except ValueError:
        return False


def skeleton(adj: np.ndarray) -> np.ndarray:
    return ((adj + adj.T) > 0).astype(np.int8)