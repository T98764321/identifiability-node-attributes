"""从 DAG 结构导出角色分区，以及分区不一致率。"""
import numpy as np

COORD, RELAY, TERM = 0, 1, 2


def derive_roles(adj: np.ndarray) -> np.ndarray:
    """结构角色：
       源节点（入度 0、出度 ≥1）         -> COORD
       叶子节点（出度 0、入度 ≥1）       -> TERM
       汇聚节点（入度 ≥2）               -> TERM
       其余                              -> RELAY
    """
    n = adj.shape[0]
    indeg = adj.sum(axis=0)
    outdeg = adj.sum(axis=1)
    roles = np.full(n, RELAY, dtype=np.int8)
    for v in range(n):
        if indeg[v] == 0 and outdeg[v] >= 1:
            roles[v] = COORD
        elif outdeg[v] == 0 and indeg[v] >= 1:
            roles[v] = TERM
        elif indeg[v] >= 2:
            roles[v] = TERM
    return roles


def partition_mismatch(roles_a: np.ndarray, roles_b: np.ndarray) -> float:
    """
    Legacy metric: labeled node-role mismatch rate.
    Kept unchanged for backward compatibility.
    """
    return float(np.mean(roles_a != roles_b))


def label_mismatch(roles_a: np.ndarray, roles_b: np.ndarray) -> float:
    """Labeled node-role mismatch rate."""
    return float(np.mean(roles_a != roles_b))


def unlabeled_partition_mismatch(
    roles_a: np.ndarray,
    roles_b: np.ndarray,
) -> float:
    """
    Compare unlabeled partitions through pairwise co-membership.

    Returns the fraction of unordered node pairs whose same-block
    relation differs between the two role assignments.
    """
    roles_a = np.asarray(roles_a)
    roles_b = np.asarray(roles_b)

    if roles_a.ndim != 1 or roles_b.ndim != 1:
        raise ValueError("Role arrays must be one-dimensional.")

    if roles_a.shape != roles_b.shape:
        raise ValueError("Role arrays must have the same shape.")

    n = len(roles_a)
    if n < 2:
        return 0.0

    i, j = np.triu_indices(n, k=1)
    same_a = roles_a[i] == roles_a[j]
    same_b = roles_b[i] == roles_b[j]

    return float(np.mean(same_a != same_b))



def derive_roles_system_b(adj: np.ndarray) -> np.ndarray:
    """
    System B: source / relay / pure-sink roles.

    COORD: indegree == 0 and outdegree >= 1
    TERM:  outdegree == 0 and indegree >= 1
    RELAY: all remaining nodes, including isolated nodes.

    Unlike System A, indegree >= 2 alone does not imply TERM.
    """
    adj = np.asarray(adj)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError("adj must be a square matrix")

    indeg = adj.sum(axis=0)
    outdeg = adj.sum(axis=1)

    roles = np.full(adj.shape[0], RELAY, dtype=np.int8)
    roles[(indeg == 0) & (outdeg >= 1)] = COORD
    roles[(outdeg == 0) & (indeg >= 1)] = TERM
    return roles
