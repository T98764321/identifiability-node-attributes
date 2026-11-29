"""功能拓扑生成器：支持原始模式和固定节点规模模式。"""
import numpy as np
from .params import TopoParams


def relay_id(p: TopoParams, c: int, j: int, k: int) -> int:
    if p.n_relay_per_coord is None:
        return p.n_coord + c * p.branching * p.depth + j * p.depth + k

    return p.n_coord + c * p.n_relay_per_coord + j


def term_id(p: TopoParams, t: int) -> int:
    return p.n_coord + p.resolved_n_relay() + t


def _upstream_pool(p: TopoParams):
    if p.n_relay_per_coord is not None:
        return np.array([
            relay_id(p, c, j, 0)
            for c in range(p.n_coord)
            for j in range(p.n_relay_per_coord)
        ], dtype=np.int64)

    return np.array([
        relay_id(p, c, j, k)
        for c in range(p.n_coord)
        for j in range(p.branching)
        for k in range(p.depth)
    ], dtype=np.int64)






# 精确同构分类得到的17种有根树代表。
# parents[v-1] 是局部中继节点v的父节点，0表示协调节点。
_FIXED_SKELETON_TEMPLATES = {
    1: [
        (0, 1, 1, 1, 1, 2),
        (0, 1, 1, 1, 2, 2),
        (0, 1, 1, 1, 2, 3),
        (0, 1, 1, 2, 2, 2),
        (0, 1, 1, 2, 2, 3),
        (0, 1, 2, 2, 2, 2),
    ],
    2: [
        (0, 0, 1, 1, 1, 3),
        (0, 0, 1, 1, 2, 3),
        (0, 0, 1, 1, 2, 5),
        (0, 0, 1, 1, 3, 3),
        (0, 0, 1, 1, 3, 4),
        (0, 0, 1, 2, 3, 3),
        (0, 0, 1, 2, 3, 4),
        (0, 0, 1, 3, 3, 3),
    ],
    3: [
        (0, 0, 0, 1, 1, 4),
        (0, 0, 0, 1, 2, 4),
        (0, 0, 0, 1, 4, 4),
    ],
}


def _fixed_skeleton_edges(branching, rng, template_index):
    """取指定非同构骨架代表，并随机置换六个中继节点标签。"""
    parents = _FIXED_SKELETON_TEMPLATES[branching][template_index]
    permutation = rng.permutation(np.arange(1, 7))

    edges = []
    for v, parent in enumerate(parents, start=1):
        mapped_v = int(permutation[v - 1])
        mapped_parent = 0 if parent == 0 else int(permutation[parent - 1])
        edges.append((mapped_parent, mapped_v))

    return edges


def generate_batch(p: TopoParams, N: int, rng: np.random.Generator):
    """返回邻接矩阵批次和 ground-truth 角色。"""
    n = p.n_nodes()
    adj = np.zeros((N, n, n), dtype=np.int8)

    fixed = p.n_relay_per_coord is not None

    if fixed:
        if p.n_relay_per_coord != 6:
            raise ValueError(
                "Fixed-size topology currently requires "
                "n_relay_per_coord=6"
            )
        if p.depth != 3:
            raise ValueError("Fixed-size topology requires depth=3")
        if p.branching not in (1, 2, 3):
            raise ValueError("Fixed-size branching must be 1, 2, or 3")

        # 分层均衡抽取非同构骨架，再独立随机置换中继节点标签。
        skeleton_templates = _FIXED_SKELETON_TEMPLATES[p.branching]
        n_templates = len(skeleton_templates)
        n_slots = N * p.n_coord

        # 各类别在当前批次中的出现次数最多相差1。
        template_ids = np.tile(
            np.arange(n_templates),
            (n_slots + n_templates - 1) // n_templates
        )[:n_slots]
        rng.shuffle(template_ids)

        for i in range(N):
            for c in range(p.n_coord):
                slot = i * p.n_coord + c
                edges = _fixed_skeleton_edges(
                    p.branching, rng, int(template_ids[slot])
                )
                for u, v in edges:
                    src = c if u == 0 else relay_id(p, c, u - 1, 0)
                    dst = relay_id(p, c, v - 1, 0)
                    adj[i, src, dst] = 1

    else:
        for c in range(p.n_coord):
            for j in range(p.branching):
                adj[:, c, relay_id(p, c, j, 0)] = 1
                for k in range(p.depth - 1):
                    u = relay_id(p, c, j, k)
                    v = relay_id(p, c, j, k + 1)
                    adj[:, u, v] = 1

    # 备份边：仅在原始深度链模式下启用
    if p.backup and p.depth >= 2 and not fixed:
        for c in range(p.n_coord):
            for j in range(p.branching):
                for k in range(p.depth - 1):
                    cands = [
                        relay_id(p, c, j2, k2)
                        for j2 in range(p.branching)
                        for k2 in range(k + 1, p.depth)
                        if j2 != j or k2 >= k + 2
                    ]
                    if not cands:
                        continue
                    mask = rng.random(N) < p.p_backup
                    choice = rng.integers(0, len(cands), size=N)
                    for i in np.where(mask)[0]:
                        adj[i, relay_id(p, c, j, k), cands[choice[i]]] = 1

    # 末端汇聚边
    pool = _upstream_pool(p)
    kappa = min(p.term_conc, len(pool))

    if fixed:
        n_term = p.resolved_n_term()
        degree_sequence = p.terminal_degree_sequence

        if degree_sequence is None:
            # 旧行为：每个末端节点具有相同入度。
            if n_term * kappa != len(pool):
                raise ValueError(
                    "Fixed-size balanced terminal assignment requires "
                    "n_term * term_conc == total relay nodes; "
                    f"got {n_term} * {kappa} != {len(pool)}"
                )
            degree_sequence = (kappa,) * n_term
        else:
            degree_sequence = tuple(int(x) for x in degree_sequence)
            if len(degree_sequence) != n_term:
                raise ValueError(
                    "terminal_degree_sequence length must equal n_term; "
                    f"got {len(degree_sequence)} != {n_term}"
                )
            if any(x < 1 for x in degree_sequence):
                raise ValueError(
                    "Every terminal must receive at least one relay"
                )
            if sum(degree_sequence) != len(pool):
                raise ValueError(
                    "terminal_degree_sequence must sum to total relay nodes; "
                    f"got {sum(degree_sequence)} != {len(pool)}"
                )

        for i in range(N):
            shuffled = rng.permutation(pool)
            # 随机打乱入度序列对应的末端标签，避免固定末端编号效应。
            degrees = np.asarray(degree_sequence, dtype=int)
            degrees = degrees[rng.permutation(n_term)]

            offset = 0
            for t, degree in enumerate(degrees):
                parents = shuffled[offset:offset + int(degree)]
                adj[i, parents, term_id(p, t)] = 1
                offset += int(degree)

            assert offset == len(pool)
    else:
        for t in range(p.resolved_n_term()):
            v = term_id(p, t)

            if kappa >= len(pool):
                idx = np.tile(np.arange(len(pool)), (N, 1))
            else:
                rand = rng.random((N, len(pool)))
                idx = np.argpartition(rand, kappa, axis=1)[:, :kappa]

            parents = pool[idx]
            rows = np.repeat(np.arange(N), kappa)
            adj[rows, parents.ravel(), v] = 1

    roles = np.ones(n, dtype=np.int8)
    roles[:p.n_coord] = 0
    roles[n - p.resolved_n_term():] = 2

    return adj, roles
