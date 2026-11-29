import numpy as np
import pandas as pd
from pathlib import Path

from uavrec.generator.params import TopoParams
from uavrec.generator.topology import generate_batch
from uavrec.graph.cpdag import to_cpdag


# ------------------------------------------------------------
# 1. 与历史实验完全一致的参数和种子
# ------------------------------------------------------------

N_COORD = 4
BRANCHINGS = [1, 2, 3]
DEPTH = 3
BACKUP = False
P_BACKUP = 0.3
TERM_CONC = 3
N_TERM = 8
N_RELAY_PER_COORD = 6

N_PER_POINT = 200
TOPOLOGY_LIMIT = 30
BASE_SEED = 20261129

DATA_FILES = {
    "chain1": "data/phase_gap/mcmc_longchain_chain1_nodes.parquet",
    "rep2": "data/phase_gap/mcmc_longchain_rep2_nodes.parquet",
}


def topology_seed(branching):
    return (
        BASE_SEED * 1_000_003
        + N_COORD * 1009
        + branching * 101
        + DEPTH * 11
        + int(BACKUP) * 3
        + TERM_CONC
    ) % (2**32)


# ------------------------------------------------------------
# 2. 精确最大团算法：bitset branch-and-bound
# ------------------------------------------------------------

def exact_clique_number(vertex_mask, adjacency_masks):
    """
    精确计算由 vertex_mask 指定的诱导子图的最大团数。
    adjacency_masks[v] 是顶点 v 的邻接 bitset。
    """
    best = 0

    def expand(candidates, size):
        nonlocal best

        while candidates:
            if size + candidates.bit_count() <= best:
                return

            bit = candidates & -candidates
            v = bit.bit_length() - 1
            candidates ^= bit

            new_candidates = candidates & adjacency_masks[v]

            if size + 1 > best:
                best = size + 1

            if new_candidates:
                expand(new_candidates, size + 1)

    expand(vertex_mask, 0)
    return best


# ------------------------------------------------------------
# 3. 从 DAG 和 CPDAG 计算节点结构量及 omega
# ------------------------------------------------------------

def audit_one_dag(adj):
    n = adj.shape[0]

    directed, undirected = to_cpdag(adj)

    # CPDAG 中确定的入边数 a_v、出边数 b_v
    a = np.zeros(n, dtype=int)
    b = np.zeros(n, dtype=int)

    for u, v in directed:
        b[u] += 1
        a[v] += 1

    # CPDAG 无向度数 k_v
    k = np.zeros(n, dtype=int)

    # 无向骨架邻接 bitset
    undir_masks = [0] * n

    for u, v in undirected:
        k[u] += 1
        k[v] += 1
        undir_masks[u] |= 1 << v
        undir_masks[v] |= 1 << u

    # 对每个 v，计算 H_v = G_undir[N_undir(v)] 的 clique number
    omega = np.zeros(n, dtype=int)

    for v in range(n):
        neighbors = undir_masks[v]

        # H_v 中每个顶点的邻接关系仍来自 CPDAG 无向边
        local_adj = [
            undir_masks[u] & neighbors
            for u in range(n)
        ]

        omega[v] = exact_clique_number(neighbors, local_adj)

    return {
        "a": a,
        "b": b,
        "k": k,
        "omega": omega,
        "orig_indeg": adj.sum(axis=0).astype(int),
        "orig_outdeg": adj.sum(axis=1).astype(int),
    }


# ------------------------------------------------------------
# 4. 重建每个 branching 的前30张拓扑
# ------------------------------------------------------------

def reconstruct(branching):
    p = TopoParams(
        n_coord=N_COORD,
        branching=branching,
        depth=DEPTH,
        backup=BACKUP,
        p_backup=P_BACKUP,
        term_conc=TERM_CONC,
        n_term=N_TERM,
        n_relay_per_coord=N_RELAY_PER_COORD,
    )

    seed = topology_seed(branching)
    rng = np.random.default_rng(seed)

    batch, _ = generate_batch(p, N_PER_POINT, rng)

    if len(batch) != N_PER_POINT:
        raise RuntimeError("生成的拓扑数量不正确")

    print(
        f"branching={branching}: seed={seed}, "
        f"nodes={p.n_nodes()}, "
        f"reconstructed={TOPOLOGY_LIMIT}"
    )

    return batch[:TOPOLOGY_LIMIT]


# ------------------------------------------------------------
# 5. 对照两份历史数据，逐节点严格核对
# ------------------------------------------------------------

all_rows = []
topology_checks = []

for branching in BRANCHINGS:
    batch = reconstruct(branching)

    for topology_id, adj in enumerate(batch):
        structural = audit_one_dag(adj)

        for chain, path in DATA_FILES.items():
            df = pd.read_parquet(path)

            hist = df[
                (df["branching"] == branching)
                & (df["topology_id"] == topology_id)
            ].sort_values("node_id")

            n = adj.shape[0]

            if len(hist) != n:
                raise AssertionError(
                    f"{chain}: branching={branching}, "
                    f"topology={topology_id}: "
                    f"历史节点数={len(hist)}, 预期={n}"
                )

            if hist["node_id"].tolist() != list(range(n)):
                raise AssertionError(
                    f"{chain}: node_id 不连续或顺序不正确"
                )

            comparisons = {
                "orig_indeg": structural["orig_indeg"],
                "orig_outdeg": structural["orig_outdeg"],
                "cpdag_a": structural["a"],
                "cpdag_b": structural["b"],
                "cpdag_k": structural["k"],
            }

            for col, values in comparisons.items():
                actual = hist[col].to_numpy(dtype=int)
                if not np.array_equal(actual, values):
                    bad = np.where(actual != values)[0]
                    raise AssertionError(
                        f"{chain}: branching={branching}, "
                        f"topology={topology_id}, field={col}, "
                        f"mismatch_nodes={bad[:10].tolist()}"
                    )

            topology_checks.append({
                "chain": chain,
                "branching": branching,
                "topology_id": topology_id,
                "nodes": n,
                "all_structural_fields_match": True,
            })

            # 只需保存一次结构结果；两个链的拓扑应完全相同
            if chain == "chain1":
                for v in range(n):
                    all_rows.append({
                        "branching": branching,
                        "topology_id": topology_id,
                        "node_id": v,
                        "orig_indeg": structural["orig_indeg"][v],
                        "orig_outdeg": structural["orig_outdeg"][v],
                        "a": structural["a"][v],
                        "b": structural["b"][v],
                        "k": structural["k"][v],
                        "omega": structural["omega"][v],
                        "selected_a0_bpos_kpos": bool(
                            structural["a"][v] == 0
                            and structural["b"][v] > 0
                            and structural["k"][v] > 0
                        ),
                    })

print("\n" + "=" * 76)
print("HISTORICAL TOPOLOGY / CPDAG RECONSTRUCTION")
print("=" * 76)

checks = pd.DataFrame(topology_checks)
print(checks.groupby("chain").agg(
    topologies=("topology_id", "count"),
    nodes=("nodes", "sum"),
    all_match=("all_structural_fields_match", "all"),
).to_string())

if not checks["all_structural_fields_match"].all():
    raise AssertionError("历史结构核对失败")

result = pd.DataFrame(all_rows)

# ------------------------------------------------------------
# 6. omega 分布
# ------------------------------------------------------------

print("\n" + "=" * 76)
print("OMEGA DISTRIBUTION: ALL NODES")
print("=" * 76)

print(
    result.groupby(["branching", "omega"])
    .size()
    .unstack(fill_value=0)
    .to_string()
)

selected = result[result["selected_a0_bpos_kpos"]].copy()

print("\n" + "=" * 76)
print("OMEGA DISTRIBUTION: a=0, b>0, k>0")
print("=" * 76)

print("selected node count:", len(selected))

if len(selected):
    print(
        selected.groupby(["branching", "omega"])
        .size()
        .unstack(fill_value=0)
        .to_string()
    )

    print("\nSelected-node omega summary:")
    print(selected["omega"].describe().to_string())

    print("\nSelected nodes with omega >= 2:")
    bad = selected[selected["omega"] >= 2]
    print("count:", len(bad))

    if len(bad):
        print(bad.head(30).to_string(index=False))
else:
    print("No selected nodes.")

# ------------------------------------------------------------
# 7. 保存完整结果
# ------------------------------------------------------------

out_nodes = Path("data/phase_gap/omega_structural_audit_nodes.csv")
out_summary = Path("data/phase_gap/omega_structural_audit_summary.csv")

result.to_csv(out_nodes, index=False)

summary = (
    result.groupby(["branching", "omega"])
    .size()
    .rename("node_count")
    .reset_index()
)
summary.to_csv(out_summary, index=False)

print("\nSaved:")
print(out_nodes)
print(out_summary)

print("\n" + "=" * 76)
print("FINAL STRUCTURAL CHECK")
print("=" * 76)

if len(selected) and (selected["omega"] <= 1).all():
    print("PASS: every selected node has omega <= 1.")
    print(
        "The PEO direction-support theorem therefore gives "
        "at most one incoming undirected edge at these nodes."
    )
    print(
        "Consequently, these nodes cannot satisfy the A/B "
        "disagreement condition."
    )
elif len(selected):
    print("NOT CONFIRMED: some selected nodes have omega >= 2.")
    print("Do not infer A/B structural equivalence from omega.")
else:
    print("No selected nodes; inspect the structural conditions.")

print("\nALL RECONSTRUCTION CHECKS PASSED.")
