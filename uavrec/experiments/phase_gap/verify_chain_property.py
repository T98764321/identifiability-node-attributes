"""修正版 v3：输出 MEC 抽样中的角色翻转概率（而非布尔值）。
用法:
    python -m uavrec.experiments.phase_gap.verify_chain_property
"""
import numpy as np
import pandas as pd
from uavrec.graph.cpdag import to_cpdag
from uavrec.generator.params import TopoParams
from uavrec.generator.topology import generate_batch
from uavrec.mec.sampler import sample_equivalent_dag
from uavrec.mec.role import derive_roles, COORD, RELAY, TERM
from uavrec.graph.dag import topological_sort

def to_markdown(df):
    cols = df.columns
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx, row in df.iterrows():
        lines.append(f"| {idx} | " + " | ".join(str(val) for val in row.values) + " |")
    return "\n".join(lines)

def derive_roles_topo(adj: np.ndarray) -> np.ndarray:
    n = adj.shape[0]
    order = topological_sort(adj)
    depth = np.zeros(n, dtype=int)
    for u in order:
        for v in np.where(adj[u] > 0)[0]:
            depth[v] = max(depth[v], depth[u] + 1)
    max_depth = max(depth) if n > 0 else 0
    roles = np.ones(n, dtype=np.int8)
    for v in range(n):
        if depth[v] == 0: roles[v] = COORD
        elif depth[v] == max_depth: roles[v] = TERM
        else: roles[v] = RELAY
    return roles

def get_chain_stats(p: TopoParams, N: int, K_mec: int, rng):
    n = p.n_nodes()
    adj_batch, _ = generate_batch(p, N, rng)
    records = []

    for i in range(N):
        adj = adj_batch[i]
        d_edges, u_edges = to_cpdag(adj)

        roles_topo_orig = derive_roles_topo(adj)

        mecs_roles = []
        mecs_roles_topo = []
        for _ in range(K_mec):
            eq = sample_equivalent_dag(d_edges, u_edges, n, rng)
            if eq is not None:
                mecs_roles.append(derive_roles(eq))
                mecs_roles_topo.append(derive_roles_topo(eq))

        if not mecs_roles:
            continue

        for c in range(p.n_coord):
            for r in range(p.n_coord, p.n_coord + p.n_coord * p.branching):
                if adj[c, r] == 0: continue
                for t in range(n - p.resolved_n_term(), n):
                    if adj[r, t] == 0: continue

                    out_c = int(adj[c].sum())
                    in_t = int(adj[:, t].sum())

                    # 计算概率（比例），而不是布尔值
                    local_flip_prob = sum(
                        1 for rm in mecs_roles
                        if (rm[c] != COORD or rm[r] != RELAY or rm[t] != TERM)
                    ) / len(mecs_roles)

                    topo_flip_prob = sum(
                        1 for rt in mecs_roles_topo
                        if (rt[c] != roles_topo_orig[c] or
                            rt[r] != roles_topo_orig[r] or
                            rt[t] != roles_topo_orig[t])
                    ) / len(mecs_roles_topo)

                    records.append({
                        "out_C": out_c,
                        "in_T": in_t,
                        "local_flip_prob": local_flip_prob,
                        "topo_flip_prob": topo_flip_prob
                    })
    return pd.DataFrame(records)

def main():
    rng = np.random.default_rng(42)
    N_graphs = 100
    K_mec = 20

    configs = [
        ("对照组: 无分叉, 无汇聚", TopoParams(n_coord=3, branching=1, depth=1, backup=False, p_backup=0.0, term_conc=1, n_term=None)),
        ("实验组A: 仅入口分叉", TopoParams(n_coord=3, branching=3, depth=1, backup=False, p_backup=0.0, term_conc=1, n_term=None)),
        ("实验组B: 仅出口汇聚", TopoParams(n_coord=3, branching=1, depth=1, backup=False, p_backup=0.0, term_conc=3, n_term=None)),
        ("实验组C: 既有分叉又有汇聚", TopoParams(n_coord=3, branching=3, depth=1, backup=False, p_backup=0.0, term_conc=3, n_term=None)),
    ]

    print("开始运行修正版对照实验...\n")

    for name, p in configs:
        print(f"=== {name} (b={p.branching}, kappa={p.term_conc}) ===")
        df = get_chain_stats(p, N=N_graphs, K_mec=K_mec, rng=rng)

        if df.empty:
            print("未提取到链结构。\n")
            continue

        df["group"] = "Other"
        df.loc[df["out_C"] == 1, "group"] = "Out(C)=1"
        df.loc[df["out_C"] >= 2, "group"] = "Out(C)>=2"
        df.loc[df["in_T"] >= 2, "group"] = "In(T)>=2"

        group_df = df.groupby("group").agg(
            链数量=("local_flip_prob", "count"),
            局部角色翻转概率=("local_flip_prob", "mean"),
            拓扑角色翻转概率=("topo_flip_prob", "mean")
        ).round(4)

        print(to_markdown(group_df))
        print("\n")

if __name__ == "__main__":
    main()