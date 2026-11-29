import numpy as np
import pandas as pd
from pathlib import Path

from uavrec.graph.cpdag import to_cpdag
from uavrec.generator.params import TopoParams
from uavrec.generator.topology import generate_batch


OUT = Path("data/phase_gap")
OUT.mkdir(parents=True, exist_ok=True)

CHAIN_FILES = {
    "chain1": OUT / "mcmc_longchain_chain1_nodes.parquet",
    "chain2": OUT / "mcmc_longchain_rep2_nodes.parquet",
}

ROLE_NAMES = {0: "COORD", 1: "RELAY", 2: "TERM"}


def role_from_degrees(indeg, outdeg):
    """严格复现项目 derive_roles 的条件顺序。"""
    if indeg == 0 and outdeg >= 1:
        return 0
    elif outdeg == 0 and indeg >= 1:
        return 2
    elif indeg >= 2:
        return 2
    return 1


def clique_number(vertices, adj):
    """精确枚举小规模诱导子图的最大团。"""
    vertices = list(vertices)
    m = len(vertices)
    best = 0

    for mask in range(1 << m):
        size = mask.bit_count()
        if size <= best:
            continue

        selected = [
            vertices[i] for i in range(m)
            if mask & (1 << i)
        ]

        if all(
            v in adj[u]
            for i, u in enumerate(selected)
            for v in selected[i + 1:]
        ):
            best = size

    return best


def role_support(a, b, k, omega):
    """根据一般弦图理论公式计算角色支持集。"""
    x_support = list(range(k - omega, k + 1))
    roles = set()

    for x in x_support:
        indeg = a + k - x
        outdeg = b + x
        roles.add(role_from_degrees(indeg, outdeg))

    return x_support, roles


def observed_support(row):
    """从 MCMC 的 x_count 列恢复实际观察支持集。"""
    k = int(row["cpdag_k"])
    a = int(row["cpdag_a"])
    b = int(row["cpdag_b"])

    xs = []
    roles = set()

    for x in range(k + 1):
        col = f"x_count_{x}"
        if col not in row.index:
            continue

        value = row[col]
        if pd.notna(value) and value > 0:
            xs.append(x)
            roles.add(
                role_from_degrees(
                    a + k - x,
                    b + x
                )
            )

    return xs, roles


def names(values):
    return "|".join(ROLE_NAMES[x] for x in sorted(values))


def edge_list_to_sets(edges, n):
    result = [set() for _ in range(n)]
    for u, v in edges:
        u, v = int(u), int(v)
        result[u].add(v)
        result[v].add(u)
    return result


def main():
    print("Loading two MCMC node datasets...")

    chains = {}
    for name, path in CHAIN_FILES.items():
        df = pd.read_parquet(path)
        chains[name] = df

        print(
            name,
            "shape =", df.shape,
            "branchings =", sorted(df.branching.unique()),
            "topology IDs =", sorted(df.topology_id.unique())
        )

    # 使用第一条链的拓扑键作为重建目标
    base = chains["chain1"]
    topology_keys = (
        base[["branching", "topology_id"]]
        .drop_duplicates()
        .sort_values(["branching", "topology_id"])
    )

    if len(topology_keys) != 90:
        raise RuntimeError(
            f"Expected 90 topologies, got {len(topology_keys)}"
        )

    # 检查两条链的节点键是否完全一致
    key_cols = ["branching", "topology_id", "node_id"]

    key1 = set(map(tuple, chains["chain1"][key_cols].to_numpy()))
    key2 = set(map(tuple, chains["chain2"][key_cols].to_numpy()))

    if key1 != key2:
        raise RuntimeError("Two chains have different node keys.")

    lookup = {
        name: df.set_index(key_cols)
        for name, df in chains.items()
    }

    detail_rows = []
    topology_check_rows = []

    print("\nReconstructing 90 original topologies...")

    for branching in [1, 2, 3]:
        params = TopoParams(
            n_coord=4,
            branching=branching,
            depth=3,
            backup=False,
            p_backup=0.3,
            term_conc=3,
            n_term=8,
            n_relay_per_coord=6,
        )

        seed = (
            20261129 * 1_000_003
            + params.n_coord * 1009
            + params.branching * 101
            + params.depth * 11
            + int(params.backup) * 3
            + params.term_conc
        ) % 2**32

        rng = np.random.default_rng(seed)
        adj_batch, _ = generate_batch(params, 200, rng)

        ids = sorted(
            topology_keys.loc[
                topology_keys.branching == branching,
                "topology_id"
            ].astype(int).tolist()
        )

        if ids != list(range(len(ids))):
            raise RuntimeError(
                f"Unexpected topology IDs for branching={branching}: {ids}"
            )

        print(
            f"branching={branching}, "
            f"reconstructed={len(ids)}, seed={seed}"
        )

        for topology_id in ids:
            adj = np.asarray(adj_batch[topology_id], dtype=np.int8)
            n = adj.shape[0]

            directed_edges, undirected_edges = to_cpdag(adj)

            directed_edges = [
                (int(u), int(v)) for u, v in directed_edges
            ]
            undirected_edges = [
                (int(u), int(v)) for u, v in undirected_edges
            ]

            undirected_adj = edge_list_to_sets(
                undirected_edges, n
            )

            a_values = np.zeros(n, dtype=int)
            b_values = np.zeros(n, dtype=int)

            for u, v in directed_edges:
                b_values[u] += 1
                a_values[v] += 1

            k_values = np.array(
                [len(undirected_adj[v]) for v in range(n)],
                dtype=int
            )

            indeg = adj.sum(axis=0).astype(int)
            outdeg = adj.sum(axis=1).astype(int)
            orig_roles = [
                role_from_degrees(indeg[v], outdeg[v])
                for v in range(n)
            ]

            topology_mismatches = 0

            for v in range(n):
                key = (branching, topology_id, v)

                r1 = lookup["chain1"].loc[key]
                r2 = lookup["chain2"].loc[key]

                # 独立检查原始 DAG 和 CPDAG 是否复现
                expected = {
                    "orig_role": orig_roles[v],
                    "orig_indeg": indeg[v],
                    "orig_outdeg": outdeg[v],
                    "cpdag_a": a_values[v],
                    "cpdag_b": b_values[v],
                    "cpdag_k": k_values[v],
                }

                for col, value in expected.items():
                    if int(r1[col]) != int(value):
                        topology_mismatches += 1
                    if int(r2[col]) != int(value):
                        topology_mismatches += 1

                # 计算 H_v 最大团
                omega = clique_number(
                    undirected_adj[v],
                    undirected_adj
                )

                a = int(a_values[v])
                b = int(b_values[v])
                k = int(k_values[v])

                theory_x, theory_roles = role_support(
                    a, b, k, omega
                )

                obs = {}
                for chain_name, row in [
                    ("chain1", r1),
                    ("chain2", r2),
                ]:
                    obs_x, obs_roles = observed_support(row)
                    obs[chain_name] = (obs_x, obs_roles)

                row = {
                    "branching": branching,
                    "topology_id": topology_id,
                    "node_id": v,
                    "orig_role": ROLE_NAMES[orig_roles[v]],
                    "orig_indeg": int(indeg[v]),
                    "orig_outdeg": int(outdeg[v]),
                    "a": a,
                    "b": b,
                    "k": k,
                    "omega": omega,
                    "theory_x_support": ",".join(
                        map(str, theory_x)
                    ),
                    "theory_role_support": names(theory_roles),
                    "theory_stable": len(theory_roles) == 1,
                }

                for chain_name in ["chain1", "chain2"]:
                    obs_x, obs_roles = obs[chain_name]

                    row[f"{chain_name}_x_support"] = ",".join(
                        map(str, obs_x)
                    )
                    row[f"{chain_name}_role_support"] = names(
                        obs_roles
                    )

                    row[f"{chain_name}_x_outside_theory"] = (
                        len(set(obs_x) - set(theory_x))
                    )
                    row[f"{chain_name}_theory_x_unobserved"] = (
                        len(set(theory_x) - set(obs_x))
                    )
                    row[f"{chain_name}_role_outside_theory"] = (
                        len(obs_roles - theory_roles)
                    )
                    row[f"{chain_name}_theory_role_unobserved"] = (
                        len(theory_roles - obs_roles)
                    )
                    row[f"{chain_name}_stable"] = (
                        len(obs_roles) == 1
                    )
                    row[f"{chain_name}_role_set_match"] = (
                        obs_roles == theory_roles
                    )

                detail_rows.append(row)

            topology_check_rows.append({
                "branching": branching,
                "topology_id": topology_id,
                "node_count": n,
                "reconstruction_mismatches": topology_mismatches,
            })

    detail = pd.DataFrame(detail_rows)
    topology_checks = pd.DataFrame(topology_check_rows)

    # 保存逐节点结果
    detail_path = OUT / "general_theory_node_detail.csv"
    detail.to_csv(detail_path, index=False)

    topology_path = OUT / "general_theory_topology_reconstruction.csv"
    topology_checks.to_csv(topology_path, index=False)

    # 汇总
    summary_rows = []

    for branching, group in detail.groupby("branching"):
        row = {
            "branching": branching,
            "n_nodes": len(group),
            "n_theory_stable": int(group.theory_stable.sum()),
        }

        for chain_name in ["chain1", "chain2"]:
            row[f"{chain_name}_role_set_match"] = int(
                group[f"{chain_name}_role_set_match"].sum()
            )
            row[f"{chain_name}_stable"] = int(
                group[f"{chain_name}_stable"].sum()
            )
            row[f"{chain_name}_role_outside_theory"] = int(
                group[f"{chain_name}_role_outside_theory"].sum()
            )
            row[f"{chain_name}_theory_role_unobserved"] = int(
                group[f"{chain_name}_theory_role_unobserved"].sum()
            )
            row[f"{chain_name}_x_outside_theory"] = int(
                group[f"{chain_name}_x_outside_theory"].sum()
            )
            row[f"{chain_name}_theory_x_unobserved"] = int(
                group[f"{chain_name}_theory_x_unobserved"].sum()
            )

        row["omega_max"] = int(group.omega.max())
        row["omega_distribution"] = str(
            group.omega.value_counts().sort_index().to_dict()
        )

        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary_path = OUT / "general_theory_validation_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n========== TOPOLOGY RECONSTRUCTION ==========")
    print(topology_checks.to_string(index=False))
    print(
        "Total reconstruction mismatches:",
        int(topology_checks.reconstruction_mismatches.sum())
    )

    print("\n========== GENERAL THEORY VALIDATION ==========")
    print(summary.to_string(index=False))

    print("\n========== OVERALL ==========")
    print("Node records:", len(detail))
    print("Maximum omega:", detail.omega.max())
    print("Theory stable nodes:", detail.theory_stable.sum())

    for chain_name in ["chain1", "chain2"]:
        print(f"\n{chain_name}:")
        for col in [
            f"{chain_name}_role_set_match",
            f"{chain_name}_role_outside_theory",
            f"{chain_name}_theory_role_unobserved",
            f"{chain_name}_x_outside_theory",
            f"{chain_name}_theory_x_unobserved",
        ]:
            print(col, int(detail[col].sum()))

    print("\nSaved:")
    print(detail_path)
    print(topology_path)
    print(summary_path)


if __name__ == "__main__":
    main()
