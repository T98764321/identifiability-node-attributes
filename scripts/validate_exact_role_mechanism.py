from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(".")
DATA = ROOT / "data" / "phase_gap"

FILES = {
    "chain1": DATA / "mcmc_longchain_chain1_nodes.parquet",
    "chain2": DATA / "mcmc_longchain_rep2_nodes.parquet",
}

ROLE_NAMES = {
    0: "COORD",
    1: "RELAY",
    2: "TERM",
}

OBSERVED_COLS = [
    "transition_to_coord_prob",
    "transition_to_relay_prob",
    "transition_to_term_prob",
]

def derive_role_from_degrees(indeg, outdeg):
    """严格复现 uavrec/mec/role.py 中的角色定义和条件顺序。"""
    if indeg == 0 and outdeg >= 1:
        return 0  # COORD
    elif outdeg == 0 and indeg >= 1:
        return 2  # TERM
    elif indeg >= 2:
        return 2  # TERM
    return 1      # RELAY


def main():
    frames = []

    for chain, path in FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"找不到输入文件: {path}")

        df = pd.read_parquet(path)
        df["chain"] = chain
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    required = [
        "branching", "topology_id", "node_id",
        "orig_role_name", "q_node", "cpdag_a", "cpdag_b", "cpdag_k",
        *OBSERVED_COLS,
    ]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise KeyError(f"节点数据缺少必要列: {missing}")

    # 当前实验最大无向度数为4。
    x_prob_cols = [f"x_prob_{x}" for x in range(5)]
    missing_x = [c for c in x_prob_cols if c not in data.columns]
    if missing_x:
        raise KeyError(f"节点数据缺少 x 概率列: {missing_x}")

    # 结构上不可能的 x 状态，其 NaN 按概率0处理。
    data[x_prob_cols] = data[x_prob_cols].fillna(0.0)

    node_rows = []

    for row in data.itertuples(index=False):
        a = int(row.cpdag_a)
        b = int(row.cpdag_b)
        k = int(row.cpdag_k)
        original_name = row.orig_role_name

        if k < 0 or k > 4:
            raise ValueError(f"发现超出预期范围的 cpdag_k={k}")

        original_role = {
            "COORD": 0,
            "RELAY": 1,
            "TERM": 2,
        }[original_name]

        probs = np.array(
            [getattr(row, f"x_prob_{x}") for x in range(5)],
            dtype=float,
        )

        if not np.isfinite(probs).all():
            raise ValueError("x 概率中存在非有限值")

        if np.any(probs < -1e-10):
            raise ValueError("x 概率出现负值")

        # k 以外的状态必须没有概率质量。
        if np.any(np.abs(probs[k + 1:]) > 1e-10):
            raise ValueError(
                f"节点 {row.node_id} 出现不可能的 x 状态: k={k}"
            )

        probability_sum = probs[:k + 1].sum()
        if not np.isclose(probability_sum, 1.0, atol=1e-6):
            raise ValueError(
                f"x 概率和不为1: chain={row.chain}, "
                f"branching={row.branching}, "
                f"topology={row.topology_id}, node={row.node_id}, "
                f"sum={probability_sum}"
            )

        # 枚举 x=0,...,k，严格应用原始角色定义。
        predicted = np.zeros(3, dtype=float)
        possible_roles = set()
        x_role_map = []

        for x in range(k + 1):
            indeg = a + k - x
            outdeg = b + x
            role = derive_role_from_degrees(indeg, outdeg)

            possible_roles.add(role)
            predicted[role] += probs[x]

            x_role_map.append(
                f"x={x}:{ROLE_NAMES[role]}(p={probs[x]:.6f})"
            )

        predicted_q = 1.0 - predicted[original_role]

        observed = np.array([
            row.transition_to_coord_prob,
            row.transition_to_relay_prob,
            row.transition_to_term_prob,
        ], dtype=float)

        observed_q = float(row.q_node)

        record = {
            "chain": row.chain,
            "branching": row.branching,
            "topology_id": row.topology_id,
            "node_id": row.node_id,
            "orig_role_name": original_name,
            "cpdag_a": a,
            "cpdag_b": b,
            "cpdag_k": k,
            "predicted_to_coord": predicted[0],
            "predicted_to_relay": predicted[1],
            "predicted_to_term": predicted[2],
            "observed_to_coord": observed[0],
            "observed_to_relay": observed[1],
            "observed_to_term": observed[2],
            "predicted_q": predicted_q,
            "observed_q": observed_q,
            "q_abs_error": abs(predicted_q - observed_q),
            "coord_abs_error": abs(predicted[0] - observed[0]),
            "relay_abs_error": abs(predicted[1] - observed[1]),
            "term_abs_error": abs(predicted[2] - observed[2]),
            "possible_role_count": len(possible_roles),
            "possible_roles": "|".join(
                ROLE_NAMES[r] for r in sorted(possible_roles)
            ),
            "x_role_mapping": "; ".join(x_role_map),
        }

        node_rows.append(record)

    node_result = pd.DataFrame(node_rows)

    # 节点层面精确核验。
    error_cols = [
        "q_abs_error",
        "coord_abs_error",
        "relay_abs_error",
        "term_abs_error",
    ]

    print("\n========== NODE-LEVEL EXACT ENUMERATION AUDIT ==========")
    for col in error_cols:
        print(f"{col}: max={node_result[col].max():.12g}, "
              f"mean={node_result[col].mean():.12g}")

    # 分链、分 branching、原始角色和 k 汇总。
    group_cols = [
        "chain", "branching", "orig_role_name", "cpdag_k"
    ]

    group_result = (
        node_result.groupby(group_cols, as_index=False)
        .agg(
            n_nodes=("node_id", "count"),
            predicted_to_coord=("predicted_to_coord", "mean"),
            observed_to_coord=("observed_to_coord", "mean"),
            predicted_to_relay=("predicted_to_relay", "mean"),
            observed_to_relay=("observed_to_relay", "mean"),
            predicted_to_term=("predicted_to_term", "mean"),
            observed_to_term=("observed_to_term", "mean"),
            predicted_q=("predicted_q", "mean"),
            observed_q=("observed_q", "mean"),
            max_q_error=("q_abs_error", "max"),
            max_transition_error=("coord_abs_error", "max"),
        )
    )

    # 所有转移概率的组级误差。
    group_result["coord_group_error"] = (
        group_result["predicted_to_coord"]
        - group_result["observed_to_coord"]
    ).abs()

    group_result["relay_group_error"] = (
        group_result["predicted_to_relay"]
        - group_result["observed_to_relay"]
    ).abs()

    group_result["term_group_error"] = (
        group_result["predicted_to_term"]
        - group_result["observed_to_term"]
    ).abs()

    # 按 branching 汇总，便于查看结构差异。
    branching_result = (
        node_result.groupby(
            ["chain", "branching", "orig_role_name"],
            as_index=False,
        )
        .agg(
            n_nodes=("node_id", "count"),
            predicted_q=("predicted_q", "mean"),
            observed_q=("observed_q", "mean"),
            predicted_to_coord=("predicted_to_coord", "mean"),
            predicted_to_relay=("predicted_to_relay", "mean"),
            predicted_to_term=("predicted_to_term", "mean"),
            max_q_error=("q_abs_error", "max"),
        )
    )

    out_node = DATA / "mechanism_exact_node_check.csv"
    out_group = DATA / "mechanism_exact_group_check.csv"
    out_branch = DATA / "mechanism_exact_branching_check.csv"

    node_result.to_csv(out_node, index=False)
    group_result.to_csv(out_group, index=False)
    branching_result.to_csv(out_branch, index=False)

    print("\n========== GROUP-LEVEL RESULTS ==========")
    print(group_result.to_string(index=False))

    print("\n========== BRANCHING-LEVEL RESULTS ==========")
    print(branching_result.to_string(index=False))

    print("\n========== RELAY k=3/4 CHECK ==========")
    relay_high_k = group_result[
        (group_result["orig_role_name"] == "RELAY")
        & (group_result["cpdag_k"] >= 3)
    ]
    if len(relay_high_k):
        print(relay_high_k[
            [
                "chain", "branching", "cpdag_k", "n_nodes",
                "predicted_to_coord", "predicted_to_relay",
                "predicted_to_term", "predicted_q",
                "observed_to_term",
            ]
        ].to_string(index=False))
    else:
        print("没有 RELAY 且 k>=3 的分组")

    print("\n========== OUTPUT FILES ==========")
    print(out_node)
    print(out_group)
    print(out_branch)

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
