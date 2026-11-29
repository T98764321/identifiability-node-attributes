"""主实验：参数网格扫描，输出每个参数点的 gap/eta 统计到 parquet。

用法：
    python -m uavrec.experiments.phase_gap.run_sweep --config configs/phase_gap.yaml
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from uavrec.graph.cpdag import to_cpdag
from uavrec.generator.params import TopoParams, param_grid
from uavrec.generator.topology import generate_batch
from uavrec.metrics.gap import compute_gap_and_eta
from uavrec.mec.role import COORD, RELAY, TERM, derive_roles
from uavrec.mec.role import derive_roles_system_b


def _seed_for(p: TopoParams, base: int) -> int:
    return (base * 1_000_003
            + p.n_coord * 1009
            + p.branching * 101
            + p.depth * 11
            + int(p.backup) * 3
            + p.term_conc) % (2 ** 32)


def _mcmc_rng_for(p: TopoParams, base: int, topology_id: int):
    """为每张拓扑创建独立、可复现的 MCMC 随机数生成器。"""
    seed_seq = np.random.SeedSequence([
        int(base),
        int(p.n_coord),
        int(p.branching),
        int(p.depth),
        int(bool(p.backup)),
        int(p.term_conc),
        int(topology_id),
    ])
    return np.random.default_rng(seed_seq)


def build_node_detail_rows(
    adj,
    directed_edges,
    undirected_edges,
    node_diagnostics,
    params,
    topology_id,
    chain_seed,
    role_fn=derive_roles,
):
    """生成每个节点的 CPDAG 结构及角色变化统计。"""

    n = adj.shape[0]
    roles = role_fn(adj)

    role_names = {
        COORD: "COORD",
        RELAY: "RELAY",
        TERM: "TERM",
    }

    # CPDAG 确定性入度、出度及无向度数。
    a = np.zeros(n, dtype=np.int64)
    b = np.zeros(n, dtype=np.int64)
    k = np.zeros(n, dtype=np.int64)
    undirected_neighbors = [[] for _ in range(n)]

    for u, v in directed_edges:
        b[u] += 1
        a[v] += 1

    for u, v in undirected_edges:
        k[u] += 1
        k[v] += 1
        undirected_neighbors[u].append(v)
        undirected_neighbors[v].append(u)

    orig_indeg = adj.sum(axis=0).astype(np.int64)
    orig_outdeg = adj.sum(axis=1).astype(np.int64)

    mismatch_counts = node_diagnostics["node_changed_counts"]
    node_q = node_diagnostics["node_q"]
    node_ess = node_diagnostics["node_ess"]

    n_samples = int(node_diagnostics["n_samples"])
    x_counts_all = node_diagnostics["x_counts"]
    x_means = node_diagnostics["x_mean"]
    x_probabilities = node_diagnostics["x_probabilities"]

    transition_counts = node_diagnostics["transition_counts"]
    transition_probabilities = (
        node_diagnostics["transition_probabilities"]
    )

    rows = []

    for v in range(n):
        parents = np.flatnonzero(adj[:, v] > 0)
        children = np.flatnonzero(adj[v, :] > 0)
        neighbors = undirected_neighbors[v]

        row = {
            "topology_id": int(topology_id),
            "mcmc_seed_base": int(chain_seed),
            "node_id": int(v),

            "n_coord": params.n_coord,
            "branching": params.branching,
            "depth": params.depth,
            "backup": params.backup,
            "term_conc": params.term_conc,

            "orig_role": int(roles[v]),
            "orig_role_name": role_names[int(roles[v])],

            "orig_indeg": int(orig_indeg[v]),
            "orig_outdeg": int(orig_outdeg[v]),

            "cpdag_a": int(a[v]),
            "cpdag_b": int(b[v]),
            "cpdag_k": int(k[v]),

            # 理论风险条件：k > 0 且 a < 2。
            "theory_risk": bool(k[v] > 0 and a[v] < 2),

            "mismatch_count": int(mismatch_counts[v]),
            "q_node": float(node_q[v]),
            "ess_node": float(node_ess[v]),

            # 无向边定向数量 x_v。
            "x_mean": float(x_means[v]),
            "x_counts": json.dumps(
                x_counts_all[v, :int(k[v]) + 1].tolist()
            ),
            "x_distribution": json.dumps(
                x_probabilities[v, :int(k[v]) + 1].tolist()
            ),

            # 用于解释角色变化的样本总数。
            "mcmc_n_samples": n_samples,
        }

        # 展开 x 的计数和概率，便于直接进行分组统计。
        for x in range(int(k[v]) + 1):
            row[f"x_count_{x}"] = int(x_counts_all[v, x])
            row[f"x_prob_{x}"] = float(
                x_probabilities[v, x]
            )

        # 原始角色 -> MEC 扩展后角色的转移矩阵。
        for role, name in role_names.items():
            key = name.lower()
            row[f"transition_to_{key}_count"] = int(
                transition_counts[v, int(role)]
            )
            row[f"transition_to_{key}_prob"] = float(
                transition_probabilities[v, int(role)]
            )

        original_role = int(roles[v])
        transition_mismatch_count = (
            int(mismatch_counts[v])
        )

        row["transition_mismatch_count"] = (
            transition_mismatch_count
        )
        row["transition_mismatch_prob"] = (
            transition_mismatch_count / n_samples
        )

        for role, name in role_names.items():
            key = name.lower()

            row[f"parent_{key}_count"] = int(
                np.sum(roles[parents] == role)
            )
            row[f"child_{key}_count"] = int(
                np.sum(roles[children] == role)
            )
            row[f"undir_neighbor_{key}_count"] = int(
                np.sum(roles[neighbors] == role)
            )

        rows.append(row)

    return rows



def process_point(args):
    p, cfg = args

    role_system = str(cfg.get("role_system", "A")).upper()
    if role_system == "A":
        role_fn = derive_roles
    elif role_system == "B":
        role_fn = derive_roles_system_b
    else:
        raise ValueError(
            f"Unknown role_system={role_system!r}; expected 'A' or 'B'"
        )

    rng = np.random.default_rng(_seed_for(p, cfg["seed"]))
    adj_batch, _ = generate_batch(p, cfg["n_per_point"], rng)

    gaps, etas, n_undirs, esses = [], [], [], []

    # 每张拓扑的角色分解统计。
    role_metric_names = (
        "gap_label",
        "gap_partition",
        "ess_label",
        "ess_partition",
        "gap_coord",
        "gap_relay",
        "gap_term",
        "gap_contrib_coord",
        "gap_contrib_relay",
        "gap_contrib_term",
        "n_coord",
        "n_relay",
        "n_term",
        "ess_coord",
        "ess_relay",
        "ess_term",
        "pair_gap_all",
        "pair_gap_same_orig",
        "pair_gap_diff_orig",
        "pair_gap_coord_coord",
        "pair_gap_coord_relay",
        "pair_gap_coord_term",
        "pair_gap_relay_relay",
        "pair_gap_relay_term",
        "pair_gap_term_term",
        "pair_split_gap_all",
        "pair_merge_gap_all",
        "pair_split_gap_same_orig",
        "pair_merge_gap_same_orig",
        "pair_split_gap_diff_orig",
        "pair_merge_gap_diff_orig",
        "pair_split_gap_coord_coord",
        "pair_merge_gap_coord_coord",
        "pair_split_gap_coord_relay",
        "pair_merge_gap_coord_relay",
        "pair_split_gap_coord_term",
        "pair_merge_gap_coord_term",
        "pair_split_gap_relay_relay",
        "pair_merge_gap_relay_relay",
        "pair_split_gap_relay_term",
        "pair_merge_gap_relay_term",
        "pair_split_gap_term_term",
        "pair_merge_gap_term_term",
        "pair_n_all",
        "pair_n_same_orig",
        "pair_n_diff_orig",
        "pair_n_coord_coord",
        "pair_n_coord_relay",
        "pair_n_coord_term",
        "pair_n_relay_relay",
        "pair_n_relay_term",
        "pair_n_term_term",
    )
    role_stats = {name: [] for name in role_metric_names}
    detail_rows = []
    node_detail_rows = []
    trace_rows = []

    collect_node_detail = cfg.get("collect_node_detail", False)
    collect_mcmc_trace = cfg.get("collect_mcmc_trace", False)

    n_topologies = cfg.get("topology_limit", cfg["n_per_point"])

    if n_topologies < 1 or n_topologies > len(adj_batch):
        raise ValueError(
            f"topology_limit={n_topologies} 超出有效范围 "
            f"[1, {len(adj_batch)}]"
        )

    for i in range(n_topologies):
        adj = adj_batch[i]
        mcmc_rng = _mcmc_rng_for(p, cfg["mcmc_seed"], i)
        d_edges, u_edges = to_cpdag(adj)
        diagnostics = {}

        node_diagnostics = (
            {}
            if (collect_node_detail or collect_mcmc_trace)
            else None
        )

        trace_diagnostics = (
            {}
            if collect_mcmc_trace
            else None
        )

        g, e, nu = compute_gap_and_eta(
            adj, d_edges, u_edges, cfg["K_mec"], mcmc_rng,
            burn_in=cfg.get("mcmc_burn_in", 1000),
            diagnostics=diagnostics,
            node_diagnostics=node_diagnostics,
            role_fn=role_fn,
            trace_diagnostics=trace_diagnostics,
        )

        if collect_node_detail:
            node_detail_rows.extend(
                build_node_detail_rows(
                    adj=adj,
                    directed_edges=d_edges,
                    undirected_edges=u_edges,
                    node_diagnostics=node_diagnostics,
                    params=p,
                    topology_id=i,
                    chain_seed=cfg['mcmc_seed'],
                    role_fn=role_fn,
                )
            )

        if collect_mcmc_trace:
            original_roles = role_fn(adj)

            trace_rows.append({
                "topology_id": int(i),
                "n_coord": int(p.n_coord),
                "branching": int(p.branching),
                "depth": int(p.depth),
                "backup": bool(p.backup),
                "term_conc": int(p.term_conc),
                "mcmc_seed_base": int(cfg["mcmc_seed"]),
                "n_samples": int(cfg["K_mec"]),
                "burn_in": int(cfg.get("mcmc_burn_in", 1000)),
                "n_coord_orig": int(np.sum(original_roles == COORD)),
                "n_relay_orig": int(np.sum(original_roles == RELAY)),
                "n_term_orig": int(np.sum(original_roles == TERM)),
                "traces": trace_diagnostics,
            })

        gaps.append(g)
        etas.append(e)
        n_undirs.append(nu)
        esses.append(diagnostics["ess"])

        for name in role_metric_names:
            role_stats[name].append(diagnostics[name])

        detail_rows.append({
            "topology_id": i,
            "n_coord": p.n_coord,
            "branching": p.branching,
            "depth": p.depth,
            "backup": p.backup,
            "term_conc": p.term_conc,
            "gap": g,
            "eta": e,
            "n_undir": nu,
            **diagnostics,
        })

    # 各拓扑角色统计的组内均值。
    role_summary = {}
    for name, values in role_stats.items():
        if name.startswith("n_"):
            output_name = f"role_{name}_mean"
        else:
            output_name = f"{name}_mean"

        role_summary[output_name] = float(np.nanmean(values))

    return {
        "n_coord": p.n_coord, "branching": p.branching, "depth": p.depth,
        "backup": p.backup, "term_conc": p.term_conc,
        "gap_mean": float(np.nanmean(gaps)),
        "gap_std": float(np.nanstd(gaps)),
        "gap_p90": float(np.nanpercentile(gaps, 90)),
        "eta_mean": float(np.nanmean(etas)),
        "n_undir_mean": float(np.mean(n_undirs)),
        "n_valid": int(np.sum(~np.isnan(gaps))),
        "gap_ess_mean": float(np.mean(esses)),
        "gap_ess_p10": float(np.percentile(esses, 10)),
        **role_summary,
    }, detail_rows, node_detail_rows, trace_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="data/phase_gap/sweep.parquet")
    ap.add_argument(
        "--trace-dir",
        default=None,
        help="保存逐次 MCMC 诊断序列的独立目录",
    )
    ap.add_argument(
        "--node-out",
        default=None,
        help="节点级明细 parquet；指定后自动启用节点级统计",
    )
    ap.add_argument(
        "--detail-out",
        default=None,
        help="逐拓扑明细 parquet；默认在汇总文件名后添加 _topology_detail",
    )
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() // 2))
    ap.add_argument("--limit", type=int, default=0,
                    help="只跑前 N 个参数点，用于快速冒烟测试")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    cfg["collect_node_detail"] = args.node_out is not None
    cfg["collect_mcmc_trace"] = args.trace_dir is not None

    if args.trace_dir is not None:
        if os.path.exists(args.trace_dir) and os.listdir(args.trace_dir):
            raise FileExistsError(
                f"Trace directory is not empty: {args.trace_dir}"
            )
        os.makedirs(args.trace_dir, exist_ok=True)

    tasks = [(p, cfg) for p in param_grid(cfg)]
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"total param points: {len(tasks)} | workers: {args.workers}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows = []
    detail_rows = []
    node_detail_rows = []
    trace_rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_point, t) for t in tasks]
        for fut in tqdm(as_completed(futs), total=len(futs)):
            summary, details, node_details, traces = fut.result()
            rows.append(summary)
            detail_rows.extend(details)
            node_detail_rows.extend(node_details)
            trace_rows.extend(traces)

    df = pd.DataFrame(rows)
    df.to_parquet(args.out, index=False)

    detail_out = args.detail_out
    if detail_out is None:
        root, ext = os.path.splitext(args.out)
        detail_out = f"{root}_topology_detail{ext or '.parquet'}"

    os.makedirs(os.path.dirname(detail_out) or ".", exist_ok=True)
    detail_df = pd.DataFrame(detail_rows)
    detail_df.to_parquet(detail_out, index=False)

    if args.node_out is not None:
        os.makedirs(os.path.dirname(args.node_out) or ".", exist_ok=True)
        node_df = pd.DataFrame(node_detail_rows)
        node_df.to_parquet(args.node_out, index=False)
        print(f"saved {len(node_df)} node rows -> {args.node_out}")


    if args.trace_dir is not None:
        for item in trace_rows:
            filename = (
                f"branching_{item['branching']}"
                f"_topology_{item['topology_id']:03d}.npz"
            )
            path = os.path.join(args.trace_dir, filename)
            trace = item["traces"]

            np.savez_compressed(
                path,
                topology_id=np.int64(item["topology_id"]),
                n_coord=np.int64(item["n_coord"]),
                branching=np.int64(item["branching"]),
                depth=np.int64(item["depth"]),
                backup=np.bool_(item["backup"]),
                term_conc=np.int64(item["term_conc"]),
                mcmc_seed_base=np.int64(item["mcmc_seed_base"]),
                n_samples=np.int64(item["n_samples"]),
                burn_in=np.int64(item["burn_in"]),
                n_coord_orig=np.int64(item["n_coord_orig"]),
                n_relay_orig=np.int64(item["n_relay_orig"]),
                n_term_orig=np.int64(item["n_term_orig"]),
                mismatches=trace["mismatches"],
                partition_mismatches=trace["partition_mismatches"],
                role_mismatches_coord=trace["role_mismatches_coord"],
                role_mismatches_relay=trace["role_mismatches_relay"],
                role_mismatches_term=trace["role_mismatches_term"],
                node_mismatch_trace=trace["node_mismatch_trace"],
            )

        print(
            f"saved {len(trace_rows)} MCMC trace files "
            f"-> {args.trace_dir}"
        )

    print(f"saved {len(df)} summary rows -> {args.out}")
    print(f"saved {len(detail_df)} topology rows -> {detail_out}")
    print(f"elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()