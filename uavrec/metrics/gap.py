"""核心指标：角色分区可辨识性 gap，以及 eta。"""

import numpy as np
from ..mec.role import derive_roles_system_b

from ..mec.mcmc import sample_equivalent_dags_mcmc
from ..mec.role import (
    COORD,
    RELAY,
    TERM,
    derive_roles,
    partition_mismatch,
    unlabeled_partition_mismatch,
)


def estimate_ess(values, return_diagnostics=False):
    """
    FFT autocorrelation + Geyer initial positive sequence ESS.

    Complexity: O(n log n).

    ESS is observable-specific and is not a convergence
    diagnostic for the full DAG-state Markov chain.

    Constant traces have undefined autocorrelation and therefore
    return NaN, rather than incorrectly reporting ESS=n.

    If return_diagnostics=True, return (ess, status).
    """
    x = np.asarray(values, dtype=float).reshape(-1)
    n = len(x)

    status = {
        "n": int(n),
        "constant_trace": False,
        "ips_no_positive_pairs": False,
        "status": "ok",
    }

    def result(value):
        value = float(value)
        if return_diagnostics:
            return value, status
        return value

    if n < 2:
        status["status"] = "insufficient_samples"
        return result(float("nan"))

    if not np.all(np.isfinite(x)):
        status["status"] = "non_finite_trace"
        return result(float("nan"))

    centered = x - np.mean(x)
    variance = np.dot(centered, centered) / n

    if variance < 1e-14:
        status["constant_trace"] = True
        status["status"] = "constant_trace"
        return result(float("nan"))

    fft_size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=fft_size)
    autocov = np.fft.irfft(
        spectrum * np.conjugate(spectrum),
        n=fft_size
    )[:n]

    if not np.isfinite(autocov[0]) or autocov[0] <= 0:
        status["status"] = "invalid_autocovariance"
        return result(float("nan"))

    rho = autocov / autocov[0]

    pair_count = n // 2
    pair_sums = (
        rho[:2 * pair_count]
        .reshape(pair_count, 2)
        .sum(axis=1)
    )

    positive_pairs = []
    previous = float("inf")

    for pair_sum in pair_sums:
        pair_sum = float(pair_sum)

        if pair_sum <= 0:
            break

        pair_sum = min(pair_sum, previous)
        positive_pairs.append(pair_sum)
        previous = pair_sum

    if not positive_pairs:
        status["ips_no_positive_pairs"] = True
        status["status"] = "ips_no_positive_pairs"
        return result(float("nan"))

    tau = -1.0 + 2.0 * sum(positive_pairs)

    if not np.isfinite(tau) or tau <= 0:
        status["status"] = "invalid_integrated_autocorrelation_time"
        return result(float("nan"))

    tau = max(tau, 1.0)
    status["tau"] = float(tau)
    status["n_positive_pairs"] = int(len(positive_pairs))

    return result(np.clip(n / tau, 1.0, n))


def compute_gap_and_eta(
    adj: np.ndarray,
    directed_edges,
    undirected_edges,
    K: int,
    rng: np.random.Generator,
    burn_in: int = 1000,
    diagnostics=None,
    node_diagnostics=None,
    role_fn=derive_roles,
    trace_diagnostics=None,
):
    n = adj.shape[0]
    roles_orig = role_fn(adj)

    samples = sample_equivalent_dags_mcmc(
        adj=adj,
        burn_in=burn_in,
        n_samples=K,
        rng=rng,
    )

    n_samples = len(samples)
    if n_samples != K:
        raise RuntimeError(
            f"Expected {K} MCMC samples, got {n_samples}"
        )

    # Legacy labeled-role mismatch trace.
    mismatches = []

    # New unlabeled-partition mismatch trace.
    partition_mismatches = []

    # 每类原始角色中，发生角色变化的节点数。
    role_changed_counts = {
        COORD: 0,
        RELAY: 0,
        TERM: 0,
    }

    # 每个 MCMC 样本中，各原始角色的条件错误率序列。
    role_mismatches = {
        COORD: [],
        RELAY: [],
        TERM: [],
    }

    # 原始 DAG 中每类角色的节点数。
    role_node_counts = {
        role: int(np.sum(roles_orig == role))
        for role in (COORD, RELAY, TERM)
    }

    # 节点对联合分区失配统计。
    # 对每个 MCMC 样本直接比较节点对是否仍属于同一角色组。
    pair_i, pair_j = np.triu_indices(n, k=1)
    pair_same_orig = roles_orig[pair_i] == roles_orig[pair_j]

    pair_role_names = {
        COORD: "coord",
        RELAY: "relay",
        TERM: "term",
    }

    pair_group_masks = {}
    for r1 in (COORD, RELAY, TERM):
        for r2 in (r1, RELAY, TERM):
            if r2 < r1:
                continue
            name = (
                f"{pair_role_names[r1]}_{pair_role_names[r2]}"
            )
            pair_group_masks[name] = (
                (np.minimum(roles_orig[pair_i], roles_orig[pair_j]) == r1)
                & (np.maximum(roles_orig[pair_i], roles_orig[pair_j]) == r2)
            )

    pair_group_counts = {
        name: int(np.sum(mask))
        for name, mask in pair_group_masks.items()
    }

    pair_mismatch_counts = {
        "all": 0,
        "same_orig": 0,
        "diff_orig": 0,
        **{name: 0 for name in pair_group_masks},
    }

    pair_split_counts = {
        "all": 0,
        "same_orig": 0,
        "diff_orig": 0,
        **{name: 0 for name in pair_group_masks},
    }

    pair_merge_counts = {
        "all": 0,
        "same_orig": 0,
        "diff_orig": 0,
        **{name: 0 for name in pair_group_masks},
    }

    # 节点级 mismatch 累计。
    n_samples = len(samples)
    node_changed_counts = (
        np.zeros(n, dtype=np.int64)
        if node_diagnostics is not None
        else None
    )
    node_mismatch_trace = (
        np.zeros((n_samples, n), dtype=np.uint8)
        if node_diagnostics is not None
        else None
    )

    # 每个节点在 CPDAG 中的无向邻边数量。
    undirected_degree = np.zeros(n, dtype=np.int64)
    for u, v in undirected_edges:
        undirected_degree[u] += 1
        undirected_degree[v] += 1

    # node_x_counts[v, x]：节点 v 指向 x 条无向边的次数。
    # node_transition_counts[v, r]：节点 v 最终变为角色 r 的次数。
    if node_diagnostics is not None:
        max_undirected_degree = int(undirected_degree.max())
        node_x_counts = np.zeros(
            (n, max_undirected_degree + 1),
            dtype=np.int64,
        )
        node_transition_counts = np.zeros(
            (n, 3),
            dtype=np.int64,
        )

    for sample_idx, eq in enumerate(samples):
        roles_eq = role_fn(eq)

        # Legacy metric: labeled node-role changes.
        mismatches.append(
            partition_mismatch(roles_orig, roles_eq)
        )

        # New metric: unlabeled partition changes.
        partition_mismatches.append(
            unlabeled_partition_mismatch(roles_orig, roles_eq)
        )

        # 逐样本计算节点对的同组关系是否发生变化。
        pair_same_eq = roles_eq[pair_i] == roles_eq[pair_j]
        pair_changed = pair_same_orig != pair_same_eq

        pair_mismatch_counts["all"] += int(np.sum(pair_changed))
        pair_mismatch_counts["same_orig"] += int(
            np.sum(pair_changed & pair_same_orig)
        )
        pair_mismatch_counts["diff_orig"] += int(
            np.sum(pair_changed & ~pair_same_orig)
        )

        for name, mask in pair_group_masks.items():
            pair_mismatch_counts[name] += int(
                np.sum(pair_changed & mask)
            )

        # Split: originally in the same group, now in different groups.
        pair_split = pair_same_orig & ~pair_same_eq

        # Merge: originally in different groups, now in the same group.
        pair_merge = ~pair_same_orig & pair_same_eq

        pair_split_counts["all"] += int(np.sum(pair_split))
        pair_split_counts["same_orig"] += int(np.sum(pair_split))
        pair_split_counts["diff_orig"] += 0

        pair_merge_counts["all"] += int(np.sum(pair_merge))
        pair_merge_counts["same_orig"] += 0
        pair_merge_counts["diff_orig"] += int(np.sum(pair_merge))

        for name, mask in pair_group_masks.items():
            pair_split_counts[name] += int(np.sum(pair_split & mask))
            pair_merge_counts[name] += int(np.sum(pair_merge & mask))

        # Per-sample identity: mismatch = split + merge.
        if int(np.sum(pair_changed)) != (
            int(np.sum(pair_split)) + int(np.sum(pair_merge))
        ):
            raise RuntimeError("Pair mismatch != split + merge")

        # The same identity must hold independently for every pair class.
        for name, mask in pair_group_masks.items():
            mismatch_n = int(np.sum(pair_changed & mask))
            split_n = int(np.sum(pair_split & mask))
            merge_n = int(np.sum(pair_merge & mask))
            if mismatch_n != split_n + merge_n:
                raise RuntimeError(
                    f"Pair class {name}: mismatch != split + merge"
                )

        changed = roles_orig != roles_eq

        if node_changed_counts is not None:
            node_changed_counts += changed.astype(np.int64)
            node_mismatch_trace[sample_idx] = changed

            # 统计每个节点指向多少条 CPDAG 无向边。
            x_values = np.zeros(n, dtype=np.int64)

            for u, v in undirected_edges:
                if eq[u, v] > 0:
                    x_values[u] += 1
                elif eq[v, u] > 0:
                    x_values[v] += 1

            node_x_counts[
                np.arange(n), x_values
            ] += 1

            # 角色编码为 COORD=0, RELAY=1, TERM=2。
            node_transition_counts[
                np.arange(n), roles_eq.astype(np.int64)
            ] += 1

        for role in (COORD, RELAY, TERM):
            role_mask = roles_orig == role
            changed_in_role = int(np.sum(changed & role_mask))
            role_changed_counts[role] += changed_in_role

            role_count = role_node_counts[role]
            if role_count > 0:
                role_mismatches[role].append(
                    changed_in_role / role_count
                )

    gap = float(np.mean(mismatches)) if mismatches else float("nan")

    gap_partition = (
        float(np.mean(partition_mismatches))
        if partition_mismatches
        else float("nan")
    )

    # 每个节点在 MCMC 样本中的角色变化概率及其 ESS。
    if node_diagnostics is not None:

        node_diagnostics["node_changed_counts"] = (
            node_changed_counts.copy()
        )
        node_diagnostics["node_q"] = (
            node_changed_counts.astype(float) / n_samples
        )
        # Node-level ESS and explicit trace-status diagnostics.
        node_ess_results = [
            estimate_ess(
                node_mismatch_trace[:, v],
                return_diagnostics=True,
            )
            for v in range(n)
        ]

        node_diagnostics["node_ess"] = np.asarray(
            [item[0] for item in node_ess_results],
            dtype=float,
        )

        node_diagnostics["node_ess_status"] = np.asarray(
            [item[1]["status"] for item in node_ess_results],
            dtype=str,
        )

        node_diagnostics["node_ess_constant"] = np.asarray(
            [item[1]["constant_trace"] for item in node_ess_results],
            dtype=bool,
        )

        node_diagnostics["node_ess_ips_no_positive_pairs"] = np.asarray(
            [
                item[1]["ips_no_positive_pairs"]
                for item in node_ess_results
            ],
            dtype=bool,
        )

        node_diagnostics["ess_constant_node_count"] = int(
            sum(item[1]["constant_trace"] for item in node_ess_results)
        )

        node_diagnostics["ess_valid_node_count"] = int(
            sum(np.isfinite(item[0]) for item in node_ess_results)
        )

        node_diagnostics["n_samples"] = int(n_samples)

        node_diagnostics["x_counts"] = node_x_counts.copy()

        x_values_all = np.arange(
            node_x_counts.shape[1],
            dtype=float,
        )

        node_diagnostics["x_mean"] = (
            node_x_counts @ x_values_all / n_samples
        )

        node_diagnostics["x_probabilities"] = (
            node_x_counts.astype(float) / n_samples
        )

        node_diagnostics["transition_counts"] = (
            node_transition_counts.copy()
        )

        node_diagnostics["transition_probabilities"] = (
            node_transition_counts.astype(float) / n_samples
        )

    if diagnostics is not None:
        # 节点对失配率：分母为 MCMC 样本数 × 对应节点对数。
        pair_denominators = {
            "all": n_samples * len(pair_i),
            "same_orig": n_samples * int(np.sum(pair_same_orig)),
            "diff_orig": n_samples * int(np.sum(~pair_same_orig)),
            **{
                name: n_samples * count
                for name, count in pair_group_counts.items()
            },
        }

        for name, denominator in pair_denominators.items():
            diagnostics[f"pair_n_{name}"] = (
                len(pair_i) if name == "all"
                else (
                    int(np.sum(pair_same_orig))
                    if name == "same_orig"
                    else (
                        int(np.sum(~pair_same_orig))
                        if name == "diff_orig"
                        else pair_group_counts[name]
                    )
                )
            )
            diagnostics[f"pair_gap_{name}"] = (
                float(pair_mismatch_counts[name] / denominator)
                if denominator > 0
                else float("nan")
            )

            diagnostics[f"pair_split_gap_{name}"] = (
                float(pair_split_counts[name] / denominator)
                if denominator > 0
                else float("nan")
            )

            diagnostics[f"pair_merge_gap_{name}"] = (
                float(pair_merge_counts[name] / denominator)
                if denominator > 0
                else float("nan")
            )

        # Explicit metric names; preserve legacy diagnostics.
        diagnostics["gap_label"] = gap
        diagnostics["gap_partition"] = gap_partition
        # Overall labeled-role mismatch ESS.
        ess_label, ess_label_status = estimate_ess(
            mismatches, return_diagnostics=True
        )

        diagnostics["ess"] = ess_label
        diagnostics["ess_label"] = ess_label

        diagnostics["ess_constant"] = bool(
            ess_label_status["constant_trace"]
        )
        diagnostics["ess_ips_no_positive_pairs"] = bool(
            ess_label_status["ips_no_positive_pairs"]
        )
        diagnostics["ess_status"] = ess_label_status["status"]

        # Unlabeled partition mismatch ESS.
        ess_partition, ess_partition_status = estimate_ess(
            partition_mismatches,
            return_diagnostics=True,
        )

        diagnostics["ess_partition"] = ess_partition
        diagnostics["ess_partition_constant"] = bool(
            ess_partition_status["constant_trace"]
        )
        diagnostics["ess_partition_ips_no_positive_pairs"] = bool(
            ess_partition_status["ips_no_positive_pairs"]
        )
        diagnostics["ess_partition_status"] = (
            ess_partition_status["status"]
        )

        # 各角色条件错误率及其对总体 Gap 的贡献。
        role_names = {
            COORD: "coord",
            RELAY: "relay",
            TERM: "term",
        }

        for role, name in role_names.items():
            node_count = role_node_counts[role]
            changed_count = role_changed_counts[role]

            # 条件错误率：该类原始角色节点中发生变化的比例。
            role_gap = (
                changed_count / (n_samples * node_count)
                if node_count > 0
                else float("nan")
            )

            # 对总体 Gap 的贡献：变化节点数除以全部节点-样本数。
            role_contribution = changed_count / (n_samples * n)

            diagnostics[f"gap_{name}"] = float(role_gap)
            diagnostics[f"gap_contrib_{name}"] = float(
                role_contribution
            )
            diagnostics[f"n_{name}"] = node_count
            if node_count > 0:
                role_ess, role_ess_status = estimate_ess(
                    role_mismatches[role],
                    return_diagnostics=True,
                )
            else:
                role_ess = float("nan")
                role_ess_status = {
                    "constant_trace": False,
                    "ips_no_positive_pairs": False,
                    "status": "no_nodes",
                }

            diagnostics[f"ess_{name}"] = role_ess
            diagnostics[f"ess_{name}_constant"] = bool(
                role_ess_status["constant_trace"]
            )
            diagnostics[f"ess_{name}_ips_no_positive_pairs"] = bool(
                role_ess_status["ips_no_positive_pairs"]
            )
            diagnostics[f"ess_{name}_status"] = (
                role_ess_status["status"]
            )

        # 记录分解重构值，便于检查数值一致性。
        diagnostics["gap_decomposed"] = float(
            sum(
                diagnostics[f"gap_contrib_{name}"]
                for name in ("coord", "relay", "term")
            )
        )

    # eta：使用原始 DAG 的出度，而不是 CPDAG 确定性有向边的出度。
    if not undirected_edges:
        eta = float("nan")
    else:
        outdeg = adj.sum(axis=1)

        hit = sum(
            1 for u, v in undirected_edges
            if outdeg[u] >= 2 or outdeg[v] >= 2
        )

        eta = hit / len(undirected_edges)


    # Optional diagnostic traces. This block does not consume RNG.
    if trace_diagnostics is not None:
        trace_diagnostics["mismatches"] = np.asarray(
            mismatches, dtype=np.float64
        )
        trace_diagnostics["partition_mismatches"] = np.asarray(
            partition_mismatches, dtype=np.float64
        )
        trace_diagnostics["role_mismatches_coord"] = np.asarray(
            role_mismatches[COORD], dtype=np.float64
        )
        trace_diagnostics["role_mismatches_relay"] = np.asarray(
            role_mismatches[RELAY], dtype=np.float64
        )
        trace_diagnostics["role_mismatches_term"] = np.asarray(
            role_mismatches[TERM], dtype=np.float64
        )

        if node_mismatch_trace is not None:
            trace_diagnostics["node_mismatch_trace"] = (
                node_mismatch_trace.copy()
            )

    return gap, eta, len(undirected_edges)
