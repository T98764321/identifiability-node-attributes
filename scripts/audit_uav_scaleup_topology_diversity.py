from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import itertools
import json

import networkx as nx
import numpy as np
import pandas as pd
import yaml

from uavrec.generator.params import param_grid
from uavrec.generator.topology import generate_batch
from uavrec.graph.cpdag import to_cpdag
from scripts.benchmark_peo_enumeration_vs_dp_v3_1_rssfix import (
    topology_seed,
    cpdag_components,
)

CONFIG = "configs/phase_gap_scaleup.yaml"
TOPOLOGY_IDS = (0, 1, 2, 3, 4)
TARGET_SIZES = (13, 17, 19, 25)
OUTDIR = Path("data/uav_scaleup_topology_audit")


def edge_hash(edges):
    payload = json.dumps(
        sorted(tuple(e) for e in edges),
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def typed_hash(payload):
    data = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(data).hexdigest()
def dag_graph(adj, roles):
    G = nx.DiGraph()
    for v, role in enumerate(roles):
        G.add_node(int(v), role=int(role))
    for u, v in zip(*np.where(adj != 0)):
        G.add_edge(int(u), int(v))
    return G


def cpdag_graph(directed, undirected, roles):
    """
    Encode a CPDAG as a directed graph.
    Directed edge u -> v: one arc with kind='D'.
    Undirected edge u -- v: reciprocal arcs, both with kind='U'.
    """
    G = nx.DiGraph()

    for v, role in enumerate(roles):
        G.add_node(int(v), role=int(role))

    for u, v in directed:
        G.add_edge(int(u), int(v), kind="D")

    for u, v in undirected:
        u, v = int(u), int(v)
        G.add_edge(u, v, kind="U")
        G.add_edge(v, u, kind="U")

    return G
def component_graph(nodes, edges):
    G = nx.Graph()
    G.add_nodes_from(map(int, nodes))
    G.add_edges_from((int(u), int(v)) for u, v in edges)
    return G


def count_isomorphism_classes(graphs, node_match=None, edge_match=None):
    """Exact pairwise isomorphism against existing class representatives."""
    representatives = []
    labels = []

    for G in graphs:
        found = None
        for i, R in enumerate(representatives):
            if nx.is_isomorphic(
                G, R,
                node_match=node_match,
                edge_match=edge_match,
            ):
                found = i
                break

        if found is None:
            found = len(representatives)
            representatives.append(G.copy())

        labels.append(found)

    return len(representatives), labels


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    with open(CONFIG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    expected_batch = int(cfg["n_per_point"])
    topology_limit = int(cfg["topology_limit"])

    rows = []
    component_graphs = defaultdict(list)
    dag_graphs = defaultdict(list)
    cpdag_graphs = defaultdict(list)

    for p in param_grid(cfg):
        seed = topology_seed(p, int(cfg["seed"]))
        rng = np.random.default_rng(seed)
        adj_batch, roles = generate_batch(p, expected_batch, rng)

        if len(adj_batch) != expected_batch:
            raise RuntimeError("Generated batch size mismatch")

        print(
            f"PARAM n_coord={p.n_coord}, branching={p.branching}, "
            f"depth={p.depth}, seed={seed}"
        )

        for tid in TOPOLOGY_IDS:
            if tid >= topology_limit:
                continue

            adj = adj_batch[tid]
            directed, undirected = to_cpdag(adj)
            components = cpdag_components(undirected)

            if not components:
                continue

            nodes, edges = max(components, key=lambda x: len(x[0]))
            n = len(nodes)

            if n not in TARGET_SIZES:
                continue

            C = component_graph(nodes, edges)
            D = dag_graph(adj, roles)
            P = cpdag_graph(directed, undirected, roles)

            degrees = sorted(dict(C.degree()).values())
            is_tree = nx.is_tree(C)

            # Exact labeled edge-list fingerprints.
            dag_edges = list(D.edges())
            directed_edges = sorted(tuple(map(int, e)) for e in directed)
            undirected_edges = sorted(
                tuple(sorted(map(int, e))) for e in undirected
            )
            cpdag_payload = (
                [("D", u, v) for u, v in directed_edges]
                + [("U", u, v) for u, v in undirected_edges]
            )

            key = (int(p.n_coord), int(p.branching), int(p.depth), n)
            component_graphs[key].append(C)
            dag_graphs[key].append(D)
            cpdag_graphs[key].append(P)

            rows.append({
                "n_coord": int(p.n_coord),
                "branching": int(p.branching),
                "depth": int(p.depth),
                "topology_id": int(tid),
                "seed": int(seed),
                "dag_nodes": int(adj.shape[0]),
                "dag_edges": int(np.count_nonzero(adj)),
                "cpdag_directed_edges": len(directed),
                "cpdag_undirected_edges": len(undirected),
                "component_nodes": n,
                "component_edges": len(edges),
                "component_is_tree": is_tree,
                "component_max_degree": max(degrees, default=0),
                "component_degree_sequence": json.dumps(degrees),
                "component_labeled_edge_hash": edge_hash(edges),
                "dag_labeled_edge_hash": edge_hash(dag_edges),
                "cpdag_labeled_edge_hash": typed_hash(sorted(cpdag_payload)),
                "component_wl_hash": nx.weisfeiler_lehman_graph_hash(C),
            })

    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError("No target components reconstructed")

    # Exact isomorphism classes within each parameter/size group.
    node_match = nx.algorithms.isomorphism.categorical_node_match(
        "role", None
    )
    cpdag_edge_match = nx.algorithms.isomorphism.categorical_edge_match(
        "kind", None
    )

    summary_rows = []

    for key in sorted(component_graphs):
        n_coord, branching, depth, n = key

        comps = component_graphs[key]
        dags = dag_graphs[key]
        cpdags = cpdag_graphs[key]

        comp_classes, comp_labels = count_isomorphism_classes(comps)
        dag_classes, dag_labels = count_isomorphism_classes(
            dags, node_match=node_match
        )
        cpdag_classes, cpdag_labels = count_isomorphism_classes(
            cpdags,
            node_match=node_match,
            edge_match=cpdag_edge_match,
        )

        subset = df[
            (df.n_coord == n_coord)
            & (df.branching == branching)
            & (df.depth == depth)
            & (df.component_nodes == n)
        ].sort_values("topology_id")

        summary_rows.append({
            "n_coord": n_coord,
            "branching": branching,
            "depth": depth,
            "component_nodes": n,
            "n_selected": len(comps),
            "distinct_labeled_dags": subset.dag_labeled_edge_hash.nunique(),
            "distinct_labeled_cpdags": subset.cpdag_labeled_edge_hash.nunique(),
            "distinct_labeled_components": subset.component_labeled_edge_hash.nunique(),
            "component_isomorphism_classes": comp_classes,
            "role_preserving_dag_isomorphism_classes": dag_classes,
            "role_preserving_cpdag_isomorphism_classes": cpdag_classes,
            "all_components_are_trees": all(
                nx.is_tree(G) for G in comps
            ),
            "component_max_degree_values": json.dumps(sorted({
                max(dict(G.degree()).values(), default=0)
                for G in comps
            })),
            "component_degree_sequences": json.dumps(sorted({
                tuple(sorted(dict(G.degree()).values()))
                for G in comps
            })),
        })

        print(
            f"  size={n}: selected={len(comps)}, "
            f"distinct DAG={subset.dag_labeled_edge_hash.nunique()}, "
            f"distinct CPDAG={subset.cpdag_labeled_edge_hash.nunique()}, "
            f"component iso classes={comp_classes}, "
            f"DAG role-iso classes={dag_classes}, "
            f"CPDAG role-iso classes={cpdag_classes}"
        )

    summary = pd.DataFrame(summary_rows)

    detail_path = OUTDIR / "uav_scaleup_topology_diversity_detail.csv"
    summary_path = OUTDIR / "uav_scaleup_topology_diversity_summary.csv"

    df.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\n===== SUMMARY =====")
    print(summary.to_string(index=False))
    print("\nSaved:")
    print(detail_path)
    print(summary_path)
    print("TOPOLOGY DIVERSITY AUDIT COMPLETED.")


if __name__ == "__main__":
    main()