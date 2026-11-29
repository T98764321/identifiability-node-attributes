import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import yaml
import networkx as nx

from uavrec.generator.params import param_grid
from uavrec.generator.topology import generate_batch
from uavrec.graph.cpdag import to_cpdag


CONFIG = "configs/phase_gap_scaleup.yaml"
OUT = Path("data/uav_scaleup_screen")
OUT.mkdir(parents=True, exist_ok=True)


def topology_seed(p, base):
    return (
        base * 1_000_003
        + p.n_coord * 1009
        + p.branching * 101
        + p.depth * 11
        + int(p.backup) * 3
        + p.term_conc
    ) % (2 ** 32)


def main():
    with open(CONFIG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rows = []
    n_top = int(cfg["topology_limit"])

    for p in param_grid(cfg):
        seed = topology_seed(p, int(cfg["seed"]))
        rng = np.random.default_rng(seed)

        batch, _ = generate_batch(p, int(cfg["n_per_point"]), rng)

        print(
            f"\n[n_coord={p.n_coord}, branching={p.branching}, "
            f"depth={p.depth}, n={p.n_nodes()}, seed={seed}]"
        )

        for tid in range(n_top):
            directed, undirected = to_cpdag(batch[tid])
            n = int(batch[tid].shape[0])

            graph = nx.Graph()
            graph.add_nodes_from(range(n))
            graph.add_edges_from(
                (int(u), int(v)) for u, v in undirected
            )

            sizes = sorted(
                (len(c) for c in nx.connected_components(graph)),
                reverse=True,
            )
            nontrivial = [s for s in sizes if s > 1]

            rows.append({
                "n_coord": p.n_coord,
                "branching": p.branching,
                "depth": p.depth,
                "topology_id": tid,
                "n_nodes": n,
                "n_directed": len(directed),
                "n_undirected": len(undirected),
                "n_chain_components": len(sizes),
                "n_nontrivial_components": len(nontrivial),
                "max_component_size": max(sizes, default=0),
                "max_nontrivial_component_size": max(nontrivial, default=0),
                "component_sizes": json.dumps(sizes),
            })

        sub = [
            r for r in rows
            if r["n_coord"] == p.n_coord
            and r["branching"] == p.branching
            and r["depth"] == p.depth
        ]
        vals = [r["max_nontrivial_component_size"] for r in sub]
        print(
            f"  screened={len(vals)}, "
            f"max_component range={min(vals)}..{max(vals)}, "
            f"median={np.median(vals):.1f}"
        )

    df = pd.DataFrame(rows)
    detail = OUT / "uav_scaleup_component_screen.csv"
    summary = OUT / "uav_scaleup_component_summary.csv"

    df.to_csv(detail, index=False)

    grouped = (
        df.groupby(["n_coord", "branching", "depth", "n_nodes"])
        .agg(
            n_topologies=("topology_id", "count"),
            mean_max_component=("max_nontrivial_component_size", "mean"),
            median_max_component=("max_nontrivial_component_size", "median"),
            p90_max_component=(
                "max_nontrivial_component_size",
                lambda x: x.quantile(0.90),
            ),
            largest_component=("max_nontrivial_component_size", "max"),
            mean_undirected_edges=("n_undirected", "mean"),
        )
        .reset_index()
    )
    grouped.to_csv(summary, index=False)

    print("\n===== SCALE-UP COMPONENT SCREEN =====")
    print(grouped.to_string(index=False))
    print("\nSaved:")
    print(detail)
    print(summary)


if __name__ == "__main__":
    main()
