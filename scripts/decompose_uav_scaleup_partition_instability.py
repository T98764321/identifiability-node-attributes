#!/usr/bin/env python3
"""Exact within-/cross-chain-component partition-instability decomposition
for the 40 enlarged UAV topologies (5 samples in each of 8 scale-up cells).

Run from the UAVsRecognizability project root:
  python scripts/decompose_uav_scaleup_partition_instability.py \
    --config configs/phase_gap_scaleup.yaml

The script regenerates the selected topologies deterministically from the
recorded scale-up configuration and applies exact MEC support analysis.
It does not use MCMC samples or approximate co-membership frequencies.
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# Make the project package importable when this file is executed as a script
# from <project-root>/scripts (Python otherwise puts only scripts/ on sys.path).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import yaml

from uavrec.generator.params import param_grid
from uavrec.generator.topology import generate_batch
from uavrec.graph.cpdag import to_cpdag
from uavrec.mec.functional_identifiability import (
    analyze_functional_identifiability,
    role_system_a,
    role_system_b,
)


def topology_seed(p, base):
    # Same deterministic seed convention as run_uav_exact_identifiability.py.
    return (
        base * 1_000_003
        + p.n_coord * 1009
        + p.branching * 101
        + p.depth * 11
        + int(p.backup) * 3
        + p.term_conc
    ) % (2 ** 32)


def combined_role(indeg, outdeg):
    return (role_system_a(indeg, outdeg), role_system_b(indeg, outdeg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/phase_gap_scaleup.yaml')
    ap.add_argument('--outdir', default='data/uav_scaleup_partition_decomposition')
    ap.add_argument('--topology-ids', default='0,1,2,3,4',
                    help='Topology IDs selected in each parameter cell')
    ap.add_argument('--expected-sizes', default='13,17,19,25')
    args = ap.parse_args()

    selected_ids = [int(x) for x in args.topology_ids.split(',') if x.strip()]
    expected_sizes = {int(x) for x in args.expected_sizes.split(',') if x.strip()}
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # Restrict to the eight parameter cells that generate the enlarged
    # component sizes 13, 17, 19, and 25. Five topology replicates per cell
    # give 40 topology-level MEC analyses.
    target_cells = {
        (nc, b, d)
        for nc in (4, 6)
        for b, d in ((2, 6), (2, 8), (3, 6), (3, 8))
    }
    params = [p for p in param_grid(cfg)
              if (p.n_coord, p.branching, p.depth) in target_cells]
    found_cells = {(p.n_coord, p.branching, p.depth) for p in params}
    if found_cells != target_cells:
        raise ValueError(
            f'Config does not contain all target cells. Missing: '
            f'{sorted(target_cells - found_cells)}'
        )

    topo_rows, scope_rows, size_rows, unstable_rows = [], [], [], []
    start_all = time.time()
    total_processed = 0

    print('UAV SCALE-UP EXACT PARTITION-INSTABILITY DECOMPOSITION', flush=True)
    print('Config:', args.config)
    print('Selected topology IDs per cell:', selected_ids)
    print('Target parameter cells:', len(target_cells))
    print('Expected topology analyses:', len(target_cells) * len(selected_ids))
    print('Systems: A and B; joint support computed once per topology', flush=True)

    for p in params:
        seed = topology_seed(p, int(cfg['seed']))
        rng = np.random.default_rng(seed)
        batch, _ = generate_batch(p, int(cfg['n_per_point']), rng)
        if max(selected_ids) >= len(batch):
            raise ValueError(f'Topology ID exceeds generated batch for {p}')

        for tid in selected_ids:
            t0 = time.time()
            adj = batch[tid]
            directed, undirected = to_cpdag(adj)
            n = int(adj.shape[0])
            result = analyze_functional_identifiability(
                n,
                [(int(u), int(v)) for u, v in directed],
                [(int(u), int(v)) for u, v in undirected],
                combined_role,
            )

            # Verify the sampled generating DAG is represented in the exact
            # joint attribute support, separately for both role systems.
            indeg = adj.sum(axis=0).astype(int)
            outdeg = adj.sum(axis=1).astype(int)
            original = [combined_role(int(indeg[v]), int(outdeg[v]))
                        for v in range(n)]
            node_support = result['node_attribute_support']
            original_ok = all(original[v] in node_support[v] for v in range(n))
            if not original_ok:
                raise AssertionError(
                    f'Generating DAG role vector absent: '
                    f'n_coord={p.n_coord}, branching={p.branching}, '
                    f'depth={p.depth}, topology_id={tid}'
                )

            component_of = result['component_of']
            comp_sizes = Counter(component_of.values())
            max_comp = max(comp_sizes.values(), default=0)
            if max_comp not in expected_sizes:
                raise AssertionError(
                    f'Unexpected maximum chain-component size {max_comp}; '
                    f'expected one of {sorted(expected_sizes)}. '
                    f'Cell={(p.n_coord,p.branching,p.depth)}, topology={tid}'
                )

            # Pairwise same-block support is exact under the MEC. A pair is
            # unstable iff both equality and inequality occur in its support.
            counters = {
                'A': {'within': [0, 0], 'cross': [0, 0]},
                'B': {'within': [0, 0], 'cross': [0, 0]},
            }
            # Pair counts additionally stratified by the actual within-component
            # size, or by the topology's largest component size for cross pairs.
            size_counters = defaultdict(lambda: [0, 0])
            for (u, v), attr_support in result['pair_attribute_support'].items():
                cu, cv = component_of[u], component_of[v]
                scope = 'within' if cu == cv else 'cross'
                if scope == 'within':
                    size_ref = int(comp_sizes[cu])
                else:
                    size_ref = int(max_comp)
                same_a = {left[0] == right[0]
                          for left, right in attr_support}
                same_b = {left[1] == right[1]
                          for left, right in attr_support}
                unstable_a = len(same_a) > 1
                unstable_b = len(same_b) > 1
                counters['A'][scope][0] += 1
                counters['A'][scope][1] += int(unstable_a)
                counters['B'][scope][0] += 1
                counters['B'][scope][1] += int(unstable_b)
                size_counters[('A', scope, size_ref)][0] += 1
                size_counters[('A', scope, size_ref)][1] += int(unstable_a)
                size_counters[('B', scope, size_ref)][0] += 1
                size_counters[('B', scope, size_ref)][1] += int(unstable_b)

                if unstable_a or unstable_b:
                    unstable_rows.append({
                        'n_coord': p.n_coord, 'branching': p.branching,
                        'depth': p.depth, 'topology_id': tid,
                        'topology_seed': seed, 'n_nodes': n,
                        'max_component_size': max_comp,
                        'node_u': u, 'node_v': v,
                        'component_u': cu, 'component_v': cv,
                        'component_size_u': int(comp_sizes[cu]),
                        'component_size_v': int(comp_sizes[cv]),
                        'pair_scope': scope,
                        'A_same_block_support': json.dumps(sorted(same_a)),
                        'B_same_block_support': json.dumps(sorted(same_b)),
                        'A_unstable': unstable_a,
                        'B_unstable': unstable_b,
                    })

            for system in ('A', 'B'):
                for scope in ('within', 'cross'):
                    total, unstable = counters[system][scope]
                    scope_rows.append({
                        'n_coord': p.n_coord, 'branching': p.branching,
                        'depth': p.depth, 'topology_id': tid,
                        'topology_seed': seed, 'n_nodes': n,
                        'max_component_size': max_comp,
                        'system': system, 'pair_scope': scope,
                        'total_pairs': total,
                        'unstable_pairs': unstable,
                        'stable_pairs': total - unstable,
                        'instability_rate': unstable / total if total else np.nan,
                    })

            for (system, scope, size_ref), (total, unstable) in size_counters.items():
                size_rows.append({
                    'n_coord': p.n_coord, 'branching': p.branching,
                    'depth': p.depth, 'topology_id': tid,
                    'max_component_size': max_comp,
                    'system': system, 'pair_scope': scope,
                    'size_reference': size_ref,
                    'total_pairs': total, 'unstable_pairs': unstable,
                    'instability_rate': unstable / total if total else np.nan,
                })
            elapsed = time.time() - t0
            topo_rows.append({
                'n_coord': p.n_coord, 'branching': p.branching,
                'depth': p.depth, 'topology_id': tid,
                'topology_seed': seed, 'n_nodes': n,
                'n_directed_edges': len(directed),
                'n_undirected_edges': len(undirected),
                'n_chain_components': len(comp_sizes),
                'n_nontrivial_components': sum(s > 1 for s in comp_sizes.values()),
                'max_component_size': max_comp,
                'component_sizes_desc': json.dumps(sorted(comp_sizes.values(), reverse=True)),
                'original_dag_in_exact_support': original_ok,
                'runtime_seconds': elapsed,
            })
            total_processed += 1
            print(
                f'[{total_processed:02d}/{len(target_cells)*len(selected_ids)}] '
                f'nc={p.n_coord}, b={p.branching}, d={p.depth}, tid={tid}, '
                f'max_comp={max_comp}, '
                f'A within={counters["A"]["within"][1]}/{counters["A"]["within"][0]}, '
                f'A cross={counters["A"]["cross"][1]}/{counters["A"]["cross"][0]}, '
                f'B within={counters["B"]["within"][1]}/{counters["B"]["within"][0]}, '
                f'B cross={counters["B"]["cross"][1]}/{counters["B"]["cross"][0]}, '
                f'time={elapsed:.2f}s', flush=True
            )

    # Batch writes: once after all topology analyses.
    topo_df = pd.DataFrame(topo_rows)
    scope_df = pd.DataFrame(scope_rows)
    unstable_df = pd.DataFrame(unstable_rows)
    topo_path = outdir / 'uav_scaleup_partition_topologies.csv'
    scope_path = outdir / 'uav_scaleup_partition_decomposition_by_topology.csv'
    unstable_path = outdir / 'uav_scaleup_partition_unstable_pairs.csv'
    size_path = outdir / 'uav_scaleup_partition_decomposition_by_size.csv'
    manifest_path = outdir / 'manifest.json'

    topo_df.to_csv(topo_path, index=False)
    scope_df.to_csv(scope_path, index=False)
    unstable_df.to_csv(unstable_path, index=False)

    # Within pairs are stratified by their actual component size; cross pairs
    # are stratified by the largest component size of their topology.
    size_df = pd.DataFrame(size_rows)
    size_summary = (size_df.groupby(
        ['size_reference', 'system', 'pair_scope'], as_index=False
    ).agg(
        n_topology_scope_rows=('topology_id', 'count'),
        total_pairs=('total_pairs', 'sum'),
        unstable_pairs=('unstable_pairs', 'sum'),
    ))
    size_summary['instability_rate'] = (
        size_summary['unstable_pairs'] / size_summary['total_pairs']
    )
    size_summary.to_csv(size_path, index=False)

    manifest = {
        'experiment': 'exact MEC pairwise co-membership instability decomposition on enlarged UAV topologies',
        'config': args.config,
        'selected_topology_ids_per_parameter_cell': selected_ids,
        'parameter_cells': [list(x) for x in sorted(target_cells)],
        'topology_analyses': len(topo_df),
        'expected_max_component_sizes': sorted(expected_sizes),
        'systems': ['A', 'B'],
        'instability_definition': 'same-block support contains both True and False',
        'within_definition': 'two nodes belong to the same undirected chain component',
        'cross_definition': 'two nodes belong to different undirected chain components',
        'exact_method': 'CPDAG MEC exact support; joint direction DP within components and exact Cartesian factorization across components',
        'all_generating_dags_in_exact_support': bool(topo_df['original_dag_in_exact_support'].all()),
        'elapsed_seconds': time.time() - start_all,
        'outputs': [str(topo_path), str(scope_path), str(size_path), str(unstable_path)],
        'size_stratification': 'within pairs by their actual chain-component size; cross pairs by the topology maximum chain-component size',
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    overall = (scope_df.groupby(['system', 'pair_scope'], as_index=False)
               .agg(total_pairs=('total_pairs', 'sum'),
                    unstable_pairs=('unstable_pairs', 'sum')))
    overall['stable_pairs'] = overall['total_pairs'] - overall['unstable_pairs']
    overall['instability_rate'] = overall['unstable_pairs'] / overall['total_pairs']

    print('\nOVERALL DECOMPOSITION')
    print(overall.to_string(index=False))
    print('\nSIZE-STRATIFIED DECOMPOSITION')
    print(size_summary.to_string(index=False))
    print('\nSaved outputs:')
    for path in (topo_path, scope_path, size_path, unstable_path, manifest_path):
        print(path)
    print('Elapsed seconds:', round(time.time() - start_all, 2))
    if len(topo_df) != len(target_cells) * len(selected_ids):
        raise AssertionError('Unexpected topology count.')
    if not topo_df['original_dag_in_exact_support'].all():
        raise AssertionError('Generating DAG support validation failed.')
    print('PASS')


if __name__ == '__main__':
    main()
