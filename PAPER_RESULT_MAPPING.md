# Paper-to-Code and Result Mapping

This document maps the tables in **“Identifiability of Node Attributes and Unlabeled Functional Partitions under Markov Equivalence”** to the corresponding implementation, experiment scripts, configuration files, and selected result files.

The repository contains the code and selected outputs needed to understand and reproduce the experiments. Not every intermediate file or raw trace is included in the release. When a result is generated from a larger experiment, the relevant reproduction script and configuration are provided instead.

## 1. Enumeration and theoretical validation

| Paper table | Code / experiment | Relevant outputs |
|---|---|---|
| `tab:complete-graph-state-counts` | Analytical counting argument in the paper | No separate experiment script is required. |
| `tab:five-node-enumeration` | `audit_meek_exact_5nodes.py`; `audit_identifiability_preprocess_all_mecs.py` | Exact five-node enumeration and preprocessing validation outputs. |
| `tab:dp-oracle` | `verify_pair_direction_support_dp.py`; `verify_chordal_peo_support.py`; `verify_all_peo_global_extensions.py` | Theorem and oracle verification outputs. |
| `tab:cpdag-preprocessing-validation` | `audit_identifiability_preprocess_all_mecs.py` | CPDAG preprocessing validation results. |
| `tab:all-mec-role` | `scripts/analyze_full_mec_functional_identifiability.py` | Full-MEC node-role and partition-identifiability analysis. |
| `tab:connected-mec` | `scripts/analyze_full_mec_functional_identifiability.py` | Connected-MEC analysis results. |
| `tab:joint-support-convexity` | `scripts/joint_support_structure_experiment.py` | `data/joint_support_structure_experiment/aggregate_counts.csv`; `manifest.json`; `minimal_counterexamples.csv`; `nonadjacent_monotonicity_exceptions.csv` |

The joint-support experiment enumerates connected labeled chordal graphs for orders 3 through 6. The aggregate files contain the summarized results; detailed row-level outputs are not required for reproducing the reported aggregate counts.

## 2. Algorithmic benchmarks

| Paper table | Code / experiment | Relevant outputs |
|---|---|---|
| `tab:algorithm-benchmark-validation` | `scripts/benchmark_peo_enumeration_vs_dp_v3_1_rssfix.py`; `scripts/benchmark_stage11_adversarial_chordal.py`; `scripts/benchmark_stage11_random_ktree.py` | `data/algorithm_benchmark/`; `data/algorithm_benchmark_stage11/` |
| `tab:uav-algorithm-runtime` | `scripts/benchmark_uav_scaleup_dp.py`; `scripts/benchmark_uav_scaleup_all_pairs.py` | UAV component and all-pairs benchmark outputs under `data/` |
| `tab:uav-scaleup-screen` | `scripts/screen_uav_scaleup.py` | `data/uav_scaleup_screen/` |
| `tab:uav-scaleup-allpairs` | `scripts/benchmark_uav_scaleup_all_pairs.py` | `data/uav_scaleup_all_pairs_benchmark/` |
| `tab:synthetic-scaling-speedup` | `scripts/benchmark_peo_enumeration_vs_dp_v3_1_rssfix.py` | `data/algorithm_benchmark/`; related configuration: `configs/phase_gap_longchain.yaml` |
| `tab:random-ktree-dp-runtime` | `scripts/benchmark_stage11_random_ktree.py` | Random k-tree benchmark outputs under `data/algorithm_benchmark_stage11/` |
| `tab:chandran-fixed-cross-size` | `stage11_baseline_bundle/benchmark_chandran_peo_vs_dp.py` | `data/algorithm_benchmark_stage11/chandran_baseline/` |
| `tab:chandran-random-ktree` | `stage11_baseline_bundle/benchmark_chandran_random_ktree.py` | `data/algorithm_benchmark_stage11/chandran_random_ktree_rerun_20261127/` |
| `tab:constraint-orientation-baseline` | `stage11_baseline_bundle/benchmark_constraint_orientation_vs_dp.py` | `data/algorithm_benchmark_stage11/constraint_orientation_rerun_20261127/` |
| `tab:stage11b-cross-size` | `scripts/benchmark_stage11_adversarial_chordal.py` | Cross-size benchmark outputs under `data/algorithm_benchmark_stage11/` |
| `tab:stage11b-adversarial` | `scripts/benchmark_stage11_adversarial_chordal.py` | Adversarial chordal benchmark outputs under `data/algorithm_benchmark_stage11/adversarial_chordal_timing/` |
| `tab:adversarial-clique-chain` | `scripts/benchmark_stage11_adversarial_chordal.py` | Large clique-chain benchmark outputs under `data/algorithm_benchmark_stage11/` |

The benchmark scripts compare the dynamic-programming implementation with recursive PEO enumeration and, where applicable, additional baseline procedures. Some baseline runs are subject to explicit enumeration caps. A capped run should be interpreted as a resource-limit outcome rather than as a completed runtime measurement.

### Stage 12 correctness audit (paper subsection `subsec:stage12-validation`)

The Stage 12 audit is a correctness validation, not a performance benchmark. Its scripts are `stage11_baseline_bundle/run_stage12_full_support_audit.py`, `stage11_baseline_bundle/run_stage12_dp_oracle_support_audit.py`, and `stage11_baseline_bundle/audit_chandran_cliquetree_stage12.py`. The detailed result files are distributed in the companion Stage 12 archive under `stage11_baseline_bundle/data/algorithm_benchmark_stage12/`.

The reconciled DP-oracle audit contains 68 unique graph keys: 52 `SUPPORT_EXACT` and 16 `INCOMPLETE`. Two existing `n=14`, `k=3` keys (seeds `20261201` and `20261202`) were rerun with a four-million PEO cap. Both generators completed all 91 unordered pairs for each key, with zero missing support, invalid PEOs, or mismatches. These are reruns of existing keys, not new graph samples. The original capped attempts remain in the append-only audit log.

For those two reruns, the recorded PEO counts (old generator; clique-tree generator) were 3,518,281 and 3,942,793 for seed `20261201`, and 2,327,819 and 2,249,269 for seed `20261202`. The other 16 incomplete instances remain incomplete and must not be counted as exact validations. The separate Chandran performance benchmark on the 15 `n=14` instances reached its two-million PEO cap on all 15 runs; those capped times are not completed runtime measurements.

## 3. UAV experiments and partition identifiability

| Paper table | Code / experiment | Relevant outputs |
|---|---|---|
| `tab:uav-settings` | `uavrec/experiments/phase_gap/run_sweep.py` | Configuration files: `phase_gap_longchain.yaml`, `phase_gap_longchain_rep2.yaml`, `phase_gap_longchain_systemB.yaml`, and `phase_gap_longchain_rep2_systemB.yaml` |
| `tab:partition-gap-branch` | `uavrec/experiments/phase_gap/run_sweep.py` | `data/phase_gap/mcmc_longchain_final_summary.csv`; `data/phase_gap/tables/gap_summary_tables.md` |
| `tab:partition-gap-chains` | `scripts/analyze_mcmc_exact_alignment.py` | `data/exact_identifiability/mcmc_exact_alignment/` |
| `tab:split-merge` | `scripts/analyze_split_merge.py`; `scripts/replay_split_merge.py` | `data/phase_gap/splitmerge_branching_summary.csv` |
| `tab:uav-exact` | `scripts/run_uav_exact_identifiability.py` | `data/exact_identifiability/uav_exact_identifiability_nodes.csv`; `uav_exact_identifiability_summary.csv`; `uav_exact_identifiability_topologies.csv` |
| `tab:uav-local-stability` | `scripts/run_uav_exact_identifiability.py`; `scripts/audit_direction_support_oracle.py` | Exact identifiability outputs under `data/exact_identifiability/` |
| `tab:uav-instability-decomposition` | `scripts/decompose_uav_scaleup_partition_instability.py` | `data/uav_scaleup_partition_decomposition/` |
| `tab:uav-instability-by-size` | `scripts/decompose_uav_scaleup_partition_instability.py` | `data/uav_scaleup_partition_decomposition/uav_scaleup_partition_decomposition_by_size.csv` |
| `tab:uav-within-cross-replication` | `scripts/audit_uav_scaleup_topology_diversity.py`; `scripts/search_uav_partition_positive_controls.py` | Summary outputs under `data/uav_component_replication_10seeds/` |

The partition-instability decomposition includes both within-topology and cross-topology pair comparisons. The full unstable-pair listing is an intermediate, potentially large output; the summarized decomposition files are the relevant artifacts for the reported aggregate results.

## 4. MCMC diagnostics

| Paper table | Code / experiment | Relevant outputs |
|---|---|---|
| `tab:ess-topology` | `scripts/recompute_ess_from_traces.py` | `data/phase_gap/ess_recomputed/topology_ess.csv`; `ess_summary.csv` |
| `tab:ess-node` | `scripts/recompute_ess_from_traces.py`; `scripts/audit_ess_node_identity.py` | `data/phase_gap/ess_recomputed/node_ess.csv` |
| `tab:partition-rhat` | Computed from the two independent chain outputs using rank-normalized and folded split-\(\widehat R\) diagnostics | Raw chain traces are not included in the ordinary repository snapshot. The two 90-file trace directories (`data/phase_gap/ess_audit_chain1/traces/` and `data/phase_gap/ess_audit_chain2/traces/`) are excluded from this repository snapshot and must be regenerated from the documented MCMC sweep configurations or supplied separately. |
| `tab:split-merge-paired` | `scripts/test_split_merge_paired.py` (uses the stored topology-paired data) | `data/phase_gap/splitmerge_topology_paired_90.csv`; regenerated output: `data/phase_gap/splitmerge_paired_significance.csv`. The script reproduces the three branching-level paired differences, 200,000-resample percentile bootstrap intervals, exact two-sided sign tests, and Holm adjustment. |

The ESS recomputation script is used for effective sample size summaries. It should not be interpreted as the implementation of the split-\(\widehat R\) calculation. The latter is based on the two-chain samples and the rank-normalized and folded diagnostic.

Raw MCMC traces are excluded from the ordinary repository snapshot and should be distributed through the companion trace archive. They can also be regenerated by rerunning the corresponding sweep configurations, although this is a full MCMC experiment rather than a lightweight post-processing step.

## 5. Reproducing the experiments

The following commands illustrate the main reproduction entry points. Run them from the repository root after installing the dependencies listed in `requirements.txt`.

### Joint-support structure experiment

```bash
python scripts/joint_support_structure_experiment.py \
    --min-n 3 \
    --max-n 6 \
    --out data/joint_support_structure_experiment
```

### PEO enumeration versus dynamic programming

```bash
python scripts/benchmark_peo_enumeration_vs_dp_v3_1_rssfix.py \
    --config configs/phase_gap_longchain.yaml \
    --outdir data/algorithm_benchmark
```

### Adversarial chordal benchmarks

```bash
python scripts/benchmark_stage11_adversarial_chordal.py
```

### Random k-tree benchmarks

```bash
python scripts/benchmark_stage11_random_ktree.py
```

### Exact UAV identifiability

```bash
python scripts/run_uav_exact_identifiability.py
```

### ESS recomputation

```bash
python scripts/recompute_ess_from_traces.py
```

Some scripts accept additional arguments or use configuration files to determine their experiment settings. Consult each script's argument parser and the corresponding configuration before changing the defaults.

## 6. Result and archive policy

The repository prioritizes:

- Source code needed to implement the proposed methods.
- Scripts used for the principal experiments and validation.
- Configuration files defining the reported experimental settings.
- Compact result files directly supporting the paper's tables and figures.

Large intermediate outputs, raw traces, and detailed per-instance records need not all be included in the public repository. When these files are not distributed, the corresponding scripts and configurations provide the reproduction route.

The mapping above identifies the principal provenance of each paper table. It does not imply that every intermediate file generated during development is part of the release.

## 7. Scope

This repository accompanies **“Identifiability of Node Attributes and Unlabeled Functional Partitions under Markov Equivalence”** only.