# Reproducibility Manifest

## Paper

Identifiability of Node Attributes and Unlabeled Functional Partitions under Markov Equivalence

The repository contains the implementation, experiment drivers, verification
routines, configurations, and selected outputs associated with the paper.

The manuscript is maintained separately from this repository.

## 1. Core implementation

The `uavrec/` package contains the graph, CPDAG, MEC, direction-support,
functional-identifiability, topology-generation, and MCMC implementations.

Core modules include:

- `uavrec/graph/`
- `uavrec/mec/`
- `uavrec/generator/`
- `uavrec/metrics/`
- `uavrec/experiments/phase_gap/`

## 2. Exhaustive MEC validation

Paper section: Exhaustive MEC Validation.

Relevant experiment families:

- Five-node DAG and MEC enumeration.
- Independent direction-support oracle.
- CPDAG preprocessing validation.
- Role-system A/B comparison.
- All-MEC and connected-MEC identifiability analysis.

Relevant root-level verification scripts include:

- `verify_general_cpdag_mec.py`
- `verify_all_peo_global_extensions.py`
- `verify_boundary_role_theory.py`
- `verify_role_identifiability.py`
- `verify_partition_identifiability.py`
- `verify_pure_sink_role_theory.py`
- `verify_chordal_peo_support.py`
- `verify_pair_direction_support_dp.py`
- `validate_general_role_theory.py`

Additional scripts are retained when required by the dependency graph.

## 3. Exhaustive joint-support geometry

Paper section: Exhaustive study of joint-support geometry.

Main driver:

- `scripts/joint_support_structure_experiment.py`

Output directory:

- `data/joint_support_structure_experiment/`

The experiment enumerates connected labeled chordal graphs and evaluates
the row/column convexity properties of joint direction support.

The manifest and compact summaries should accompany the released results.
Large row-level tables may be distributed separately.

## 4. Algorithmic validation and scaling

Paper section: Algorithmic Validation and Scaling.

### 4.1 Main PEO/DP benchmark

- `scripts/benchmark_peo_enumeration_vs_dp_v3_1_rssfix.py`
- Configuration: `configs/phase_gap_longchain.yaml`
- Output: `data/algorithm_benchmark/`

Only the final v3.1 RSS-fixed implementation is retained as the main
benchmark entry point. Earlier iterations are development history.

### 4.2 Adversarial chordal benchmark

- `scripts/benchmark_stage11_adversarial_chordal.py`
- Output: `data/algorithm_benchmark_stage11/adversarial_chordal_timing/`

### 4.3 Random-growth k-tree benchmark

- `scripts/benchmark_stage11_random_ktree.py`
- Output: `data/algorithm_benchmark_stage11/`

### 4.4 Chandran-style and three-way baselines

Relevant scripts in `stage11_baseline_bundle/` include:

- `benchmark_chandran_peo_vs_dp.py`
- `benchmark_chandran_random_ktree.py`
- `benchmark_three_way_fixed.py`
- `merge_chandran_cross_size.py`

The formal Chandran input batches under
`stage11_baseline_bundle/data/algorithm_benchmark_stage11/`
are retained separately from the merged cross-size results under
`stage11_baseline_bundle/data/algorithm_benchmark_stage11/chandran_cross_size_n8_n14/`.
The formal batches are source inputs to the merge, not duplicate copies;
both are retained to preserve provenance. Smoke-test outputs are not
part of the release.

The associated Stage 11 and Stage 13 result directories are retained
when they correspond to tables reported in the manuscript. Runs stopped
at a PEO output cap are resource-limit outcomes, not completed runtime
measurements.

### 4.5 Stage 12 correctness validation

Relevant scripts include:

- `stage11_baseline_bundle/run_stage12_full_support_audit.py`
- `stage11_baseline_bundle/run_stage12_dp_oracle_support_audit.py`
- `stage11_baseline_bundle/audit_chandran_cliquetree_stage12.py`

The retained Stage 12 outputs include:

- `cliquetree_correctness_precheck/`
- `full_support_audit/`
- `dp_oracle_support_audit/`
- `dp_oracle_support_audit_merged/`
- `random_ktree_n14/`

These outputs validate PEO initialization and support agreement with
the relevant oracle; they are correctness-validation artifacts and
must be distinguished from performance results.

The reconciled merged DP-oracle audit contains 68 unique instances: 52 are
marked `SUPPORT_EXACT` and 16 are marked `INCOMPLETE`. Two existing
`n=14`, `k=3` instances (seeds `20261201` and `20261202`) were rerun with
a four-million PEO cap. For each rerun, both generators completed all 91
unordered pairs, with zero missing support, invalid PEOs, or mismatches.
The reruns do not add graph samples; they replace the earlier capped
attempts for the same graph keys in the merged summary and pair-support
files. The append-only audit log retains both the original capped attempts
and the successful reruns.

The four PEO counts for the successful reruns were 3,518,281 and 3,942,793
for seed `20261201` (original and clique-tree generators, respectively),
and 2,327,819 and 2,249,269 for seed `20261202`. The remaining 16
instances are incomplete and must not be described as successful support
validations. The detailed Stage 12 files are distributed as a companion
archive, with SHA256 checksums, rather than as ordinary GitHub-tracked files.
The companion archive is named
`identifiability-stage12-audit-results-52exact-16incomplete.zip`. It contains
the merged instance summary, pair-support records, DP-oracle statistics,
audit logs, archive information, and SHA256 checksums. It is a correctness-
audit artifact, not a performance-benchmark result bundle. The archive is
reserved for distribution as a GitHub Release asset after the paper is
formally published; no public download link is provided before publication.

In the separate Stage 12 n=14 random-k-tree performance benchmark, the
Chandran runs reached the two-million PEO output cap on all 15 instances.
Their capped times are not completed runtime measurements, and the results
do not establish a completed-run speedup over the DP method. This
performance benchmark must not be conflated with the DP-oracle support
correctness audit or its two successful four-million-cap reruns.


#### Stage 12 companion ZIP — GitHub Release asset

The separate archive `identifiability-stage12-audit-results-52exact-16incomplete.zip`
is the required Stage 12 correctness-audit Release asset. It is distinct from
the V29 MCMC/ESS companion dataset archived on Zenodo.

- File size: 137,961 bytes
- SHA-256: `7673e7dacd46e5cfc338376c9d0445c2da53845820bd3414324cdd75204400b8`
- ZIP integrity: verified; 16 entries

The checksum above was computed from the approved Library copy of the ZIP.
Before uploading, verify that the local upload copy has this exact SHA-256.
The asset may be uploaded to a GitHub Release while the repository remains
Private; it will remain inaccessible to the public until repository visibility
is changed. After upload, verify the Release asset listing and download
integrity. Do not substitute the V29 Zenodo archive for this ZIP.

### 4.6 UAV scale-up benchmarks

Two distinct experiments are retained:

- `scripts/benchmark_uav_scaleup_dp.py`
  - sampled target-pair benchmark
  - output: `data/uav_scaleup_benchmark/`

- `scripts/benchmark_uav_scaleup_all_pairs.py`
  - all unordered target pairs
  - output: `data/uav_scaleup_all_pairs_benchmark/`

The all-pairs experiment covers 6,850 target-pair computations across
40 nontrivial components.

### 4.7 Synthetic and memory benchmarks

The deterministic synthetic chordal, random k-tree, adversarial graph,
Python allocation, and process-memory experiments are included where
their results are reported in the manuscript.

## 5. UAV functional topology experiments

Paper section: UAV Functional Topology Experiments.

### 5.1 Original 90-topology exact analysis

- `scripts/run_uav_exact_identifiability.py`
- Configuration: `configs/phase_gap_longchain.yaml`
- Output: `data/exact_identifiability/`

### 5.2 MCMC experiments

Main driver:

- `uavrec/experiments/phase_gap/run_sweep.py`

Configurations:

- `configs/phase_gap_longchain.yaml`
- `configs/phase_gap_longchain_rep2.yaml`
- `configs/phase_gap_longchain_systemB.yaml`
- `configs/phase_gap_longchain_rep2_systemB.yaml`

Relevant post-processing scripts:

- `scripts/analyze_mcmc_exact_alignment.py`
- `scripts/analyze_split_merge.py`
- `scripts/compare_role_system_A_B.py`
- `scripts/recompute_ess_from_traces.py`
- `scripts/validate_exact_role_mechanism.py`
- `scripts/replay_split_merge.py`
- `scripts/test_split_merge_paired.py`

MCMC traces are large generated artifacts and are excluded from the ordinary
GitHub snapshot. The ESS post-processing script expects 90 `.npz` files per
chain under `data/phase_gap/ess_audit_chain1/traces/` and
`data/phase_gap/ess_audit_chain2/traces/`, each with 50,000 samples and
10,000 burn-in iterations. These files must be supplied separately or regenerated from the documented
sweep configurations.
The ESS script does not compute split-\(\widehat R\); the paper's
rank-normalized and folded split-\(\widehat R\) diagnostics are a
separate analysis. The paper's topology-paired split-minus-merge table is
reproduced from `data/phase_gap/splitmerge_topology_paired_90.csv` by
`scripts/test_split_merge_paired.py`; the script writes
`data/phase_gap/splitmerge_paired_significance.csv` using 200,000
percentile-bootstrap resamples (seed 20261127), exact two-sided sign tests,
and Holm adjustment across the three branching conditions.

### 5.2.1 V29 MCMC/ESS reproducibility audit

The V29 MCMC/ESS audit report is distributed at
`docs/audits/MCMC_ESS_Reproducibility_Audit_V29_2026-12-04.md`.
The read-only verification entry points are:

- `scripts/audit_ess_node_identity.py`
- `scripts/audit_ess_recomputation.py`
- `scripts/audit_mcmc_chain_protocol.py`

The report records the n=4 exact-uniformity comparison, node-identity and
trace-algebra checks, independent ESS recomputation, and paired-chain
protocol/R-hat verification, together with the limitations of each check.
These report and script files are part of the direct reproducibility release,
not disposable development logs. The raw MCMC trace inputs are maintained as
a separate companion dataset, not as part of the ordinary source snapshot.

The companion archive `V29_MCMC_ESS_Audit_Data_2026-12-04.tar.gz` contains 180 NPZ trace files (90 per chain)
and two `nodes.parquet` files. Its size is 5366467 bytes and its
SHA256 is `cb982d504f082a173f2f1ca7b1aea665c2a91380fe4905da5ffad5bea5eb6e31`. It is licensed under CC BY 4.0. The archive
has passed independent extraction, integrity, and per-file checksum checks (185 checksum entries).
A DOI has been reserved (10.5281/zenodo.24822477) and will be formally registered when the Zenodo upload is published. The dataset has not yet been published, and no public download URL is available.
The dataset is not part of the ordinary GitHub source snapshot. Until publication, the traces can be regenerated from the
documented sweep configurations.

### 5.3 Expanded 40-topology exact analysis

Configuration:

- `configs/phase_gap_scaleup.yaml`

Relevant scripts:

- `scripts/screen_uav_scaleup.py`
- `scripts/audit_uav_scaleup_topology_diversity.py`
- `scripts/decompose_uav_scaleup_partition_instability.py`
- `scripts/benchmark_uav_scaleup_dp.py`
- `scripts/benchmark_uav_scaleup_all_pairs.py`

Relevant outputs:

- `data/uav_scaleup_screen/`
- `data/uav_scaleup_topology_audit/`
- `data/uav_scaleup_partition_decomposition/`
- `data/uav_scaleup_benchmark/`
- `data/uav_scaleup_all_pairs_benchmark/`

### 5.4 Independent 900-topology replication

Main driver:

- `scripts/search_uav_partition_positive_controls.py`

Configuration:

- `configs/phase_gap_terminal_mild_heterogeneous.yaml`

The reported independent replication uses ten new seeds and 900 topologies,
with both role systems evaluated.

Output:

- `data/uav_component_replication_10seeds/`

The CSV and JSONL raw records are alternative representations of large
topology-level data. They should not both be committed by default.

## 6. Result publication policy

The repository and its formal release should include:

- compact result summaries;
- experiment manifests and configuration files;
- the result tables needed to reproduce the manuscript;
- selected detailed validation records where they are needed to verify
  correctness claims;
- the V29 MCMC/ESS audit report and its read-only verification scripts.

Large raw data, MCMC traces, and duplicate representations may be distributed
through a separate archive or release asset.

No reported result should be left without either a traceable result file
or a documented command for regenerating it.

## 7. Exclusions

The repository is dedicated to the paper above.

Code and data belonging to the separate weighted monophonic-convex
optimization paper are excluded, including the clique-tree convex-DP
experiments and their associated outputs.

Development backups, obsolete benchmark versions, temporary smoke tests,
and intermediate outputs are not part of the public release unless they
are required to reproduce a reported result.

## 8. Reproducibility

The README provides:

- environment setup;
- dependency installation;
- experiment commands;
- expected output paths;
- links between experiment outputs and manuscript tables;
- notes on long-running experiments and separately distributed data.