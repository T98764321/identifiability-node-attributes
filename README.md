# Identifiability of Node Attributes and Unlabeled Functional Partitions

This repository accompanies the paper *Identifiability of Node Attributes and Unlabeled Functional Partitions under Markov Equivalence*. It contains the implementation, experiment scripts, configurations, and selected experimental results used in the paper.

The repository is intended to support verification of the theoretical results and reproduction of the computational experiments reported in the paper.

## 1. Repository Structure

- `uavrec/`: implementation of the identifiability methods and experiment modules.
- `scripts/`: experiment, benchmark, analysis, and validation scripts.
- `configs/`: parameter configurations used in the experiments.
- `data/`: selected experimental outputs and summary results.
- `stage11_baseline_bundle/`: baseline implementations and associated benchmark materials.
- `supplementary/theorem_checks/`: supplementary machine-readable outputs from theoretical verification.
- `requirements.txt`: Python dependencies.
- `PAPER_RESULT_MAPPING.md`: mapping between the paper's tables and the corresponding scripts and experimental results.
- `release_whitelist.json`: release file selection.
- `RELEASE_MANIFEST.md`: additional information about the release contents.

## 2. Environment Setup

Run commands from the repository root.

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

The dependencies include:

- NumPy
- pandas
- Matplotlib
- PyYAML
- tqdm
- pyAgrum
- NetworkX (graph construction and benchmark families)
- PyArrow (Parquet input/output used by MCMC post-processing)

## 3. Reproducing Experiments

The following commands provide representative entry points for the main computational experiments. Use the corresponding configuration files and original parameter settings when reproducing a particular result.

### 3.1 Joint Support Structure Experiment

```bash
python scripts/joint_support_structure_experiment.py \
  --min-n 3 \
  --max-n 6 \
  --out data/joint_support_structure_experiment
```

This experiment enumerates connected labeled chordal graphs over the specified size range and investigates the joint support structure.

The output directory contains aggregate results and supporting analyses.

### 3.2 PEO Enumeration and Dynamic Programming Benchmarks

```bash
python scripts/benchmark_peo_enumeration_vs_dp_v3_1_rssfix.py \
  --config configs/phase_gap_longchain.yaml \
  --outdir data/algorithm_benchmark
```

This benchmark compares recursive PEO enumeration with the dynamic-programming approach on synthetic chordal graph instances.

The configuration file specifies the experiment parameters.

### 3.3 Adversarial Chordal Graph Benchmarks

```bash
python scripts/benchmark_stage11_adversarial_chordal.py
```

This experiment evaluates the algorithms on structured chordal graph families, including complete graphs, stars, split graphs, and clique chains.

The corresponding benchmark results are stored under:

```text
data/algorithm_benchmark_stage11/
```

### 3.4 Random-Growth k-Tree Benchmarks

```bash
python scripts/benchmark_stage11_random_ktree.py
```

This experiment evaluates the dynamic-programming algorithm on random-growth k-tree instances of different sizes and clique widths. The default run uses the script's configured size, width, seed, timeout, and PEO-cap settings; consult `--help` before launching a full benchmark.

### 3.5 Stage 12 PEO-support correctness audit

The Stage 12 DP-oracle audit compares both Chandran-style PEO generators with the exact pair-support DP. Its result bundle is distributed separately from the ordinary repository files (see `RELEASE_MANIFEST.md`). The merged audit currently records 68 unique instances: 52 `SUPPORT_EXACT` and 16 `INCOMPLETE`. Incomplete cases are resource-limited or otherwise unfinished and are not counted as successful validations.

To rerun the two completed `n=14`, `k=3` instances with an explicit four-million PEO cap, run from the repository root:

```bash
cd stage11_baseline_bundle
python run_stage12_dp_oracle_support_audit.py \
  --max-peos 4000000 \
  --timeout 180 \
  --dp-timeout 900 \
  --include-keys 'random_ktree:n14:k3:seed20261201,random_ktree:n14:k3:seed20261202' \
  --outdir data/algorithm_benchmark_stage12/dp_oracle_support_audit_4m_rerun
cd ..
```

The two keys are reruns of existing graph instances, not additional samples. The audit log and CSV outputs should be retained together; do not append rerun pair rows to the merged CSVs without replacing the corresponding capped rows.

### 3.6 UAV Scale-Up Benchmarks

```bash
python scripts/benchmark_uav_scaleup_all_pairs.py \
  --config configs/phase_gap_scaleup.yaml \
  --outdir data/uav_scaleup_all_pairs_benchmark
```

This benchmark evaluates pairwise support computations on larger UAV instances.

Additional screening and instability-decomposition experiments are implemented in the corresponding scripts under `scripts/`.

### 3.7 Exact UAV Identifiability Analysis

```bash
python scripts/run_uav_exact_identifiability.py
```

This script runs the exact identifiability analysis for the configured UAV topologies.

The associated results are stored under:

```text
data/exact_identifiability/
```

### 3.8 Effective Sample Size Recalculation

```bash
python scripts/recompute_ess_from_traces.py
```

This script recomputes effective sample size (ESS) summaries from the MCMC trace files. It expects exactly 90 `.npz` files in each of the two input directories listed in Section 7, with 50,000 samples and a 10,000-sample burn-in. Those raw traces are not included in the ordinary GitHub repository snapshot; regenerate the two trace sets with the documented MCMC sweep configurations (or obtain the trace files separately) and place them at the documented paths before running this command. The script has fixed input/output paths and does not accept command-line arguments.

The resulting summaries are stored under:

```text
data/phase_gap/ess_recomputed/
```

**Note:** This script computes ESS statistics. It does not calculate the split-\hat{R} statistics reported in the paper.

### 3.9 Topology-paired split-merge inference

The paper's split-minus-merge table is reproducible from the released topology-paired CSV; it does not require raw MCMC traces. Run:

```bash
python scripts/test_split_merge_paired.py
```

The script uses 200,000 percentile-bootstrap resamples with seed `20261127`, exact two-sided sign tests, and Holm adjustment across the three branching conditions. It writes `data/phase_gap/splitmerge_paired_significance.csv`.

### 3.10 V29 MCMC/ESS reproducibility audit

The V29 MCMC/ESS audit record is available at
[`docs/audits/MCMC_ESS_Reproducibility_Audit_V29_2026-12-04.md`](docs/audits/MCMC_ESS_Reproducibility_Audit_V29_2026-12-04.md).
It records the n=4 exact-uniformity check, node-identity and trace-algebra
checks, independent ESS recomputation, and the paired-chain/R-hat audit,
including the scope limitations of each result.

The production-sampler n=4 check can be run from the repository root:

```bash
python uavrec/experiments/phase_gap/test_mcmc_uniform_n4.py
```

The archived-trace audits require the corresponding local trace data and
node Parquet files; those raw MCMC traces are not part of the ordinary
GitHub snapshot. With those inputs available under `data/phase_gap/`,
run from the repository root:

```bash
python scripts/audit_ess_node_identity.py
python scripts/audit_ess_recomputation.py
python scripts/audit_mcmc_chain_protocol.py
```

These commands are read-only audits. The ESS recomputation and chain-protocol
checks require the two 90-file trace sets described in Section 7. The
node-identity audit requires the archived per-chain node Parquet files and
the recomputed ESS node table. The audit report records the exact input
counts and the results checked against manuscript V29.

The GitHub Actions workflow runs syntax compilation and the n=4
production-sampler check only. It does not run the archived-trace audits or
claim to establish convergence for arbitrary graph sizes.

## 4. Experimental Configurations

The `configs/` directory contains the parameter configurations used in the experiments.

Relevant configuration families include:

- `phase_gap_longchain.yaml`
- `phase_gap_longchain_rep2.yaml`
- `phase_gap_longchain_systemB.yaml`
- `phase_gap_longchain_rep2_systemB.yaml`
- `phase_gap_scaleup.yaml`
- `phase_gap_terminal_mild_heterogeneous.yaml`
- `phase_gap_terminal_strong_heterogeneous.yaml`
- `phase_gap_terminal_uniform.yaml`

For reproducibility, the configuration corresponding to the target experiment should be used rather than relying on default script parameters.

## 5. Experimental Results

Selected experimental results are included in `data/`.

The repository retains summary outputs that support the tables and findings reported in the paper. These include:

- Joint support structure and convexity results.
- PEO enumeration and dynamic-programming benchmark results.
- Adversarial chordal graph benchmark results.
- Random-growth k-tree benchmark results.
- UAV scale-up and exact identifiability results.
- MCMC partition-gap summaries.
- ESS summaries and split-merge analyses.

Not every intermediate output needs to be regenerated to inspect the reported results. The included summaries provide the principal reference results used in the paper.

## 6. Mapping Paper Tables to Code and Data

The file `PAPER_RESULT_MAPPING.md` provides a table-by-table correspondence between the 32 tables in the manuscript and their relevant:

- Implementation and experiment scripts.
- Configuration files.
- Stored experimental results.
- Reproduction notes and limitations.

Where a dedicated reproduction script is not available for a reported statistic, this is stated explicitly in the mapping.

## 7. MCMC Diagnostics

The MCMC experiments use multiple chains and topology configurations.

The ESS recomputation and paired-chain audit use 90 trace files for each of two independent chains. The raw `.npz` files are excluded from the ordinary GitHub source release and are supplied in a separately prepared companion dataset:

- Archive: `V29_MCMC_ESS_Audit_Data_2026-12-04.tar.gz`
- Contents: 180 `.npz` trace files and 2 `nodes.parquet` files
- Archive size: 5,366,467 bytes
- SHA256: `cb982d504f082a173f2f1ca7b1aea665c2a91380fe4905da5ffad5bea5eb6e31`
- License: CC BY 4.0

The archive has passed independent extraction, integrity, and per-file checksum checks (185 entries). A DOI has been reserved (10.5281/zenodo.24822477) and will be formally registered when the Zenodo upload is published. The dataset has not yet been published, and no public download URL is available. Until publication, the traces can also be regenerated using the documented MCMC sweep configurations.

The expected repository paths after extraction are:

```text
data/phase_gap/ess_audit_chain1/traces/
data/phase_gap/ess_audit_chain2/traces/
```

After placing the traces at those paths, ESS summaries can be recomputed using:

```bash
python scripts/recompute_ess_from_traces.py
```

The partition-level split-\hat{R} values reported in the paper were calculated using rank-normalized and folded split-\hat{R} diagnostics.

The ESS recalculation script should not be interpreted as an implementation of the split-\hat{R} calculation. The raw traces used for the split-\hat{R} diagnostics are not included in the ordinary GitHub snapshot, but are included in the V29 companion dataset described above. Its DOI has been reserved and will be formally registered when the Zenodo upload is published. Once the dataset is published, the underlying traces can be used to independently recompute the reported diagnostics.

## 8. Release and Archival Policy

The release file selection is documented in:

- `release_whitelist.json`
- `RELEASE_MANIFEST.md`

These files distinguish materials included directly in the release from files designated for separate archival handling.

Some large intermediate datasets are not required for the ordinary reproduction workflow. Their archival status is specified by the release manifest. In particular, the Stage 12 correctness-audit bundle, `identifiability-stage12-audit-results-52exact-16incomplete.zip`, is a separate required GitHub Release asset (not the V29 MCMC/ESS Zenodo dataset). Its verified Library-copy SHA256 is `7673e7dacd46e5cfc338376c9d0445c2da53845820bd3414324cdd75204400b8` (137,961 bytes; 16 ZIP entries). It can be uploaded while the repository is Private; the asset remains inaccessible to the public until the repository is made Public. Verify the upload copy against this SHA256 and verify the asset download after upload. The V29 MCMC companion dataset (`V29_MCMC_ESS_Audit_Data_2026-12-04.tar.gz`) has been independently extracted and checksum-verified. Its DOI has been reserved (10.5281/zenodo.24822477) and will be formally registered when the Zenodo upload is published. Its archive size is 5,366,467 bytes and its SHA256 is `cb982d504f082a173f2f1ca7b1aea665c2a91380fe4905da5ffad5bea5eb6e31`. It is not part of the ordinary GitHub source snapshot.

The repository preserves selected experimental outputs so that readers can inspect the reported results without rerunning every computational experiment.

## 9. Scope

This repository accompanies the paper:

*Identifiability of Node Attributes and Unlabeled Functional Partitions under Markov Equivalence*

