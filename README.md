# Identifiability of Node Attributes and Unlabeled Functional Partitions

This repository accompanies the paper *Identifiability of Node Attributes and Unlabeled Functional Partitions*. It contains the implementation, experiment scripts, configurations, and selected experimental results used in the paper.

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

This experiment evaluates the dynamic-programming algorithm on random-growth k-tree instances of different sizes and clique widths.

### 3.5 UAV Scale-Up Benchmarks

```bash
python scripts/benchmark_uav_scaleup_all_pairs.py \
  --config configs/phase_gap_scaleup.yaml \
  --outdir data/uav_scaleup_all_pairs_benchmark
```

This benchmark evaluates pairwise support computations on larger UAV instances.

Additional screening and instability-decomposition experiments are implemented in the corresponding scripts under `scripts/`.

### 3.6 Exact UAV Identifiability Analysis

```bash
python scripts/run_uav_exact_identifiability.py
```

This script runs the exact identifiability analysis for the configured UAV topologies.

The associated results are stored under:

```text
data/exact_identifiability/
```

### 3.7 Effective Sample Size Recalculation

```bash
python scripts/recompute_ess_from_traces.py
```

This script recomputes effective sample size (ESS) summaries from the stored MCMC traces.

The resulting summaries are stored under:

```text
data/phase_gap/ess_recomputed/
```

**Note:** This script computes ESS statistics. It does not calculate the split-\hat{R} statistics reported in the paper.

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

The stored traces are located under:

```text
data/phase_gap/ess_audit_chain1/traces/
data/phase_gap/ess_audit_chain2/traces/
```

ESS summaries can be recomputed using:

```bash
python scripts/recompute_ess_from_traces.py
```

The partition-level split-\hat{R} values reported in the paper were calculated using rank-normalized and folded split-\hat{R} diagnostics.

The ESS recalculation script should not be interpreted as an implementation of the split-\hat{R} calculation.

## 8. Release and Archival Policy

The release file selection is documented in:

- `release_whitelist.json`
- `RELEASE_MANIFEST.md`

These files distinguish materials included directly in the release from files designated for separate archival handling.

Some large intermediate datasets are not required for the ordinary reproduction workflow. Their archival status is specified by the release manifest.

The repository preserves selected experimental outputs so that readers can inspect the reported results without rerunning every computational experiment.

## 9. Scope

This repository accompanies the paper:

*Identifiability of Node Attributes and Unlabeled Functional Partitions*

It does not contain the materials for the separate paper on weighted monophonic-convex optimization on chordal graphs.