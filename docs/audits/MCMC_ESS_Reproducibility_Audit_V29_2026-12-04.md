# MCMC and ESS Reproducibility Audit — V29

**Audit date:** 2026-12-04  
**Manuscript:** *Identifiability of Node Attributes and Unlabeled Functional Partitions under Markov Equivalence*  
**Manuscript baseline:** `Identifiability_Node_Attributes_Unlabeled_Functional_PartitionsV29.tex`  
**Manuscript SHA-256:** `a7e23c3ab38f9be4c5e9dccce78c77db9c5ae27c8172437fedfca8bcc87b32c7`  
**Repository audit branch:** `research-audit-fixes-2026-12-04`  
**Code revision used for the final protocol/R-hat audit:** `2f5fc0cf6c4bb55d9fab7069ff593ecdd40178dc`

This record documents the completed, read-only checks of the MCMC/ESS evidence associated with manuscript V29. It records observed results and their scope; it does not claim more than the tests establish.

## Results

### 1. Exact-uniformity comparison on four vertices — PASS

The production MCMC sampler was compared with exact enumeration on the (n=4) test instance family:

- 543 DAGs and 185 Markov-equivalence classes.
- Burn-in: 5,000; retained samples per MEC: 20,000.
- Mean total-variation distance: 0.0088482.
- Median: 0.00610; 90th percentile: 0.02433; maximum: 0.0497.
- Required maximum total-variation distance: 0.1.
- Exact mean Gap: 0.3795580110; MCMC estimated mean Gap: 0.3795213398.
- Mean absolute Gap error: 0.00386546; RMSE: 0.00552641; maximum absolute error: 0.02475.

The production sampler stayed within each MEC and met the stated (n=4) uniformity tolerance. This is a finite test at (n=4), not a proof of mixing or convergence for arbitrary graph sizes.

### 2. Node-identity and trace-algebra audit — PASS

The read-only audit checked both chains:

- 3,240 node-ESS rows per chain matched the corresponding node identities.
- 720 constant node traces per chain were identified as terminal-role nodes (IDs 28–35).
- 90 topologies per chain were checked; the decomposition was exact for all 90.
- The trace relations `coord = 6 * relay` and `term = 0` held.
- The topology-level identity
  [
  \mathrm{Gap}=(2n_c/n)\,\mathrm{coord}=(2n_r/n)\,\mathrm{relay}
  ]
  held for all checked topologies.
- Across both chains, 6,480 node-chain traces comprised 5,040 nonconstant traces and 1,440 constant terminal traces; all 180 topology terminal traces were zero.

An initial audit-script formula incorrectly compared Gap with a single weighted component and reported a false mismatch. The formula was corrected to the full identity above; the corrected read-only audit passed. This was an audit-script correction, not a change to the manuscript or raw data.

### 3. ESS recomputation from saved traces — PASS

The independent recomputation audit checked:

- 180 NPZ trace files.
- 900 topology ESS rows.
- 6,480 node ESS rows.
- All source traces were finite; node traces were binary.
- Saved per-trace ESS values and summary quantiles matched the recomputed values.

The ESS implementation uses FFT autocorrelation and Geyer's initial-positive-sequence pair truncation with a monotone sequence; constant traces are marked as undefined rather than assigned an ordinary ESS. Non-finite traces are rejected, and ESS values are bounded to the trace length. The audit also accounts for the `ips_no_positive_pairs` invalid-status category; its observed count in this data set was zero.

### 4. Paired-chain protocol and V29 rank-normalized split-R-hat summaries — PASS

The final protocol audit checked 180 trace files and confirmed:

- Shared topology-generation seed: `20261129`.
- Independent MCMC seed bases: `20261130` and `20261131`.
- Burn-in: 10,000.
- Retained draws: 50,000 per trace.
- Paired topology metadata and run settings matched.
- Recomputed rank-normalized/folded split-\hat{R} summaries matched every reported V29 summary.

| Branching | Median max-\hat{R} | P90 max-\hat{R} | Maximum | Count above 1.01 |
|---:|---:|---:|---:|---:|
| 1 | 1.00199 | 1.00608 | 1.00783 | 0 |
| 2 | 1.00372 | 1.01196 | 1.01503 | 5 |
| 3 | 1.00266 | 1.00665 | 1.01231 | 1 |

The exceedances are retained and reported as observed; they were not filtered out. R-hat diagnoses the monitored partition trace. It is not a proof of convergence over the full MEC state space.

## Reproduction entry points

The following commands describe the local audit workflow. The trace data are expected under the repository's `data/phase_gap` tree; the audit scripts are in the audit branch.

Activate the project environment:

```bash
source /home/tianzhang/yolo_env/bin/activate
```

Run the (n=4) exact-uniformity test from the repository root:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python uavrec/experiments/phase_gap/test_mcmc_uniform_n4.py
```

For audits that read the archived traces while importing the audit-branch scripts, run from the data-owning repository root and point `PYTHONPATH` at the audit worktree:

```bash
cd /home/tianzhang/UAVsRecognizability
export PYTHONPATH="/home/tianzhang/UAVsRecognizability-audit-2026-12-04${PYTHONPATH:+:$PYTHONPATH}"
python /home/tianzhang/UAVsRecognizability-audit-2026-12-04/scripts/audit_ess_recomputation.py
python /home/tianzhang/UAVsRecognizability-audit-2026-12-04/scripts/audit_mcmc_chain_protocol.py
```

The node-identity/trace-algebra audit was also run read-only against the same archived trace tree. The commands above are environment-specific paths from the audited machine; adapt only the paths when reproducing elsewhere, not the audit inputs or expected manuscript baseline.

## Scope and limitations

- These are empirical reproducibility checks of the recorded (n=4) comparison and the archived two-chain trace data. They do not establish finite-run convergence for all MECs, all graph sizes, or all parameter settings.
- The R-hat results concern the monitored partition trace only; they do not certify full-MEC convergence.
- The audit did not modify manuscript V29, raw experimental data, or the main branch.
- The manuscript source is identified here by its filename and SHA-256; this repository audit record does not itself archive or replace the manuscript source/PDF.
- This record concerns only the identifiability paper and its MCMC/ESS evidence. It does not include the separate weighted monophonic-convex optimization paper.

## Conclusion

All four listed MCMC/ESS checks passed in the audited configurations, including exact agreement between recomputed and manuscript-reported V29 R-hat summaries. The limitations above remain part of the result and should accompany any interpretation of the diagnostics.
