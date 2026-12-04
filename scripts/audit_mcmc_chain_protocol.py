"""Read-only audit of the two long-chain MCMC runs and V29 R-hat table.

Run from the repository root:
    python scripts/audit_mcmc_chain_protocol.py

The script checks the paired run configurations and trace metadata, then
recomputes rank-normalized and folded rank-normalized split-Rhat from the
50,000 post-burn-in partition-mismatch draws. It does not write files.
"""
from pathlib import Path
from statistics import NormalDist

import numpy as np
import yaml

ROOT = Path("data/phase_gap")
CONFIG_1 = Path("configs/phase_gap_longchain.yaml")
CONFIG_2 = Path("configs/phase_gap_longchain_rep2.yaml")
EXPECTED_SEEDS = {"chain1": 20261130, "chain2": 20261131}
EXPECTED_RHAT = {
    1: (1.00199, 1.00608, 1.00783, 0),
    2: (1.00372, 1.01196, 1.01503, 5),
    3: (1.00266, 1.00665, 1.01231, 1),
}
NORMAL = NormalDist()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def load_config(path):
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def rank_normalize(values):
    """Blom rank normalization with average ranks for tied observations."""
    values = np.asarray(values, dtype=float)
    flat = values.reshape(-1)
    unique, inverse, counts = np.unique(
        flat, return_inverse=True, return_counts=True
    )
    del unique
    # Average one-based rank for each distinct value.
    average_ranks = np.cumsum(counts) - (counts - 1) / 2.0
    ranks = average_ranks[inverse]
    unique_probabilities = (
        average_ranks - 3.0 / 8.0
    ) / (flat.size + 1.0 / 4.0)
    unique_z = np.fromiter(
        (NORMAL.inv_cdf(float(p)) for p in unique_probabilities),
        dtype=np.float64,
        count=len(unique_probabilities),
    )
    return unique_z[inverse].reshape(values.shape)


def classical_rhat(split_chains):
    m, n = split_chains.shape
    require(m >= 2 and n >= 2, "R-hat requires at least two chains and draws")
    chain_means = np.mean(split_chains, axis=1)
    chain_vars = np.var(split_chains, axis=1, ddof=1)
    within = float(np.mean(chain_vars))
    if not np.isfinite(within) or within <= 0:
        return float("nan")
    between = n * float(np.var(chain_means, ddof=1))
    var_hat = ((n - 1.0) / n) * within + between / n
    return float(np.sqrt(var_hat / within))


def rank_normalized_split_rhat(two_chains):
    """Maximum of bulk rank-normalized and folded rank-normalized split-Rhat."""
    chains = np.asarray(two_chains, dtype=float)
    require(chains.ndim == 2 and chains.shape[0] == 2,
            f"Expected two chains, got shape {chains.shape}")
    require(chains.shape[1] == 50000,
            f"Expected 50,000 draws per chain, got {chains.shape[1]}")
    require(np.all(np.isfinite(chains)), "Non-finite partition trace")
    half = chains.shape[1] // 2
    split = np.concatenate(
        [chains[:, :half], chains[:, -half:]], axis=0
    )
    bulk = classical_rhat(rank_normalize(split))
    folded = np.abs(split - np.median(split))
    tail = classical_rhat(rank_normalize(folded))
    return max(bulk, tail), bulk, tail


def main():
    cfg1 = load_config(CONFIG_1)
    cfg2 = load_config(CONFIG_2)
    require(cfg1.get("mcmc_seed") == EXPECTED_SEEDS["chain1"],
            "Chain 1 config has an unexpected MCMC seed")
    require(cfg2.get("mcmc_seed") == EXPECTED_SEEDS["chain2"],
            "Chain 2 config has an unexpected MCMC seed")

    comparable1 = dict(cfg1)
    comparable2 = dict(cfg2)
    comparable1.pop("mcmc_seed", None)
    comparable2.pop("mcmc_seed", None)
    require(comparable1 == comparable2,
            "The two run configs differ beyond their MCMC seed")

    require(int(cfg1["seed"]) == 20261129,
            "Unexpected shared topology-generation seed")
    require(int(cfg1["topology_limit"]) == 30,
            "Expected 30 topologies per branching condition")
    require(int(cfg1["K_mec"]) == 50000,
            "Expected 50,000 retained states")
    require(int(cfg1["mcmc_burn_in"]) == 10000,
            "Expected 10,000 burn-in steps")

    traces = {}
    expected_keys = {
        (branching, topology_id)
        for branching in (1, 2, 3)
        for topology_id in range(30)
    }

    for chain, seed in EXPECTED_SEEDS.items():
        trace_dir = ROOT / f"ess_audit_{chain}" / "traces"
        files = sorted(trace_dir.glob("*.npz"))
        require(len(files) == 90,
                f"{chain}: expected 90 trace files, found {len(files)}")
        chain_traces = {}
        for path in files:
            with np.load(path, allow_pickle=False) as z:
                branching = int(z["branching"])
                topology_id = int(z["topology_id"])
                key = (branching, topology_id)
                require(key not in chain_traces,
                        f"{chain}: duplicate topology key {key}")
                require(int(z["mcmc_seed_base"]) == seed,
                        f"{path}: MCMC seed metadata mismatch")
                require(int(z["n_samples"]) == 50000,
                        f"{path}: retained sample count mismatch")
                require(int(z["burn_in"]) == 10000,
                        f"{path}: burn-in metadata mismatch")
                require(branching in (1, 2, 3) and 0 <= topology_id < 30,
                        f"{path}: unexpected topology key {key}")
                trace = np.asarray(z["partition_mismatches"], dtype=float)
                require(trace.shape == (50000,),
                        f"{path}: unexpected partition trace shape {trace.shape}")
                require(np.all(np.isfinite(trace)),
                        f"{path}: non-finite partition trace")
                metadata = {
                    name: np.asarray(z[name]).item()
                    for name in ("n_coord", "branching", "depth",
                                 "backup", "term_conc", "n_samples", "burn_in")
                }
                chain_traces[key] = (trace, metadata)
        require(set(chain_traces) == expected_keys,
                f"{chain}: topology key set mismatch")
        traces[chain] = chain_traces

    topology_rhats = {1: [], 2: [], 3: []}
    for key in sorted(expected_keys):
        trace1, meta1 = traces["chain1"][key]
        trace2, meta2 = traces["chain2"][key]
        require(meta1 == meta2,
                f"Paired topology metadata mismatch for {key}")
        rhat, bulk, folded = rank_normalized_split_rhat(
            np.stack([trace1, trace2])
        )
        require(np.isfinite(rhat),
                f"Non-finite R-hat for branching/topology {key}")
        topology_rhats[key[0]].append((rhat, bulk, folded))

    print("MCMC CHAIN-PROTOCOL AND R-HAT AUDIT")
    print("Shared topology-generation seed:", int(cfg1["seed"]))
    print("Independent MCMC seed bases:",
          EXPECTED_SEEDS["chain1"], EXPECTED_SEEDS["chain2"])
    print("Run settings: burn-in=10000; retained draws=50000")
    print("Trace files checked: 180")
    print()
    print("Branching | Median max-Rhat | P90 max-Rhat | Maximum | Count > 1.01")
    for branching in (1, 2, 3):
        vals = np.asarray([row[0] for row in topology_rhats[branching]])
        observed = (
            float(np.median(vals)),
            float(np.quantile(vals, 0.90)),
            float(np.max(vals)),
            int(np.sum(vals > 1.01)),
        )
        expected = EXPECTED_RHAT[branching]
        rounded = tuple(round(x, 5) for x in observed[:3]) + (observed[3],)
        require(rounded == expected,
                f"V29 R-hat table mismatch for branching {branching}: "
                f"observed {rounded}, expected {expected}")
        print(f"{branching:9d} | {observed[0]:14.5f} | "
              f"{observed[1]:12.5f} | {observed[2]:7.5f} | {observed[3]:13d}")

    print()
    print("PASS: paired run metadata and all V29 R-hat summaries match.")
    print("Interpretation: R-hat diagnoses the monitored partition trace; "
          "it is not a proof of full-MEC convergence.")


if __name__ == "__main__":
    main()
