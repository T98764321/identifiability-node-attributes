import itertools
from collections import defaultdict, Counter

import numpy as np

from uavrec.graph.cpdag import to_cpdag
from uavrec.mec.mcmc import sample_equivalent_dags_mcmc
from uavrec.mec.role import derive_roles, partition_mismatch


BURN_IN = 5000
N_SAMPLES = 20000
SEED = 20261125
MAX_TV_DISTANCE = 0.10


def all_dags_n4():
    n = 4
    pairs = list(itertools.combinations(range(n), 2))

    for states in itertools.product((0, 1, 2), repeat=len(pairs)):
        adj = np.zeros((n, n), dtype=np.int8)

        for (u, v), state in zip(pairs, states):
            if state == 1:
                adj[u, v] = 1
            elif state == 2:
                adj[v, u] = 1

        indeg = adj.sum(axis=0)
        frontier = [i for i in range(n) if indeg[i] == 0]
        visited = 0

        while frontier:
            u = frontier.pop()
            visited += 1
            for v in np.where(adj[u] == 1)[0]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    frontier.append(int(v))

        if visited == n:
            yield adj


def cpdag_key(directed, undirected):
    return (
        tuple(sorted(tuple(e) for e in directed)),
        tuple(sorted(tuple(sorted(e)) for e in undirected)),
    )


def dag_key(adj):
    return tuple(map(int, adj.flatten()))


def main():
    rng = np.random.default_rng(SEED)

    classes = defaultdict(dict)

    for adj in all_dags_n4():
        directed, undirected = to_cpdag(adj)
        key = cpdag_key(directed, undirected)
        classes[key][dag_key(adj)] = adj

    print("DAGs:", sum(len(x) for x in classes.values()))
    print("MEC classes:", len(classes))
    print("Burn-in:", BURN_IN)
    print("Samples per MEC:", N_SAMPLES)
    print("Production sampler: uavrec.mec.mcmc.sample_equivalent_dags_mcmc")

    all_tv = []
    exact_gaps = []
    estimated_gaps = []

    for mec_key, dags in classes.items():
        keys = list(dags.keys())
        state_keys = set(keys)
        m = len(keys)

        # Exercise the production sampler, rather than a local copy of
        # the covered-edge-reversal transition.
        current = dags[keys[0]].copy()
        samples = sample_equivalent_dags_mcmc(
            current,
            burn_in=BURN_IN,
            n_samples=N_SAMPLES,
            rng=rng,
        )
        counts = Counter(dag_key(sample) for sample in samples)

        unexpected = set(counts) - state_keys
        if unexpected:
            raise AssertionError(
                "Production MCMC left its starting MEC: "
                f"{len(unexpected)} unexpected DAG states"
            )

        missing = state_keys - set(counts)
        if missing:
            raise AssertionError(
                "Production MCMC failed to visit every n=4 MEC state: "
                f"{len(missing)} of {m} states were not observed"
            )

        # Empirical distribution versus the exact uniform distribution.
        tv = 0.5 * sum(
            abs(counts[k] / N_SAMPLES - 1.0 / m)
            for k in keys
        )
        all_tv.append(tv)

        sampled_dags = [
            (dags[k], counts[k] / N_SAMPLES)
            for k in keys
        ]

        for original in dags.values():
            original_roles = derive_roles(original)

            exact_gap = np.mean([
                partition_mismatch(
                    original_roles, derive_roles(other)
                )
                for other in dags.values()
            ])

            estimated_gap = sum(
                weight * partition_mismatch(
                    original_roles, derive_roles(other)
                )
                for other, weight in sampled_dags
            )

            exact_gaps.append(float(exact_gap))
            estimated_gaps.append(float(estimated_gap))

    errors = np.array(estimated_gaps) - np.array(exact_gaps)
    max_tv = float(np.max(all_tv))

    print("\n--- Production MCMC distribution diagnostics ---")
    print("Mean TV distance:", float(np.mean(all_tv)))
    print("Median TV distance:", float(np.median(all_tv)))
    print("P90 TV distance:", float(np.percentile(all_tv, 90)))
    print("Maximum TV distance:", max_tv)
    print("Required maximum TV distance:", MAX_TV_DISTANCE)

    print("\n--- Gap estimation versus exact uniform result ---")
    print("Exact mean Gap:", float(np.mean(exact_gaps)))
    print("MCMC estimated mean Gap:", float(np.mean(estimated_gaps)))
    print("Mean signed error:", float(np.mean(errors)))
    print("Mean absolute error:", float(np.mean(np.abs(errors))))
    print("RMSE:", float(np.sqrt(np.mean(errors ** 2))))
    print("Maximum absolute error:", float(np.max(np.abs(errors))))

    if max_tv > MAX_TV_DISTANCE:
        raise AssertionError(
            f"Production MCMC uniformity check failed: max TV "
            f"{max_tv:.6f} exceeds {MAX_TV_DISTANCE:.6f}"
        )

    print("\nPASS: production MCMC stayed within each MEC and met "
          "the n=4 uniformity tolerance.")


if __name__ == "__main__":
    main()
