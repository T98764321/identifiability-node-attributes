
import itertools
import runpy
from collections import Counter

import numpy as np

from uavrec.graph.direction_support import pair_direction_support_dp


# ============================================================
# Step 0: Run the existing exact MEC/PEO baseline
# ============================================================

print("=" * 72)
print("Loading the existing exact MEC/PEO baseline...")
print("=" * 72)

base = runpy.run_path("verify_all_peo_global_extensions.py")

N = base["N"]
mec_classes = base["mec_classes"]
mec_to_cpdag = base["mec_to_cpdag"]
get_chain_components = base["get_chain_components"]
component_edges = base["component_edges"]


# ============================================================
# Step 2: Role systems A and B
# ============================================================

COORD, RELAY, TERM = 0, 1, 2


def role_A(indeg, outdeg):
    # Preserve the original condition order.
    if indeg == 0 and outdeg >= 1:
        return COORD
    elif outdeg == 0 and indeg >= 1:
        return TERM
    elif indeg >= 2:
        return TERM
    return RELAY


def role_B(indeg, outdeg):
    if indeg == 0 and outdeg >= 1:
        return COORD
    elif outdeg == 0 and indeg >= 1:
        return TERM
    return RELAY


def role_from_x(system, a, b, k, x):
    indeg = a + k - x
    outdeg = b + x

    if system == "A":
        return role_A(indeg, outdeg)
    if system == "B":
        return role_B(indeg, outdeg)

    raise ValueError(system)


# ============================================================
# Step 3: Audit all MECs
# ============================================================

mec_count = 0

component_count = 0
component_dp_calls = 0

pair_count = 0
same_component_pairs = 0
cross_component_pairs = 0

direction_support_failures = 0
role_A_failures = 0
role_B_failures = 0

cross_component_factorization_failures = 0

max_local_support_size = 0
max_pair_support_size = 0

failure_examples = []

support_size_distribution = Counter()
component_size_distribution = Counter()


for signature, dags in mec_classes.items():
    mec_count += 1

    directed_edges, undirected_edges = mec_to_cpdag[signature]

    components = get_chain_components(undirected_edges)
    component_count += len(components)

    component_of = {}
    component_neighbors = {}

    for ci, comp in enumerate(components):
        component_size_distribution[len(comp)] += 1

        for v in comp:
            component_of[v] = ci

        component_neighbors[ci] = {
            v: set() for v in comp
        }

        for u, v in component_edges(comp, undirected_edges):
            component_neighbors[ci][u].add(v)
            component_neighbors[ci][v].add(u)

    # CPDAG degree information.
    a = [0] * N
    b = [0] * N
    k = [0] * N

    for u, v in directed_edges:
        b[u] += 1
        a[v] += 1

    for u, v in undirected_edges:
        k[u] += 1
        k[v] += 1

    # Compute exact local DP supports.
    local_single = {}
    local_pair = {}

    for ci, comp in enumerate(components):
        edges = component_edges(comp, undirected_edges)

        for v in comp:
            result = pair_direction_support_dp(
                comp, edges, (v,)
            )
            local_single[v] = {
                item[0] for item in result
            }
            component_dp_calls += 1

        for u, v in itertools.combinations(comp, 2):
            result = pair_direction_support_dp(
                comp, edges, (u, v)
            )
            local_pair[(u, v)] = result
            component_dp_calls += 1

            max_pair_support_size = max(
                max_pair_support_size, len(result)
            )

    # Isolated nodes have x_v = 0.
    for v in range(N):
        if v not in component_of:
            local_single[v] = {0}

    # Exact direction-count vectors from all MEC DAGs.
    exact_vectors = []

    for adj in dags:
        x = [0] * N

        for u, v in undirected_edges:
            if adj[u, v]:
                x[u] += 1
            else:
                x[v] += 1

        exact_vectors.append(tuple(x))

    # Check every node pair.
    for u, v in itertools.combinations(range(N), 2):
        pair_count += 1

        if (
            u in component_of
            and v in component_of
            and component_of[u] == component_of[v]
        ):
            same_component_pairs += 1
            predicted_support = local_pair[(u, v)]

        else:
            cross_component_pairs += 1

            predicted_support = {
                (xu, xv)
                for xu in local_single[u]
                for xv in local_single[v]
            }

        exact_support = {
            (x[u], x[v]) for x in exact_vectors
        }

        support_size_distribution[
            len(exact_support)
        ] += 1

        max_local_support_size = max(
            max_local_support_size,
            len(local_single[u]),
            len(local_single[v])
        )

        if predicted_support != exact_support:
            direction_support_failures += 1

            if len(failure_examples) < 5:
                failure_examples.append({
                    "type": "direction_support",
                    "mec": mec_count,
                    "pair": (u, v),
                    "predicted": sorted(predicted_support),
                    "exact": sorted(exact_support),
                })

        # Check the cross-component Cartesian-product claim.
        if (
            not (
                u in component_of
                and v in component_of
                and component_of[u] == component_of[v]
            )
            and predicted_support != exact_support
        ):
            cross_component_factorization_failures += 1

        # Exact role-equality outcomes from MEC DAGs.
        exact_Q_A = set()
        exact_Q_B = set()

        for adj in dags:
            indeg = adj.sum(axis=0)
            outdeg = adj.sum(axis=1)

            ru_A = role_A(int(indeg[u]), int(outdeg[u]))
            rv_A = role_A(int(indeg[v]), int(outdeg[v]))

            ru_B = role_B(int(indeg[u]), int(outdeg[u]))
            rv_B = role_B(int(indeg[v]), int(outdeg[v]))

            exact_Q_A.add(ru_A == rv_A)
            exact_Q_B.add(ru_B == rv_B)

        # Predicted role-equality outcomes from DP support.
        predicted_Q_A = set()
        predicted_Q_B = set()

        for xu, xv in predicted_support:
            ru_A = role_from_x("A", a[u], b[u], k[u], xu)
            rv_A = role_from_x("A", a[v], b[v], k[v], xv)

            ru_B = role_from_x("B", a[u], b[u], k[u], xu)
            rv_B = role_from_x("B", a[v], b[v], k[v], xv)

            predicted_Q_A.add(ru_A == rv_A)
            predicted_Q_B.add(ru_B == rv_B)

        if predicted_Q_A != exact_Q_A:
            role_A_failures += 1

            if len(failure_examples) < 5:
                failure_examples.append({
                    "type": "role_A",
                    "mec": mec_count,
                    "pair": (u, v),
                    "predicted": predicted_Q_A,
                    "exact": exact_Q_A,
                })

        if predicted_Q_B != exact_Q_B:
            role_B_failures += 1

            if len(failure_examples) < 5:
                failure_examples.append({
                    "type": "role_B",
                    "mec": mec_count,
                    "pair": (u, v),
                    "predicted": predicted_Q_B,
                    "exact": exact_Q_B,
                })

    if mec_count % 1000 == 0:
        print(
            f"Audited MECs: {mec_count}, "
            f"DP calls: {component_dp_calls}, "
            f"pairs: {pair_count}"
        )


# ============================================================
# Step 4: Report
# ============================================================

print("\n" + "=" * 72)
print("PAIR DIRECTION SUPPORT DP AUDIT")
print("=" * 72)

print("MECs audited:", mec_count)
print("Nontrivial chain components:", component_count)
print("DP calls:", component_dp_calls)

print("Total node pairs:", pair_count)
print("Same-component pairs:", same_component_pairs)
print("Cross-component pairs:", cross_component_pairs)

print("\nDirection support failures:",
      direction_support_failures)

print("Cross-component factorization failures:",
      cross_component_factorization_failures)

print("Original role system A failures:",
      role_A_failures)

print("Pure-sink role system B failures:",
      role_B_failures)

print("\nMaximum single-node support size:",
      max_local_support_size)

print("Maximum pair support size:",
      max_pair_support_size)

print("\nPair direction-support size distribution:")
for size in sorted(support_size_distribution):
    print(
        f"  support size {size}: "
        f"{support_size_distribution[size]}"
    )

print("\nChain component size distribution:")
for size in sorted(component_size_distribution):
    print(
        f"  component size {size}: "
        f"{component_size_distribution[size]}"
    )

if failure_examples:
    print("\nFailure examples:")
    for item in failure_examples:
        print(item)

passed = (
    mec_count == 8782
    and pair_count == 8782 * 10
    and direction_support_failures == 0
    and cross_component_factorization_failures == 0
    and role_A_failures == 0
    and role_B_failures == 0
)

print("\n" + "=" * 72)
if passed:
    print("PASS: Pair direction-support DP matches exact MEC enumeration.")
    print("PASS: Cross-component Cartesian products are exact.")
    print("PASS: Original role system A is reproduced.")
    print("PASS: Pure-sink role system B is reproduced.")
else:
    print("FAIL: At least one audit condition was not satisfied.")
print("=" * 72)

assert passed
