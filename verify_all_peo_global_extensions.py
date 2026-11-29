import itertools
import numpy as np

from collections import defaultdict, Counter

from uavrec.graph.cpdag import _to_cpdag_meek


N = 5
PAIRS = list(itertools.combinations(range(N), 2))


# ============================================================
# DAG and MEC utilities
# ============================================================

def is_dag(adj):
    indeg = adj.sum(axis=0).astype(int)
    queue = [i for i in range(N) if indeg[i] == 0]
    visited = 0

    while queue:
        u = queue.pop()
        visited += 1

        for v in np.where(adj[u] > 0)[0]:
            v = int(v)
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    return visited == N


def skeleton_key(adj):
    return tuple(
        (u, v)
        for u, v in PAIRS
        if adj[u, v] or adj[v, u]
    )


def collider_key(adj):
    skel = (adj + adj.T) > 0
    result = []

    for v in range(N):
        parents = np.where(adj[:, v] > 0)[0]

        for i in range(len(parents)):
            for j in range(i + 1, len(parents)):
                u = int(parents[i])
                w = int(parents[j])

                if not skel[u, w]:
                    result.append((min(u, w), v, max(u, w)))

    return tuple(sorted(result))


def mec_signature(adj):
    return skeleton_key(adj), collider_key(adj)


def dag_key(adj):
    return tuple(
        (u, v)
        for u in range(N)
        for v in range(N)
        if adj[u, v]
    )


def cpdag_key(adj):
    directed, undirected = _to_cpdag_meek(adj)

    d = tuple(sorted(
        (int(u), int(v)) for u, v in directed
    ))

    e = tuple(sorted(
        (min(int(u), int(v)), max(int(u), int(v)))
        for u, v in undirected
    ))

    return d, e


# ============================================================
# Chain components
# ============================================================

def get_chain_components(undirected_edges):
    graph = {v: set() for v in range(N)}

    for u, v in undirected_edges:
        graph[u].add(v)
        graph[v].add(u)

    visited = set()
    components = []

    for start in range(N):
        if start in visited or not graph[start]:
            continue

        stack = [start]
        visited.add(start)
        component = []

        while stack:
            u = stack.pop()
            component.append(u)

            for v in graph[u]:
                if v not in visited:
                    visited.add(v)
                    stack.append(v)

        components.append(tuple(sorted(component)))

    return components


def component_edges(component, undirected_edges):
    nodes = set(component)
    return tuple(
        (u, v)
        for u, v in undirected_edges
        if u in nodes and v in nodes
    )


# ============================================================
# Enumerate all PEOs and all distinct perfect orientations
# ============================================================

def is_peo(order, component_edges):
    """
    A permutation is a PEO iff, for each vertex,
    its neighbors appearing later in the ordering
    form a clique.
    """
    position = {
        vertex: i for i, vertex in enumerate(order)
    }

    adjacency = {v: set() for v in order}

    for u, v in component_edges:
        adjacency[u].add(v)
        adjacency[v].add(u)

    for v in order:
        later_neighbors = [
            u for u in adjacency[v]
            if position[u] > position[v]
        ]

        for u, w in itertools.combinations(later_neighbors, 2):
            if w not in adjacency[u]:
                return False

    return True


def orientation_from_peo(order, component_edges):
    """
    Orient every edge from the later PEO vertex
    toward the earlier PEO vertex.
    """
    position = {
        vertex: i for i, vertex in enumerate(order)
    }

    oriented = []

    for u, v in component_edges:
        if position[u] > position[v]:
            oriented.append((u, v))
        else:
            oriented.append((v, u))

    return tuple(sorted(oriented))


def enumerate_all_peo_orientations(component, edges):
    """
    Enumerate all PEO permutations and deduplicate
    their induced perfect orientations.
    """
    peo_count = 0
    orientations = set()

    for order in itertools.permutations(component):
        if not is_peo(order, edges):
            continue

        peo_count += 1
        orientations.add(
            orientation_from_peo(order, edges)
        )

    return peo_count, orientations


# ============================================================
# Combine local orientations with compelled edges
# ============================================================

def combine_orientations(directed_edges, selected_patterns):
    adj = np.zeros((N, N), dtype=np.int8)

    for u, v in directed_edges:
        if adj[u, v] or adj[v, u]:
            raise RuntimeError(
                f"Conflicting compelled edge {(u, v)}"
            )
        adj[u, v] = 1

    for pattern in selected_patterns:
        for u, v in pattern:
            if adj[u, v] or adj[v, u]:
                raise RuntimeError(
                    f"Duplicate/conflicting edge {(u, v)}"
                )
            adj[u, v] = 1

    return adj


# ============================================================
# Step 1: Exact DAG and MEC enumeration
# ============================================================

print("Step 1: generating all DAGs and exact MECs...")

mec_classes = defaultdict(list)
mec_to_cpdag = {}
cpdag_to_mec = {}

total_dags = 0

for states in itertools.product(range(3), repeat=len(PAIRS)):
    adj = np.zeros((N, N), dtype=np.int8)

    for (u, v), state in zip(PAIRS, states):
        if state == 1:
            adj[u, v] = 1
        elif state == 2:
            adj[v, u] = 1

    if not is_dag(adj):
        continue

    total_dags += 1

    signature = mec_signature(adj)
    key = cpdag_key(adj)

    mec_classes[signature].append(adj.copy())

    if signature in mec_to_cpdag and mec_to_cpdag[signature] != key:
        raise RuntimeError("One MEC maps to multiple CPDAGs")

    if key in cpdag_to_mec and cpdag_to_mec[key] != signature:
        raise RuntimeError("One CPDAG maps to multiple MECs")

    mec_to_cpdag[signature] = key
    cpdag_to_mec[key] = signature


print("Total DAGs:", total_dags)
print("Exact MEC classes:", len(mec_classes))
print("Unique CPDAGs:", len(cpdag_to_mec))

assert total_dags == 29281
assert len(mec_classes) == 8782
assert len(cpdag_to_mec) == 8782


# ============================================================
# Step 2: Enumerate all PEO orientations for every component
# ============================================================

print("\nStep 2: enumerating all component PEO orientations...")

mec_count = 0
component_count = 0
components_with_multiple_peos = 0

local_peo_mismatch_count = 0
local_missing_from_peo = 0
local_extra_from_peo = 0

peo_permutation_total = 0
distinct_orientation_total = 0

multiple_component_mecs = 0
multiple_component_with_arrows = 0

# Global combination checks
total_global_products = 0
global_construction_failures = 0
global_cycle_failures = 0
global_signature_failures = 0
global_duplicate_failures = 0
global_set_mismatches = 0

max_product_size = 0
component_count_distribution = Counter()

first_local_mismatch = None
first_global_mismatch = None

for signature, dags in mec_classes.items():
    mec_count += 1

    directed_edges, undirected_edges = mec_to_cpdag[signature]
    components = get_chain_components(undirected_edges)

    component_count_distribution[len(components)] += 1
    component_count += len(components)

    if len(components) >= 2:
        multiple_component_mecs += 1

    # Count compelled arrows between nontrivial components.
    component_of = {}
    for ci, comp in enumerate(components):
        for v in comp:
            component_of[v] = ci

    intercomponent_arrows = [
        (u, v)
        for u, v in directed_edges
        if (
            u in component_of
            and v in component_of
            and component_of[u] != component_of[v]
        )
    ]

    if len(components) >= 2 and intercomponent_arrows:
        multiple_component_with_arrows += 1

    edge_lists = [
        component_edges(comp, undirected_edges)
        for comp in components
    ]

    peo_orientation_lists = []

    # Exact local orientation sets observed in MEC extensions.
    exact_local_sets = [
        set() for _ in components
    ]

    for adj in dags:
        for ci, edges in enumerate(edge_lists):
            pattern = tuple(sorted(
                (u, v) if adj[u, v] else (v, u)
                for u, v in edges
            ))
            exact_local_sets[ci].add(pattern)

    # Enumerate all PEOs independently.
    for ci, (comp, edges) in enumerate(
        zip(components, edge_lists)
    ):
        peo_count, peo_orientations = (
            enumerate_all_peo_orientations(comp, edges)
        )

        peo_permutation_total += peo_count
        distinct_orientation_total += len(peo_orientations)

        if peo_count > 1:
            components_with_multiple_peos += 1

        if peo_orientations != exact_local_sets[ci]:
            local_peo_mismatch_count += 1

            missing = exact_local_sets[ci] - peo_orientations
            extra = peo_orientations - exact_local_sets[ci]

            local_missing_from_peo += len(missing)
            local_extra_from_peo += len(extra)

            if first_local_mismatch is None:
                first_local_mismatch = {
                    "component": comp,
                    "edges": edges,
                    "peo_count": peo_count,
                    "peo_orientation_count": len(peo_orientations),
                    "exact_orientation_count": len(exact_local_sets[ci]),
                    "missing": list(missing)[:3],
                    "extra": list(extra)[:3],
                }

        peo_orientation_lists.append(
            sorted(peo_orientations)
        )

    # ========================================================
    # Step 3: Cartesian product of ALL PEO orientations
    # ========================================================

    product_size = 1
    for patterns in peo_orientation_lists:
        product_size *= len(patterns)

    max_product_size = max(max_product_size, product_size)

    actual_dag_keys = {
        dag_key(adj) for adj in dags
    }

    generated_dag_keys = set()

    for selected_patterns in itertools.product(
        *peo_orientation_lists
    ):
        total_global_products += 1

        try:
            candidate = combine_orientations(
                directed_edges,
                selected_patterns
            )
        except Exception:
            global_construction_failures += 1
            continue

        if not is_dag(candidate):
            global_cycle_failures += 1
            continue

        if mec_signature(candidate) != signature:
            global_signature_failures += 1
            continue

        candidate_key = dag_key(candidate)

        if candidate_key in generated_dag_keys:
            global_duplicate_failures += 1
            continue

        generated_dag_keys.add(candidate_key)

    if generated_dag_keys != actual_dag_keys:
        global_set_mismatches += 1

        if first_global_mismatch is None:
            first_global_mismatch = {
                "actual_count": len(actual_dag_keys),
                "generated_count": len(generated_dag_keys),
                "missing_count": len(actual_dag_keys - generated_dag_keys),
                "extra_count": len(generated_dag_keys - actual_dag_keys),
            }

    if mec_count % 1000 == 0:
        print(
            f"Processed MECs: {mec_count}, "
            f"PEO products checked: {total_global_products}"
        )


# ============================================================
# Step 4: Report
# ============================================================

print("\n========== LOCAL PEO AUDIT ==========")

print("MECs processed:", mec_count)
print("Nontrivial chain components:", component_count)
print("Components with multiple PEOs:",
      components_with_multiple_peos)

print("Total PEO permutations:", peo_permutation_total)
print("Total distinct local perfect orientations:",
      distinct_orientation_total)

print("Local PEO/MEC set mismatches:",
      local_peo_mismatch_count)

print("MEC orientations missing from PEO enumeration:",
      local_missing_from_peo)

print("Extra PEO orientations not found in MEC:",
      local_extra_from_peo)

if first_local_mismatch is not None:
    print("First local mismatch:", first_local_mismatch)


print("\n========== GLOBAL PEO PRODUCT AUDIT ==========")

print("MECs with multiple nontrivial components:",
      multiple_component_mecs)

print("MECs with multiple components and "
      "compelled arrows between them:",
      multiple_component_with_arrows)

print("Total Cartesian-product combinations:",
      total_global_products)

print("Maximum product size for one MEC:",
      max_product_size)

print("Combination construction failures:",
      global_construction_failures)

print("Cyclic combinations:",
      global_cycle_failures)

print("MEC signature failures:",
      global_signature_failures)

print("Duplicate generated DAGs:",
      global_duplicate_failures)

print("Generated-set mismatches:",
      global_set_mismatches)

if first_global_mismatch is not None:
    print("First global mismatch:", first_global_mismatch)


print("\n========== COMPONENT DISTRIBUTION ==========")

for count in sorted(component_count_distribution):
    print(
        f"{count} nontrivial components: "
        f"{component_count_distribution[count]} MECs"
    )


print("\n========== FINAL RESULT ==========")

passed = (
    total_dags == 29281
    and mec_count == 8782
    and local_peo_mismatch_count == 0
    and local_missing_from_peo == 0
    and local_extra_from_peo == 0
    and global_construction_failures == 0
    and global_cycle_failures == 0
    and global_signature_failures == 0
    and global_duplicate_failures == 0
    and global_set_mismatches == 0
)

if passed:
    print("PASS: Every component PEO orientation occurs in its exact MEC.")
    print("PASS: Every exact MEC local orientation is generated by a PEO.")
    print("PASS: All PEO orientations combine independently.")
    print("PASS: Cartesian products reproduce every exact MEC extension.")
else:
    print("FAIL: Further investigation required.")
