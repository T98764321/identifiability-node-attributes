import itertools
import numpy as np

from collections import defaultdict, Counter

from uavrec.graph.cpdag import _to_cpdag_meek


N = 5
PAIRS = list(itertools.combinations(range(N), 2))


# ============================================================
# Basic DAG operations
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


def normalize_cpdag(directed, undirected):
    d = tuple(sorted(
        (int(u), int(v)) for u, v in directed
    ))

    e = tuple(sorted(
        (min(int(u), int(v)), max(int(u), int(v)))
        for u, v in undirected
    ))

    return d, e


def cpdag_key(adj):
    return normalize_cpdag(*_to_cpdag_meek(adj))


def dag_key(adj):
    return tuple(
        (u, v)
        for u in range(N)
        for v in range(N)
        if adj[u, v]
    )


# ============================================================
# Undirected chain components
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
# Extract local orientations from a DAG
# ============================================================

def local_pattern(adj, edges):
    """
    For every undirected skeleton edge (u,v), record
    its actual orientation in the DAG.
    """
    pattern = []

    for u, v in edges:
        if adj[u, v]:
            pattern.append((u, v))
        elif adj[v, u]:
            pattern.append((v, u))
        else:
            raise RuntimeError(
                f"Missing orientation for edge {(u, v)}"
            )

    return tuple(pattern)


# ============================================================
# Construct a global DAG from independent local patterns
# ============================================================

def combine_patterns(n, directed_edges, components,
                     edge_lists, patterns):
    adj = np.zeros((n, n), dtype=np.int8)

    # Compelled directed edges
    for u, v in directed_edges:
        adj[u, v] = 1

    # Independently selected component orientations
    for pattern in patterns:
        for u, v in pattern:
            if adj[u, v] or adj[v, u]:
                raise RuntimeError(
                    f"Duplicate or conflicting edge {(u, v)}"
                )
            adj[u, v] = 1

    return adj


# ============================================================
# Clique number
# ============================================================

def clique_number(nodes, edges):
    """
    Exact brute-force clique number.
    Only used for N=5.
    """
    nodes = tuple(nodes)

    if not nodes:
        return 0

    edge_set = {
        (min(u, v), max(u, v))
        for u, v in edges
    }

    best = 0

    for r in range(1, len(nodes) + 1):
        for subset in itertools.combinations(nodes, r):
            if all(
                (min(u, v), max(u, v)) in edge_set
                for u, v in itertools.combinations(subset, 2)
            ):
                best = max(best, r)

    return best


# ============================================================
# Step 1: Enumerate all DAGs and group by exact MEC signature
# ============================================================

print("Step 1: generating all DAGs...")

mec_classes = defaultdict(list)
cpdag_to_mec = {}
mec_to_cpdag = {}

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

    if key in cpdag_to_mec:
        if cpdag_to_mec[key] != signature:
            raise RuntimeError(
                "One CPDAG key maps to multiple MEC signatures"
            )
    else:
        cpdag_to_mec[key] = signature

    if signature in mec_to_cpdag:
        if mec_to_cpdag[signature] != key:
            raise RuntimeError(
                "One MEC signature maps to multiple CPDAG keys"
            )
    else:
        mec_to_cpdag[signature] = key


print("Total DAGs:", total_dags)
print("Exact MEC classes:", len(mec_classes))
print("Unique CPDAGs:", len(cpdag_to_mec))

assert total_dags == 29281
assert len(mec_classes) == len(cpdag_to_mec)
assert len(mec_classes) == len(mec_to_cpdag)


# ============================================================
# Step 2: For each MEC, extract independent local patterns
# ============================================================

print("\nStep 2: extracting chain-component orientations...")

total_nontrivial_components = 0
multiple_component_cases = 0
intercomponent_directed_cases = 0
multiple_component_with_arcs = 0

max_component_count = 0
max_pattern_product = 0

component_count_distribution = Counter()

global_combination_failures = 0
global_dag_failures = 0
global_signature_failures = 0
global_duplicate_failures = 0

support_failures = 0
support_nodes_checked = 0

total_products_checked = 0
total_products_expected = 0

omega_distribution = Counter()
multi_component_details = []

for class_index, (signature, dags) in enumerate(
    mec_classes.items(), start=1
):
    key = mec_to_cpdag[signature]
    directed_edges, undirected_edges = key

    components = get_chain_components(undirected_edges)

    component_count_distribution[len(components)] += 1
    total_nontrivial_components += len(components)

    max_component_count = max(
        max_component_count, len(components)
    )

    # A directed edge connecting two distinct undirected components
    component_of = {}

    for ci, component in enumerate(components):
        for v in component:
            component_of[v] = ci

    inter_edges = [
        (u, v)
        for u, v in directed_edges
        if (
            u in component_of
            and v in component_of
            and component_of[u] != component_of[v]
        )
    ]

    has_multiple = len(components) >= 2
    has_inter_edges = len(inter_edges) > 0

    if has_multiple:
        multiple_component_cases += 1

    if has_inter_edges:
        intercomponent_directed_cases += 1

    if has_multiple and has_inter_edges:
        multiple_component_with_arcs += 1

    if has_multiple and has_inter_edges:
        multi_component_details.append(
            (class_index, len(components), len(inter_edges))
        )

    # Edge list for every nontrivial component
    edge_lists = [
        component_edges(component, undirected_edges)
        for component in components
    ]

    # Collect every local orientation that appears in an actual MEC DAG
    pattern_sets = [
        set() for _ in components
    ]

    for adj in dags:
        for ci, edges in enumerate(edge_lists):
            pattern_sets[ci].add(local_pattern(adj, edges))

    pattern_lists = [
        sorted(pattern_set)
        for pattern_set in pattern_sets
    ]

    # Number of combinations predicted by independent component choices
    product_size = 1

    for patterns in pattern_lists:
        product_size *= len(patterns)

    max_pattern_product = max(max_pattern_product, product_size)
    total_products_expected += product_size

    # Compare independent combinations against the actual MEC
    actual_dag_keys = {
        dag_key(adj) for adj in dags
    }

    generated_dag_keys = set()

    choices = itertools.product(*pattern_lists)

    for selected_patterns in choices:
        total_products_checked += 1

        try:
            candidate = combine_patterns(
                N,
                directed_edges,
                components,
                edge_lists,
                selected_patterns
            )
        except Exception:
            global_combination_failures += 1
            continue

        if not is_dag(candidate):
            global_dag_failures += 1
            continue

        candidate_signature = mec_signature(candidate)

        if candidate_signature != signature:
            global_signature_failures += 1
            continue

        candidate_key = dag_key(candidate)

        if candidate_key in generated_dag_keys:
            global_duplicate_failures += 1
            continue

        generated_dag_keys.add(candidate_key)

    # All independent combinations should reproduce exactly the MEC
    if generated_dag_keys != actual_dag_keys:
        global_signature_failures += 1

    # ========================================================
    # Step 3: Check exact node-level orientation support
    # ========================================================

    undirected_set = set(undirected_edges)

    for v in range(N):
        neighbors = [
            u for u in range(N)
            if (min(u, v), max(u, v)) in undirected_set
        ]

        h_edges = [
            (u, w)
            for u, w in undirected_edges
            if u in neighbors and w in neighbors
        ]

        omega = clique_number(neighbors, h_edges)
        omega_distribution[omega] += 1

        observed_j = set()

        for adj in dags:
            j = sum(
                int(adj[u, v])
                for u in neighbors
            )
            observed_j.add(j)

        expected_j = set(range(omega + 1))

        support_nodes_checked += 1

        if observed_j != expected_j:
            support_failures += 1

    if class_index % 1000 == 0:
        print(
            f"Processed MECs: {class_index}, "
            f"global combinations: {total_products_checked}"
        )


# ============================================================
# Step 4: Final report
# ============================================================

print("\n========== GLOBAL COMPONENT AUDIT ==========")

print("Total DAGs:", total_dags)
print("Exact MEC classes:", len(mec_classes))

print("MECs with multiple nontrivial components:",
      multiple_component_cases)

print("MECs with directed edges between components:",
      intercomponent_directed_cases)

print("MECs with both multiple components and "
      "intercomponent directed edges:",
      multiple_component_with_arcs)

print("Maximum number of nontrivial components:",
      max_component_count)

print("\nComponent-count distribution:")
for count in sorted(component_count_distribution):
    print(
        f"  {count} components: "
        f"{component_count_distribution[count]} MECs"
    )

print("\n========== INDEPENDENT COMBINATION AUDIT ==========")

print("Expected Cartesian-product combinations:",
      total_products_expected)

print("Actual combinations checked:",
      total_products_checked)

print("Combination construction failures:",
      global_combination_failures)

print("Cyclic combinations:",
      global_dag_failures)

print("MEC signature failures:",
      global_signature_failures)

print("Duplicate generated DAGs:",
      global_duplicate_failures)

print("\n========== ORIENTATION SUPPORT AUDIT ==========")

print("Nodes checked:", support_nodes_checked)
print("Support failures:", support_failures)

print("Omega distribution:")
for omega in sorted(omega_distribution):
    print(
        f"  omega={omega}: "
        f"{omega_distribution[omega]}"
    )

print("\n========== RESULT ==========")

passed = (
    total_dags == 29281
    and len(mec_classes) == 8782
    and global_combination_failures == 0
    and global_dag_failures == 0
    and global_signature_failures == 0
    and global_duplicate_failures == 0
    and support_failures == 0
)

if passed:
    print("PASS: Independent chain-component orientations")
    print("      reproduce every exact MEC extension.")
    print("PASS: Every tested global combination is a valid DAG.")
    print("PASS: All node-level orientation supports are exact.")
else:
    print("FAIL: Further investigation required.")

print("\nLargest component-pattern product:",
      max_pattern_product)

print("Total Cartesian-product combinations:",
      total_products_expected)
