"""Exact identifiability under Markov equivalence.

Stage 1:
    Normalize and validate a CPDAG representation.
    Extract undirected chain components.
    Compute fixed directed degrees and undirected degrees.
    Verify acyclicity of the directed part and chordality of
    every undirected chain component.

The module deliberately does not yet implement attribute support
or unlabeled partition identifiability.
"""

from collections import deque
from itertools import combinations


def _normalize_edges(edges, n, name, directed=False):
    """Validate and normalize an edge list."""
    result = []
    seen = set()

    for edge in edges:
        if len(edge) != 2:
            raise ValueError(f"{name}: every edge must have two endpoints")

        u, v = edge
        if not isinstance(u, int) or not isinstance(v, int):
            raise TypeError(f"{name}: node IDs must be integers")
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"{name}: edge endpoint outside 0,...,{n-1}")
        if u == v:
            raise ValueError(f"{name}: self-loops are not allowed")

        if not directed and u > v:
            u, v = v, u

        key = (u, v)
        if key in seen:
            raise ValueError(f"{name}: duplicate edge {key}")
        seen.add(key)
        result.append(key)

    return sorted(result)


def _has_directed_cycle(n, directed_edges):
    """Return True iff the directed graph contains a directed cycle."""
    children = [[] for _ in range(n)]
    indegree = [0] * n

    for u, v in directed_edges:
        children[u].append(v)
        indegree[v] += 1

    queue = deque(v for v in range(n) if indegree[v] == 0)
    visited = 0

    while queue:
        u = queue.popleft()
        visited += 1
        for v in children[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                queue.append(v)

    return visited != n




def _applicable_meek_rule(n, directed_edges, undirected_edges):
    """Return an applicable Meek rule R1-R4, or None.

    This is a necessary structural check for Meek closure.
    It is not a complete validator for arbitrary CPDAG inputs.
    """
    D = set(directed_edges)
    U = set(undirected_edges)

    skeleton = set()
    for u, v in D:
        skeleton.add((min(u, v), max(u, v)))
    for u, v in U:
        skeleton.add((min(u, v), max(u, v)))

    def adjacent(u, v):
        return (min(u, v), max(u, v)) in skeleton

    def undirected(u, v):
        return (min(u, v), max(u, v)) in U

    # R1:
    # w -> u - v and w is not adjacent to v.
    for w, u in D:
        for a, b in U:
            if a == u:
                v = b
            elif b == u:
                v = a
            else:
                continue

            if not adjacent(w, v):
                return "R1"

    # Check both orientations of every undirected edge.
    for a, b in U:
        for u, v in ((a, b), (b, a)):

            # R2:
            # u -> w -> v.
            for w in range(n):
                if (
                    w != u
                    and w != v
                    and (u, w) in D
                    and (w, v) in D
                ):
                    return "R2"

            # R3:
            # u-c and u-d undirected;
            # c -> v and d -> v;
            # c and d nonadjacent.
            candidates = [
                c for c in range(n)
                if c != u
                and c != v
                and undirected(u, c)
                and (c, v) in D
            ]

            for i, c in enumerate(candidates):
                for d in candidates[i + 1:]:
                    if not adjacent(c, d):
                        return "R3"

            # R4:
            # u-c undirected;
            # c and v nonadjacent;
            # c -> d -> v.
            for c in range(n):
                if c == u or c == v:
                    continue
                if not undirected(u, c):
                    continue
                if adjacent(c, v):
                    continue

                for d in range(n):
                    if (
                        d != c
                        and d != v
                        and (c, d) in D
                        and (d, v) in D
                    ):
                        return "R4"

    return None


def _connected_components(n, undirected_edges):
    """Connected components of the undirected graph, including isolates."""
    neighbors = [set() for _ in range(n)]

    for u, v in undirected_edges:
        neighbors[u].add(v)
        neighbors[v].add(u)

    components = []
    visited = set()

    for start in range(n):
        if start in visited:
            continue

        queue = deque([start])
        visited.add(start)
        component = []

        while queue:
            u = queue.popleft()
            component.append(u)

            for v in sorted(neighbors[u]):
                if v not in visited:
                    visited.add(v)
                    queue.append(v)

        components.append(tuple(sorted(component)))

    return components, neighbors


def _is_chordal_component(component, neighbors):
    """Test chordality by repeated simplicial-vertex elimination.

    A graph is chordal iff every nonempty induced subgraph has a
    simplicial vertex. This implementation is intended for validation;
    the formal direction-support DP remains in direction_support.py.
    """
    remaining = set(component)

    while remaining:
        simplicial = None

        for v in sorted(remaining):
            later = neighbors[v] & remaining
            if all(
                b in neighbors[a]
                for a, b in combinations(sorted(later), 2)
            ):
                simplicial = v
                break

        if simplicial is None:
            return False

        remaining.remove(simplicial)

    return True


def preprocess_cpdag(n, directed_edges, undirected_edges):
    """Normalize and validate a CPDAG and compute its structural summary.

    Parameters
    ----------
    n : int
        Number of nodes, labeled 0,...,n-1.
    directed_edges : iterable[(int, int)]
        Compelled arrows u -> v.
    undirected_edges : iterable[(int, int)]
        Undirected edges u - v. Endpoint order is ignored.

    Returns
    -------
    dict
        Normalized edges, chain components, node degrees, and
        component-level chordality information.
    """
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a nonnegative integer")

    directed = _normalize_edges(
        directed_edges, n, "directed_edges", directed=True
    )
    undirected = _normalize_edges(
        undirected_edges, n, "undirected_edges", directed=False
    )

    directed_set = set(directed)
    undirected_set = set(undirected)

    for u, v in undirected:
        if (u, v) in directed_set or (v, u) in directed_set:
            raise ValueError(
                f"edge {u}-{v} is represented as both directed and undirected"
            )

    if _has_directed_cycle(n, directed):
        raise ValueError("directed part of CPDAG contains a directed cycle")

    components, undirected_neighbors = _connected_components(n, undirected)

    # Necessary Meek-closure check.
    applicable_rule = _applicable_meek_rule(
        n, directed, undirected
    )

    if applicable_rule is not None:
        raise ValueError(
            "Input PDAG is not Meek-closed: "
            f"rule {applicable_rule} can orient an undirected edge."
        )

    # A directed edge cannot connect two vertices inside the same
    # undirected chain component.
    component_of_check = {}

    for cid, component in enumerate(components):
        for v in component:
            component_of_check[v] = cid

    quotient_edges = set()

    for u, v in directed:
        cu = component_of_check[u]
        cv = component_of_check[v]

        if cu == cv:
            raise ValueError(
                "Directed edge lies inside an undirected "
                "chain component."
            )

        quotient_edges.add((cu, cv))

    # The directed quotient graph of chain components must be acyclic.
    if _has_directed_cycle(
        len(components), sorted(quotient_edges)
    ):
        raise ValueError(
            "The directed quotient graph of chain components "
            "contains a directed cycle."
        )

    a = [0] * n
    b = [0] * n
    k = [0] * n

    for u, v in directed:
        b[u] += 1
        a[v] += 1

    for u, v in undirected:
        k[u] += 1
        k[v] += 1

    component_of = {}
    component_info = []

    for component_id, component in enumerate(components):
        for v in component:
            component_of[v] = component_id

        chordal = _is_chordal_component(
            component, undirected_neighbors
        )

        component_info.append({
            "component_id": component_id,
            "nodes": component,
            "size": len(component),
            "edge_count": sum(
                1 for u, v in undirected
                if u in component and v in component
            ),
            "is_chordal": chordal,
        })

    non_chordal = [
        item["nodes"]
        for item in component_info
        if not item["is_chordal"]
    ]

    return {
        "n": n,
        "directed_edges": tuple(directed),
        "undirected_edges": tuple(undirected),
        "chain_components": tuple(components),
        "component_of": component_of,
        "component_info": tuple(component_info),
        "a": tuple(a),
        "b": tuple(b),
        "k": tuple(k),
        "is_directed_acyclic": True,
        "all_components_chordal": not non_chordal,
        "non_chordal_components": tuple(non_chordal),
    }
