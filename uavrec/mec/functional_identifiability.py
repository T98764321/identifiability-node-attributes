"""Exact functional-attribute and unlabeled-partition identifiability under MEC."""

from itertools import product

from uavrec.graph.direction_support import (
    pair_direction_support_dp,
    single_direction_support_dp,
)
from uavrec.mec.identifiability import preprocess_cpdag


def _attribute(f, a, b, k, x):
    """Evaluate f(d_in, d_out) for a supported orientation count x."""
    return f(a + k - x, b + x)


def _unique(values):
    """Return distinct values without requiring hashable attribute labels."""
    result = []
    for value in values:
        if not any(value == old for old in result):
            result.append(value)
    return result


def analyze_functional_identifiability(
    n, directed_edges, undirected_edges, f
):
    """
    Exact identifiability analysis for one arbitrary node-attribute function.

    Parameters
    ----------
    n : int
        Number of nodes, labeled 0,...,n-1.
    directed_edges : iterable[(int, int)]
        Compelled directed edges in the CPDAG.
    undirected_edges : iterable[(int, int)]
        Undirected edges in the CPDAG.
    f : callable
        Node attribute function f(indegree, outdegree).

    Returns
    -------
    dict
        Exact node-attribute supports, pairwise joint supports,
        and unlabeled-partition identifiability.
    """
    cp = preprocess_cpdag(n, directed_edges, undirected_edges)

    if not cp["is_directed_acyclic"]:
        raise ValueError("The directed part of the CPDAG is cyclic.")
    if not cp["all_components_chordal"]:
        raise ValueError("A chain component is not chordal.")

    nodes = list(range(n))
    components = [list(c) for c in cp["chain_components"]]

    # Map every node to its undirected chain component.
    component_of = {}
    for cid, component in enumerate(components):
        for v in component:
            component_of[v] = cid

    if set(component_of) != set(nodes):
        raise RuntimeError("Chain components do not cover all nodes.")

    undirected_edges = list(cp["undirected_edges"])

    component_edges = {
        cid: [
            (u, v)
            for u, v in undirected_edges
            if component_of[u] == cid
        ]
        for cid in range(len(components))
    }

    a, b, k = cp["a"], cp["b"], cp["k"]

    # Exact single-node direction supports.
    x_support = {}
    attribute_support = {}
    for v in nodes:
        cid = component_of[v]
        xs = single_direction_support_dp(
            components[cid], component_edges[cid], v
        )
        x_support[v] = frozenset(xs)
        attribute_support[v] = frozenset(
            _attribute(f, a[v], b[v], k[v], x)
            for x in xs
        )

    node_identifiable = {
        v: len(attribute_support[v]) == 1
        for v in nodes
    }

    # Exact joint direction supports for every unordered node pair.
    pair_x_support = {}
    pair_attribute_support = {}
    pair_same_block_support = {}

    for i, u in enumerate(nodes):
        for v in nodes[i + 1:]:
            cu, cv = component_of[u], component_of[v]

            if cu == cv:
                # Same component: retain dependence using joint PEO-DP.
                joint_x = pair_direction_support_dp(
                    components[cu],
                    component_edges[cu],
                    (u, v),
                )
            else:
                # Different components: exact factorization.
                joint_x = set(product(x_support[u], x_support[v]))

            joint_x = frozenset(joint_x)
            pair_x_support[(u, v)] = joint_x

            joint_attributes = frozenset(
                (
                    _attribute(f, a[u], b[u], k[u], xu),
                    _attribute(f, a[v], b[v], k[v], xv),
                )
                for xu, xv in joint_x
            )
            pair_attribute_support[(u, v)] = joint_attributes

            pair_same_block_support[(u, v)] = frozenset(
                au == av for au, av in joint_attributes
            )

    # A partition is fixed iff every pairwise co-membership indicator is fixed.
    unstable_pairs = [
        pair
        for pair, support in pair_same_block_support.items()
        if len(support) != 1
    ]

    partition_identifiable = len(unstable_pairs) == 0

    return {
        "n": n,
        "node_attribute_support": attribute_support,
        "node_direction_support": x_support,
        "node_identifiable": node_identifiable,
        "all_nodes_identifiable": all(node_identifiable.values()),
        "pair_direction_support": pair_x_support,
        "pair_attribute_support": pair_attribute_support,
        "pair_same_block_support": pair_same_block_support,
        "partition_identifiable": partition_identifiable,
        "unstable_pairs": unstable_pairs,
        "component_of": component_of,
    }


def role_system_a(indegree, outdegree):
    """Original role system A."""
    if indegree == 0 and outdegree >= 1:
        return "COORD"
    if (outdegree == 0 and indegree >= 1) or indegree >= 2:
        return "TERM"
    return "RELAY"


def role_system_b(indegree, outdegree):
    """Pure-sink role system B."""
    if indegree == 0 and outdegree >= 1:
        return "COORD"
    if outdegree == 0 and indegree >= 1:
        return "TERM"
    return "RELAY"


def analyze_role_system_a(n, directed_edges, undirected_edges):
    return analyze_functional_identifiability(
        n, directed_edges, undirected_edges, role_system_a
    )


def analyze_role_system_b(n, directed_edges, undirected_edges):
    return analyze_functional_identifiability(
        n, directed_edges, undirected_edges, role_system_b
    )
