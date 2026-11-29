"""
Exact direction-count support for chordal chain components.

For a PEO, every edge is oriented from the later-eliminated vertex
to the earlier-eliminated vertex. For target v, x_v is the number of
neighbors eliminated before v.

The optional return_stats flag preserves the original API by default:
  pair_direction_support_dp(...) -> set of support tuples
With return_stats=True:
  pair_direction_support_dp(...) -> (support, statistics)
"""

from itertools import combinations


def pair_direction_support_dp(nodes, edges, targets, *, return_stats=False):
    """Compute exact joint direction-count support for one or two targets.

    Statistics distinguish:
      - unique_states: sum of distinct states over all DP layers,
        including the initial state;
      - transition_candidates: valid simplicial-elimination transitions
        generated before merging duplicate destination states;
      - merged_transitions: transition candidates removed by state merging;
      - max_layer_states: largest number of distinct states in one layer.
    """
    nodes = tuple(nodes)

    if len(set(nodes)) != len(nodes):
        raise ValueError("nodes must not contain duplicates")

    nodes = tuple(sorted(nodes))
    node_set = set(nodes)

    targets = tuple(targets)

    if len(targets) not in (1, 2):
        raise ValueError("targets must contain one or two vertices")

    if len(set(targets)) != len(targets):
        raise ValueError("targets must be distinct")

    if not set(targets).issubset(node_set):
        raise ValueError("All targets must belong to nodes")

    neighbors = {v: set() for v in nodes}
    seen_edges = set()

    for edge in edges:
        if len(edge) != 2:
            raise ValueError("Each edge must contain two vertices")

        u, v = edge

        if u not in node_set or v not in node_set:
            raise ValueError(f"Edge {(u, v)} is outside nodes")

        if u == v:
            raise ValueError("Self-loops are not allowed")

        key = frozenset((u, v))
        if key in seen_edges:
            continue

        seen_edges.add(key)
        neighbors[u].add(v)
        neighbors[v].add(u)

    target_index = {v: i for i, v in enumerate(targets)}

    def is_simplicial(w, remaining):
        later_neighbors = neighbors[w] & remaining
        for a, b in combinations(later_neighbors, 2):
            if b not in neighbors[a]:
                return False
        return True

    initial = (
        frozenset(nodes),
        tuple(None for _ in targets),
    )
    states = {initial}

    transition_candidates = 0
    unique_states = 1
    merged_transitions = 0
    max_layer_states = 1
    layer_state_counts = [1]

    for _ in range(len(nodes)):
        next_states = set()
        previous_transition_candidates = transition_candidates

        for remaining, values in states:
            eliminated = node_set - remaining

            for w in remaining:
                if not is_simplicial(w, remaining):
                    continue

                transition_candidates += 1
                x_w = len(neighbors[w] & eliminated)
                new_values = list(values)

                if w in target_index:
                    new_values[target_index[w]] = x_w

                next_states.add((
                    remaining - {w},
                    tuple(new_values),
                ))

        if not next_states:
            raise ValueError(
                "Input graph is not chordal: "
                "no complete simplicial elimination ordering exists"
            )

        # Count merging at this layer. A candidate transition is counted
        # exactly when its simplicial vertex is processed above.
        # Since transition_candidates is cumulative, recover this layer's
        # count from the previous layer's cumulative total.
        layer_candidates = transition_candidates - previous_transition_candidates
        merged_transitions += layer_candidates - len(next_states)

        states = next_states
        layer_size = len(states)
        unique_states += layer_size
        max_layer_states = max(max_layer_states, layer_size)
        layer_state_counts.append(layer_size)

    support = {
        values
        for remaining, values in states
        if not remaining and all(x is not None for x in values)
    }

    if not support:
        raise RuntimeError(
            "Internal DP error: no complete support state was produced"
        )

    if not return_stats:
        return support

    stats = {
        "unique_states": unique_states,
        "transition_candidates": transition_candidates,
        "merged_transitions": merged_transitions,
        "max_layer_states": max_layer_states,
        "layer_state_counts": tuple(layer_state_counts),
        "support_size": len(support),
    }
    return support, stats


def single_direction_support_dp(nodes, edges, target):
    """Convenience wrapper for a single target vertex."""
    return {
        values[0]
        for values in pair_direction_support_dp(nodes, edges, (target,))
    }
