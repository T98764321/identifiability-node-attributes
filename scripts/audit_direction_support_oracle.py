from itertools import combinations, permutations

from uavrec.graph.direction_support import pair_direction_support_dp

def brute_force_peo_support(nodes, edges):
    """Independent oracle: enumerate every vertex permutation."""
    nodes = tuple(nodes)
    edge_set = {frozenset(e) for e in edges}

    support = {
        (u, v): set()
        for u, v in combinations(nodes, 2)
    }

    peo_count = 0

    for order in permutations(nodes):
        pos = {v: i for i, v in enumerate(order)}

        # PEO condition: later neighbors of each eliminated vertex
        # must form a clique.
        valid = True

        for w in nodes:
            later = [
                z for z in nodes
                if pos[z] > pos[w]
                and frozenset((w, z)) in edge_set
            ]

            for a, b in combinations(later, 2):
                if frozenset((a, b)) not in edge_set:
                    valid = False
                    break

            if not valid:
                break

        if not valid:
            continue

        peo_count += 1

        # x_w = number of neighbors eliminated before w.
        x = {
            w: sum(
                1 for z in nodes
                if pos[z] < pos[w]
                and frozenset((w, z)) in edge_set
            )
            for w in nodes
        }

        for u, v in combinations(nodes, 2):
            support[(u, v)].add((x[u], x[v]))

    return peo_count, support

total_graphs = 0
chordal_graphs = 0
nonchordal_graphs = 0
pair_checks = 0
failures = []

for n in range(1, 6):
    nodes = tuple(range(n))
    possible_edges = list(combinations(nodes, 2))

    for mask in range(1 << len(possible_edges)):
        edges = tuple(
            possible_edges[i]
            for i in range(len(possible_edges))
            if mask & (1 << i)
        )

        total_graphs += 1

        peo_count, oracle = brute_force_peo_support(nodes, edges)

        if peo_count == 0:
            nonchordal_graphs += 1

            if n >= 2:
                try:
                    pair_direction_support_dp(
                        nodes, edges, (nodes[0], nodes[1])
                    )
                except ValueError:
                    pass
                else:
                    failures.append(
                        ("nonchordal_not_rejected", n, edges)
                    )
            continue

        chordal_graphs += 1

        for u, v in combinations(nodes, 2):
            pair_checks += 1

            expected = oracle[(u, v)]
            actual = pair_direction_support_dp(
                nodes, edges, (u, v)
            )

            if actual != expected:
                failures.append({
                    "n": n,
                    "edges": edges,
                    "targets": (u, v),
                    "expected": expected,
                    "actual": actual,
                })

                if len(failures) >= 10:
                    break

        if len(failures) >= 10:
            break

    if len(failures) >= 10:
        break

print("=" * 70)
print("INDEPENDENT PEO ORACLE AUDIT")
print("=" * 70)
print("Total graphs:", total_graphs)
print("Chordal graphs:", chordal_graphs)
print("Non-chordal graphs:", nonchordal_graphs)
print("Pair support comparisons:", pair_checks)
print("Failures:", len(failures))

for failure in failures:
    print("FAIL:", failure)

if failures:
    raise SystemExit("AUDIT FAILED")

print("PASS: all tested pair supports match brute-force PEO enumeration")
print("=" * 70)
