import itertools
from collections import defaultdict

import numpy as np


N = 5
PAIRS = list(itertools.combinations(range(N), 2))


def is_dag(adj):
    indeg = adj.sum(axis=0).astype(int).copy()
    queue = [i for i in range(len(adj)) if indeg[i] == 0]
    visited = 0

    while queue:
        v = queue.pop()
        visited += 1
        for w in range(len(adj)):
            if adj[v, w]:
                indeg[w] -= 1
                if indeg[w] == 0:
                    queue.append(w)

    return visited == len(adj)


def skeleton(adj):
    n = len(adj)
    return tuple(
        (i, j)
        for i, j in itertools.combinations(range(n), 2)
        if adj[i, j] or adj[j, i]
    )


def v_structures(adj):
    n = len(adj)
    result = []

    for child in range(n):
        parents = [i for i in range(n) if adj[i, child]]

        for x, y in itertools.combinations(parents, 2):
            if not adj[x, y] and not adj[y, x]:
                result.append((min(x, y), child, max(x, y)))

    return tuple(sorted(result))


def roles_B(adj):
    indeg = adj.sum(axis=0)
    outdeg = adj.sum(axis=1)

    # 0=COORD, 1=RELAY, 2=TERM
    roles = np.ones(len(adj), dtype=np.int8)

    for v in range(len(adj)):
        if indeg[v] == 0 and outdeg[v] >= 1:
            roles[v] = 0
        elif outdeg[v] == 0 and indeg[v] >= 1:
            roles[v] = 2

    return tuple(map(int, roles))


def partition(roles):
    groups = defaultdict(list)
    for v, r in enumerate(roles):
        groups[r].append(v)
    return tuple(sorted(tuple(x) for x in groups.values()))


def cpdag_from_extensions(extensions):
    skel = skeleton(extensions[0])
    directed, undirected = [], []

    for i, j in skel:
        ij = all(g[i, j] for g in extensions)
        ji = all(g[j, i] for g in extensions)

        if ij:
            directed.append((i, j))
        elif ji:
            directed.append((j, i))
        else:
            undirected.append((i, j))

    return tuple(sorted(directed)), tuple(sorted(undirected))


def is_template(directed, undirected, n=5):
    """
    Template:
      S -> u
      S -> v
      u - v
    No other edges.
    """
    if len(undirected) != 1:
        return False

    u, v = undirected[0]
    expected = {
        (s, u) for s in range(n) if s not in (u, v)
    } | {
        (s, v) for s in range(n) if s not in (u, v)
    }

    return set(directed) == expected


def enumerate_all_five_node_mecs():
    groups = defaultdict(list)

    for choices in itertools.product(range(3), repeat=len(PAIRS)):
        adj = np.zeros((N, N), dtype=np.int8)

        for (i, j), choice in zip(PAIRS, choices):
            if choice == 1:
                adj[i, j] = 1
            elif choice == 2:
                adj[j, i] = 1

        if not is_dag(adj):
            continue

        key = (skeleton(adj), v_structures(adj))
        groups[key].append(adj)

    return groups


def audit_exhaustive_mecs():
    print("=" * 70)
    print("PART I: EXHAUSTIVE FIVE-NODE MEC AUDIT")
    print("=" * 70)

    mecs = enumerate_all_five_node_mecs()
    dag_count = sum(len(x) for x in mecs.values())

    print("Valid DAGs:", dag_count)
    print("Unique MECs:", len(mecs))

    if dag_count != 29281 or len(mecs) != 8782:
        raise RuntimeError("Enumeration count mismatch")

    partition_only = 0
    stable_group_cases = []
    non_template_cases = []

    for extensions in mecs.values():
        role_vectors = {roles_B(g) for g in extensions}
        partitions = {partition(r) for r in role_vectors}

        if len(role_vectors) <= 1 or len(partitions) != 1:
            continue

        partition_only += 1

        stable_blocks = [
            block for block in next(iter(partitions))
            if len(block) >= 2
        ]

        if not stable_blocks:
            continue

        directed, undirected = cpdag_from_extensions(extensions)
        record = {
            "extensions": extensions,
            "directed": directed,
            "undirected": undirected,
            "partition": next(iter(partitions)),
            "stable_blocks": stable_blocks,
            "role_vectors": sorted(role_vectors),
        }

        stable_group_cases.append(record)

        if not is_template(directed, undirected):
            non_template_cases.append(record)

    print("Partition-only MECs:", partition_only)
    print("Partition-only MECs with stable multi-node blocks:",
          len(stable_group_cases))
    print("Cases matching proposed template:",
          len(stable_group_cases) - len(non_template_cases))
    print("Non-template counterexamples:", len(non_template_cases))

    if non_template_cases:
        print("\nNON-TEMPLATE COUNTEREXAMPLES:")
        for i, case in enumerate(non_template_cases, 1):
            print(f"\nCounterexample {i}")
            print("Directed:", case["directed"])
            print("Undirected:", case["undirected"])
            print("Partition:", case["partition"])
            print("Stable blocks:", case["stable_blocks"])
            print("Role vectors:", case["role_vectors"])

    else:
        print("\nNo non-template counterexample found among five-node MECs.")

    return stable_group_cases, non_template_cases


def make_template_extensions(m):
    """
    Generate the two extensions of the template with m source nodes.
    Nodes 0,...,m-1 are sources; u=m, v=m+1.
    """
    n = m + 2
    u, v = m, m + 1

    g1 = np.zeros((n, n), dtype=np.int8)
    g2 = np.zeros((n, n), dtype=np.int8)

    for s in range(m):
        g1[s, u] = g1[s, v] = 1
        g2[s, u] = g2[s, v] = 1

    g1[u, v] = 1
    g2[v, u] = 1

    return g1, g2


def audit_parameterized_family():
    print("\n" + "=" * 70)
    print("PART II: PARAMETERIZED FAMILY")
    print("=" * 70)

    for m in range(1, 7):
        g1, g2 = make_template_extensions(m)

        assert is_dag(g1) and is_dag(g2)
        assert skeleton(g1) == skeleton(g2)
        assert v_structures(g1) == v_structures(g2)

        r1, r2 = roles_B(g1), roles_B(g2)
        p1, p2 = partition(r1), partition(r2)

        expected = tuple(range(m))

        assert p1 == p2
        assert set(p1) == {
            expected,
            (m,),
            (m + 1,)
        }

        assert all(r1[s] == 0 and r2[s] == 0 for s in range(m))
        assert (r1[m], r1[m + 1]) == (1, 2)
        assert (r2[m], r2[m + 1]) == (2, 1)

        print(
            f"m={m}: PASS | "
            f"nodes={m+2} | "
            f"extensions=2 | "
            f"partition={p1} | "
            f"endpoint roles={(r1[m], r1[m+1])}"
            f" -> {(r2[m], r2[m+1])}"
        )

    print("\nParameterized family: ALL PASS")


if __name__ == "__main__":
    cases, counterexamples = audit_exhaustive_mecs()
    audit_parameterized_family()
