from itertools import combinations, permutations


def is_clique(mask, adj):
    """判断 mask 对应的顶点集合是否构成团。"""
    remaining = mask
    while remaining:
        bit = remaining & -remaining
        v = bit.bit_length() - 1
        others = mask ^ bit
        if others & ~adj[v]:
            return False
        remaining ^= bit
    return True


def clique_number(neighbors, adj):
    """计算诱导子图 H_v 的最大团大小。"""
    omega = 0
    sub = neighbors

    while True:
        if sub.bit_count() > omega and is_clique(sub, adj):
            omega = sub.bit_count()

        if sub == 0:
            break
        sub = (sub - 1) & neighbors

    return omega


def prepare_permutations(n):
    """预计算所有排列及每个位置的后继顶点集合。"""
    result = []

    for perm in permutations(range(n)):
        later_masks = [0] * n
        suffix = 0

        for i in range(n - 1, -1, -1):
            later_masks[i] = suffix
            suffix |= 1 << perm[i]

        result.append((perm, later_masks))

    return result


def verify_n(n):
    edges = list(combinations(range(n), 2))
    total_graphs = 1 << len(edges)
    all_perms = prepare_permutations(n)

    chordal_count = 0
    peo_count = 0
    failures = []

    for graph_mask in range(total_graphs):
        adj = [0] * n

        for e, (u, v) in enumerate(edges):
            if graph_mask & (1 << e):
                adj[u] |= 1 << v
                adj[v] |= 1 << u

        support = [set() for _ in range(n)]

        # 枚举所有排列，筛选 PEO
        for perm, later_masks in all_perms:
            valid = True

            for i, v in enumerate(perm):
                later = adj[v] & later_masks[i]

                if not is_clique(later, adj):
                    valid = False
                    break

            if not valid:
                continue

            peo_count += 1

            for i, v in enumerate(perm):
                later = adj[v] & later_masks[i]
                support[v].add(later.bit_count())

        # 没有 PEO 的图不是弦图
        if not any(support):
            continue

        chordal_count += 1

        # 对每个节点检查精确支持集合
        for v in range(n):
            omega = clique_number(adj[v], adj)
            expected = set(range(omega + 1))

            if support[v] != expected:
                failures.append({
                    "graph_mask": graph_mask,
                    "node": v,
                    "neighbors": [
                        u for u in range(n)
                        if adj[v] & (1 << u)
                    ],
                    "omega": omega,
                    "expected": sorted(expected),
                    "observed": sorted(support[v]),
                })

    print(f"\nn = {n}")
    print(f"Total graphs: {total_graphs}")
    print(f"Chordal graphs: {chordal_count}")
    print(f"PEO count: {peo_count}")
    print(f"Failures: {len(failures)}")

    if failures:
        print("First counterexamples:")
        for item in failures[:10]:
            print(item)

    return failures


def main():
    all_failures = []

    for n in range(1, 7):
        failures = verify_n(n)
        all_failures.extend((n, x) for x in failures)

    print("\n========== FINAL RESULT ==========")
    print(f"Total failures: {len(all_failures)}")

    if all_failures:
        print("VERIFICATION FAILED")
    else:
        print("VERIFICATION PASSED")


if __name__ == "__main__":
    main()
