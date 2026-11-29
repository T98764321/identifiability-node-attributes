import itertools
import numpy as np
from collections import defaultdict

from uavrec.graph.cpdag import _to_cpdag_meek

N = 5
pairs = list(itertools.combinations(range(N), 2))


def is_dag(adj):
    indeg = adj.sum(axis=0).astype(int)
    queue = [i for i in range(N) if indeg[i] == 0]
    count = 0

    while queue:
        u = queue.pop()
        count += 1
        for v in np.where(adj[u] > 0)[0]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(int(v))

    return count == N


def skeleton_key(adj):
    return tuple(
        (u, v) for u, v in pairs
        if adj[u, v] or adj[v, u]
    )


def collider_key(adj):
    result = []
    skel = (adj + adj.T) > 0

    for v in range(N):
        parents = np.where(adj[:, v] > 0)[0]
        for i in range(len(parents)):
            for j in range(i + 1, len(parents)):
                u, w = int(parents[i]), int(parents[j])
                if not skel[u, w]:
                    result.append((u, v, w))

    return tuple(sorted(result))


def normalize(directed, undirected):
    d = tuple(sorted((int(u), int(v)) for u, v in directed))
    e = tuple(sorted(
        (min(int(u), int(v)), max(int(u), int(v)))
        for u, v in undirected
    ))
    return d, e


# 第一步：枚举全部 DAG，按 Markov 等价定义分组
classes = defaultdict(list)
total_dags = 0

for states in itertools.product(range(3), repeat=len(pairs)):
    adj = np.zeros((N, N), dtype=np.int8)

    for (u, v), state in zip(pairs, states):
        if state == 1:
            adj[u, v] = 1
        elif state == 2:
            adj[v, u] = 1

    if not is_dag(adj):
        continue

    total_dags += 1
    signature = (skeleton_key(adj), collider_key(adj))
    classes[signature].append(adj.copy())


# 第二步：由每个等价类的全部 DAG 计算精确 CPDAG
exact_keys = {}
meek_mismatches = []
class_size_distribution = defaultdict(int)

for signature, dags in classes.items():
    skel_edges = signature[0]

    directed = []
    undirected = []

    for u, v in skel_edges:
        uv = [int(adj[u, v]) for adj in dags]

        if all(x == 1 for x in uv):
            directed.append((u, v))
        elif all(int(adj[v, u]) == 1 for adj in dags):
            directed.append((v, u))
        else:
            undirected.append((u, v))

    exact_key = normalize(directed, undirected)
    exact_keys[signature] = exact_key

    class_size_distribution[len(dags)] += 1

    # 每个等价类中的所有 DAG 都必须得到相同 CPDAG
    for adj in dags:
        meek_key = normalize(*_to_cpdag_meek(adj))

        if meek_key != exact_key:
            meek_mismatches.append({
                "signature": signature,
                "class_size": len(dags),
                "exact": exact_key,
                "meek": meek_key,
                "adj": adj.copy(),
            })
            break


# 第三步：检查 MEC 是否构成全部 DAG 的不重不漏划分
print("========== EXACT MEC AUDIT ==========")
print("Total DAGs:", total_dags)
print("Exact MEC classes:", len(classes))
print("Sum of MEC sizes:", sum(len(x) for x in classes.values()))
print("MEC partition valid:",
      sum(len(x) for x in classes.values()) == total_dags)

print("\nMEC size distribution:")
for size in sorted(class_size_distribution):
    print(f"  size={size}: {class_size_distribution[size]} classes")

print("\n========== MEEK COMPARISON ==========")
print("Meek mismatch classes:", len(meek_mismatches))
print("Meek mismatch rate:",
      len(meek_mismatches) / len(classes))

if meek_mismatches:
    item = meek_mismatches[0]
    print("\nFirst mismatch:")
    print("Class size:", item["class_size"])
    print("Representative DAG:\n", item["adj"])
    print("Exact CPDAG:", item["exact"])
    print("Meek CPDAG:", item["meek"])

print("\n========== RESULT ==========")
if not meek_mismatches and sum(len(x) for x in classes.values()) == total_dags:
    print("PASS: Meek matches exact MEC intersection for all 5-node DAGs.")
else:
    print("FAIL: Further investigation required.")
