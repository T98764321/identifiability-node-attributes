"""Phase 0 校验：小图上对比 pyagrum 与内置 Meek，验证 MEC 抽样一致性。"""
import numpy as np
from uavrec.graph.cpdag import to_cpdag, _to_cpdag_meek
from uavrec.mec.sampler import sample_equivalent_dag
from uavrec.generator.params import TopoParams
from uavrec.generator.topology import generate_batch


def _same_undirected(a, b):
    return set(map(frozenset, a)) == set(map(frozenset, b))


def main():
    p = TopoParams(n_coord=2, branching=2, depth=2, backup=True,
                   p_backup=0.4, term_conc=2, n_term=3)
    rng = np.random.default_rng(0)
    adj_batch, _ = generate_batch(p, 20, rng)

    n = p.n_nodes()
    n_ok, n_samples = 0, 0
    for i in range(20):
        adj = adj_batch[i]
        d1, u1 = to_cpdag(adj)
        d2, u2 = _to_cpdag_meek(adj)
        # 骨架一致 + compelled 边方向一致
        same = (set(d1) == set(d2)) and _same_undirected(u1, u2)
        if not same:
            print(f"[warn] instance {i}: pyagrum vs Meek CPDAG mismatch")
            print("  pyagrum directed:", sorted(d1))
            print("  meek    directed:", sorted(d2))
        n_ok += int(same)

        for _ in range(10):
            eq = sample_equivalent_dag(d1, u1, n, rng)
            if eq is None:
                continue
            d3, u3 = to_cpdag(eq)
            assert set(d3) == set(d1) and _same_undirected(u3, u1), \
                "sampled DAG not in same MEC"
            n_samples += 1
    print(f"CPDAG agreement: {n_ok}/20; MEC-consistent samples: {n_samples}")


if __name__ == "__main__":
    main()