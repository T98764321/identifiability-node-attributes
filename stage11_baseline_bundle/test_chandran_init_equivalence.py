#!/usr/bin/env python3
"""Compare naive and clique-tree initialization on all labeled chordal n=5 graphs."""
import itertools
import networkx as nx
from chandran_peo import ChandranPEOGenerator
from chandran_peo_cliquetree import CliqueTreeChandranPEOGenerator


def is_peo(G, order):
    pos = {v: i for i, v in enumerate(order)}
    for v in G:
        later = [u for u in G[v] if pos[u] > pos[v]]
        if any(not G.has_edge(a, b) for a, b in itertools.combinations(later, 2)):
            return False
    return True


def main():
    n = 5
    all_edges = list(itertools.combinations(range(n), 2))
    chordal = 0
    peo_total = 0
    pair_total = 0
    for mask in range(1 << len(all_edges)):
        edges = [e for i, e in enumerate(all_edges) if (mask >> i) & 1]
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_edges_from(edges)
        if not nx.is_chordal(G):
            continue
        chordal += 1
        naive = ChandranPEOGenerator(range(n), edges)
        tree = CliqueTreeChandranPEOGenerator(range(n), edges)
        a = list(naive)
        b = list(tree)
        assert len(a) == len(set(a)), ('naive duplicate', edges)
        assert len(b) == len(set(b)), ('tree duplicate', edges)
        assert set(a) == set(b), ('PEO set mismatch', edges, len(a), len(b))
        assert all(is_peo(G, p) for p in b), ('invalid PEO', edges)
        assert len(tree.initial_pairs) == naive.m, ('pair count mismatch', edges)
        peo_total += len(b)
        pair_total += n * (n - 1) // 2
    print({
        'chordal_graphs': chordal,
        'generated_peos_total': peo_total,
        'unordered_pair_checks_implied': pair_total,
        'failures': 0,
    })


if __name__ == '__main__':
    main()
