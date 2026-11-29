from __future__ import annotations
from collections import defaultdict
from itertools import combinations
from time import perf_counter
from typing import Iterable, Iterator
import networkx as nx

from chandran_peo import ChandranPEOGenerator


def _build_clique_forest(nodes: list[int], nbrs: list[set[int]]):
    """Build a clique forest via a maximum-weight spanning tree of each
    component's maximal-clique intersection graph.

    This is a transparent correctness-oriented construction, not the linear-
    time clique-tree construction assumed by Chandran et al. (2003).
    """
    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    for u in range(len(nodes)):
        for v in nbrs[u]:
            if u < v:
                G.add_edge(u, v)

    cliques = [tuple(sorted(c)) for c in nx.find_cliques(G)]
    cliques.sort(key=lambda c: (c[0] if c else -1, len(c), c))
    clique_sets = {i: set(c) for i, c in enumerate(cliques)}
    tree_adj = {i: set() for i in range(len(cliques))}

    # A maximum spanning tree of the clique-intersection graph is a clique
    # tree for a connected chordal graph. Process graph components separately
    # so disconnected chordal inputs yield a clique forest.
    node_to_component = {}
    for ci, comp in enumerate(nx.connected_components(G)):
        for v in comp:
            node_to_component[v] = ci
    cliques_by_comp = defaultdict(list)
    for cid, c in enumerate(cliques):
        cliques_by_comp[node_to_component[c[0]]].append(cid)

    for ids in cliques_by_comp.values():
        if len(ids) <= 1:
            continue
        H = nx.Graph()
        H.add_nodes_from(ids)
        for a, b in combinations(ids, 2):
            w = len(clique_sets[a] & clique_sets[b])
            if w:
                H.add_edge(a, b, weight=w)
        if not nx.is_connected(H):
            raise ValueError('Could not construct a connected clique-intersection graph')
        T = nx.maximum_spanning_tree(H, weight='weight', algorithm='kruskal')
        for a, b in T.edges():
            tree_adj[a].add(b)
            tree_adj[b].add(a)
    return clique_sets, tree_adj


def _clique_tree_pair_elimination(nodes: list[int], nbrs: list[set[int]]):
    """Return pair-elimination sequence and final tail using the leaf-clique
    procedure in Chandran et al. (2003), Section 4.2.
    """
    clique_sets, tree_adj = _build_clique_forest(nodes, nbrs)
    num = [0] * len(nodes)
    for C in clique_sets.values():
        for v in C:
            num[v] += 1

    # Each clique's private vertices are exactly its currently simplicial list.
    private = {cid: {v for v in C if num[v] == 1}
               for cid, C in clique_sets.items()}
    alive = set(clique_sets)
    pairs = []

    def leaves():
        return sorted(cid for cid in alive if len(tree_adj[cid] & alive) <= 1)

    def choose_vertex(cid):
        if not private[cid]:
            raise RuntimeError(f'leaf clique {cid} has no private vertex')
        return min(private[cid])

    def remove_vertex(v, cid):
        clique_sets[cid].remove(v)
        private[cid].discard(v)
        if not private[cid]:
            neighbors = sorted(tree_adj[cid] & alive)
            if len(neighbors) > 1:
                raise RuntimeError('attempted to remove a non-leaf clique')
            if neighbors:
                parent = neighbors[0]
                # Once the leaf has no private vertices, its remaining set is
                # contained in its unique neighbor; that clique loses one
                # occurrence for every vertex in the removed clique.
                for u in list(clique_sets[cid]):
                    num[u] -= 1
                    if num[u] == 1:
                        private[parent].add(u)
                tree_adj[parent].discard(cid)
            alive.remove(cid)

    remaining_vertices = set(range(len(nodes)))
    while len(remaining_vertices) > 1:
        L = leaves()
        if len(L) >= 2:
            c1, c2 = L[0], L[1]
            v1, v2 = choose_vertex(c1), choose_vertex(c2)
        elif len(alive) == 1:
            c1 = c2 = next(iter(alive))
            candidates = sorted(private[c1])
            if len(candidates) < 2:
                raise RuntimeError('single remaining clique has fewer than two vertices')
            v1, v2 = candidates[:2]
        else:
            raise RuntimeError('clique forest has fewer than two leaves')
        pairs.append((v1, v2))
        remaining_vertices.discard(v1)
        remove_vertex(v1, c1)
        if c2 not in alive:
            # This can only happen when c1 == c2 and its final private
            # vertex was removed, which cannot occur when v2 is still pending.
            raise RuntimeError('second selected clique unexpectedly removed')
        if v2 not in private[c2]:
            if num[v2] != 1:
                raise RuntimeError('second selected vertex is no longer simplicial')
            private[c2].add(v2)
        remaining_vertices.discard(v2)
        remove_vertex(v2, c2)

    remaining = remaining_vertices
    return pairs, sorted(remaining)


class CliqueTreeChandranPEOGenerator(ChandranPEOGenerator):
    """GenPEO generator using clique-tree leaf initialization.

    The adjacent-transposition generation logic is inherited unchanged from
    chandran_peo.py; only construction of the initial simplicial-pair sequence
    is replaced. `initialization_time_s` covers clique-forest construction and
    pair elimination. It is not claimed to be linear-time because this module
    currently constructs clique trees through a maximum-spanning-tree routine.
    """
    def __init__(self, nodes: Iterable[int], edges: Iterable[tuple[int, int]]):
        t0 = perf_counter()
        self.nodes = list(nodes)
        self.n = len(self.nodes)
        self.index = {v: i for i, v in enumerate(self.nodes)}
        self.nbrs = [set() for _ in self.nodes]
        for u, v in edges:
            if u == v:
                raise ValueError('self-loop')
            i, j = self.index[u], self.index[v]
            self.nbrs[i].add(j)
            self.nbrs[j].add(i)
        pairs, tail = _clique_tree_pair_elimination(list(range(self.n)), self.nbrs)
        self.initialization_time_s = perf_counter() - t0
        self.initial_pairs = tuple(pairs)
        self.initial_tail = tuple(tail)
        self.a = [None] + [a for a, b in pairs]
        self.b = [None] + [b for a, b in pairs]
        self.m = len(pairs)
        order = [x for pair in pairs for x in pair] + tail
        self.peo = [None] + order
        self.inv = [None] * (self.n + 1)
        for pos, v in enumerate(order, 1):
            self.inv[v] = pos
        self.h = [0] * (self.n + 1)
        for v in range(self.n):
            self.h[v] = sum(self.inv[w] > self.inv[v] for w in self.nbrs[v])
        self.print_count = 0
        self.emitted = 0
        self.raw_steps = 0


def iter_cliquetree_chandran_peos(nodes, edges) -> Iterator[tuple[int, ...]]:
    return iter(CliqueTreeChandranPEOGenerator(nodes, edges))
