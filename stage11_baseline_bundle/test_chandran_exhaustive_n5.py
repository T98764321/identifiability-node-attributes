#!/usr/bin/env python3
"""Exhaustive validation of the Chandran-style PEO generator and pair supports.

Tests every labeled undirected graph on five vertices, retains the chordal
ones, and checks (i) the generated PEO set against brute-force permutations
and (ii) every pair's joint direction support against the exact DP.
"""
import itertools
import networkx as nx
from chandran_peo import ChandranPEOGenerator
from benchmark_chandran_peo_vs_dp import dp_all_pair_supports, chandran_all_pair_supports

def brute_peos(n, edges):
    nbr=[set() for _ in range(n)]
    for u,v in edges:nbr[u].add(v);nbr[v].add(u)
    result=set()
    for peo in itertools.permutations(range(n)):
        pos=[0]*n
        for i,v in enumerate(peo):pos[v]=i
        valid=True
        for v in range(n):
            later=[w for w in nbr[v] if pos[w]>pos[v]]
            if any(b not in nbr[a] for a,b in itertools.combinations(later,2)):
                valid=False;break
        if valid:result.add(peo)
    return result

def main():
    n=5; all_edges=list(itertools.combinations(range(n),2))
    chordal=total_peos=pair_checks=0
    for mask in range(1<<len(all_edges)):
        edges=[e for i,e in enumerate(all_edges) if (mask>>i)&1]
        G=nx.Graph();G.add_nodes_from(range(n));G.add_edges_from(edges)
        if not nx.is_chordal(G):continue
        chordal+=1
        expected=brute_peos(n,edges)
        generated=list(ChandranPEOGenerator(range(n),edges))
        assert len(generated)==len(set(generated)), ('duplicate PEO',edges)
        assert set(generated)==expected, ('PEO set mismatch',edges)
        peo_support=chandran_all_pair_supports(G,100000)
        dp_support=dp_all_pair_supports(G)
        assert peo_support['supports']==dp_support['supports'], ('pair support mismatch',edges)
        total_peos+=len(generated);pair_checks+=n*(n-1)//2
    print({'chordal_graphs':chordal,'peos':total_peos,'pair_checks':pair_checks,'failures':0})

if __name__=='__main__':main()
