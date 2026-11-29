#!/usr/bin/env python3
import itertools, sys, time
from pathlib import Path
import networkx as nx
import pandas as pd
from chandran_peo import ChandranPEOGenerator
from chandran_peo_cliquetree import CliqueTreeChandranPEOGenerator
from benchmark_chandran_peo_vs_dp import build_graph
from benchmark_chandran_random_ktree import random_growth_ktree

BASE=Path(__file__).resolve().parent
OUT=BASE/'data/algorithm_benchmark_stage12/cliquetree_correctness_precheck'
OUT.mkdir(parents=True,exist_ok=True)

def valid_peo(G, order):
    if len(order)!=len(G) or len(set(order))!=len(G): return False
    pos={v:i for i,v in enumerate(order)}
    for v in G:
        later=[u for u in G[v] if pos[u]>pos[v]]
        if any(not G.has_edge(a,b) for a,b in itertools.combinations(later,2)): return False
    return True

def run_one(key,G,full_cap=2000000,prefix=100):
    nodes=sorted(G.nodes()); edges=sorted(tuple(sorted(e)) for e in G.edges())
    t0=time.perf_counter(); naive=ChandranPEOGenerator(nodes,edges); tn=time.perf_counter()-t0
    t0=time.perf_counter(); tree=CliqueTreeChandranPEOGenerator(nodes,edges); tt=time.perf_counter()-t0
    # The initial orders must independently be PEOs.
    ninit=tuple(naive.peo[1:]); tinit=tuple(tree.peo[1:])
    assert valid_peo(G,ninit), (key,'naive initial order invalid')
    assert valid_peo(G,tinit), (key,'clique-tree initial order invalid')
    # Check the emitted prefix from both generators.
    na=[]; tr=[]
    for _,p in zip(range(prefix),naive):
        assert valid_peo(G,p),(key,'naive generated PEO invalid')
        na.append(p)
    for _,p in zip(range(prefix),tree):
        assert valid_peo(G,p),(key,'tree generated PEO invalid')
        tr.append(p)
    assert len(na)==len(tr),(key,'prefix length mismatch')
    # Full exact set comparison when the total output is within cap.
    exact='prefix_only'; count=None
    if len(na)<prefix:
        exact='full_set'
        aa=list(na); bb=list(tr)
        assert set(aa)==set(bb),(key,'full PEO set mismatch')
        count=len(aa)
    return {'key':key,'n':len(G),'m':G.number_of_edges(),'naive_init_s':tn,
      'cliquetree_init_s':tt,'naive_pair_count':naive.m,'tree_pair_count':tree.m,
      'initial_orders_valid':True,'generated_prefix_each':len(na),
      'exact_full_set_status':exact,'full_peo_count_if_small':count}

rows=[]
# 32 fixed family/size instances exactly matching the canonical cross-size cohort.
for n in (8,10,12,14):
  for fam in ('complete','star','split','clique_chain'):
    params=[None] if fam in ('complete','star') else ([2,3,4] if fam=='split' else [1,2,3])
    for p in params:
      if p is not None and not 1<=p<n: continue
      G=build_graph(fam,n,p)
      rows.append(run_one(f'fixed:{fam}:n{n}:p{p}',G))
# 45 random-growth k-trees from the Stage 11 canonical seed grid.
for n in (8,10,12):
  for k in (1,2,3):
    for seed in range(20261101,20261106):
      G=random_growth_ktree(n,k,seed)
      rows.append(run_one(f'random_ktree:n{n}:k{k}:seed{seed}',G))
    print(f'completed random grid n={n} k={k}',flush=True)
pd.DataFrame(rows).to_csv(OUT/'cliquetree_precheck.csv',index=False)
print('SUMMARY rows',len(rows),'all valid',all(r['initial_orders_valid'] for r in rows),'output',OUT)
