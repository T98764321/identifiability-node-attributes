#!/usr/bin/env python3
"""Small-instance exact orientation-constraint enumeration baseline vs pair-DP.

For a chordal undirected component (empty compelled part), enumerate every
orientation of its undirected edges and retain exactly those orientations that
are acyclic and create no unshielded collider. This is a transparent brute-force
constraint enumerator, not a SAT or BDD solver.
"""
import argparse,itertools,time,signal
from pathlib import Path
import networkx as nx
import pandas as pd
from benchmark_chandran_peo_vs_dp import run_limited,dp_all_pair_supports,build_graph,Cap
from benchmark_chandran_random_ktree import random_growth_ktree


def constraint_all_pair_supports(G,max_assignments):
    nodes=tuple(sorted(G.nodes())); n=len(nodes); edges=tuple(sorted(tuple(sorted(e)) for e in G.edges()))
    m=len(edges); assignments=1<<m
    if assignments>max_assignments: raise Cap(f'orientation assignment cap {max_assignments}; required {assignments}')
    nbr=[set(G.neighbors(v)) for v in nodes]
    pairs=list(itertools.combinations(nodes,2)); supports={p:set() for p in pairs}
    valid=0
    for mask in range(assignments):
        out=[[] for _ in nodes]; parents=[[] for _ in nodes]; indeg=[0]*n; outdeg=[0]*n
        for j,(u,v) in enumerate(edges):
            if (mask>>j)&1: a,b=u,v
            else: a,b=v,u
            out[a].append(b);parents[b].append(a);indeg[b]+=1;outdeg[a]+=1
        # DAG constraint via Kahn topological traversal.
        deg=indeg.copy(); stack=[v for v in nodes if deg[v]==0]; seen=0
        while stack:
            u=stack.pop();seen+=1
            for v in out[u]:
                deg[v]-=1
                if deg[v]==0:stack.append(v)
        if seen!=n: continue
        # No new unshielded collider: every pair of parents must be adjacent.
        collider=False
        for v in nodes:
            ps=parents[v]
            for i,a in enumerate(ps):
                for b in ps[i+1:]:
                    if b not in nbr[a]:collider=True;break
                if collider:break
            if collider:break
        if collider:continue
        valid+=1
        for u,v in pairs:supports[(u,v)].add((outdeg[u],outdeg[v]))
    return {'supports':supports,'orientation_assignments':assignments,'valid_extensions':valid}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--max-assignments',type=int,default=5_000_000)
    ap.add_argument('--outdir',default='/mnt/data/constraint_enum_benchmark');a=ap.parse_args()
    cases=[]
    # Small exact families, selected so 2^|E| remains bounded.
    cases += [('complete',None,6,build_graph('complete',6))]
    cases += [('star',None,10,build_graph('star',10))]
    for c in (2,3,4):cases.append(('split',c,8,build_graph('split',8,c)))
    for k in (1,2,3):cases.append(('clique_chain',k,10,build_graph('clique_chain',10,k)))
    for k in (1,2,3):
      for seed in (20261101,20261102,20261103):
        G=random_growth_ktree(8,k,seed);cases.append(('random_ktree',f'{k}:{seed}',8,G))
    out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True);rows=[];checks=[]
    for ix,(fam,param,n,G) in enumerate(cases,1):
      if not nx.is_chordal(G):raise RuntimeError('nonchordal')
      print(f'[{ix}/{len(cases)}] {fam} n={n} param={param} m={G.number_of_edges()}',flush=True)
      d,dt,ds,_=run_limited(lambda:dp_all_pair_supports(G),120,False)
      c,ct,cs,_=run_limited(lambda:constraint_all_pair_supports(G,a.max_assignments),120,False)
      match=mis=None
      if d is not None and c is not None:
        bad=[p for p in d['supports'] if d['supports'][p]!=c['supports'][p]]
        mis=len(bad);match=len(d['supports'])-mis
        for u,v in itertools.combinations(range(n),2):checks.append({'family':fam,'parameter':param,'n':n,'u':u,'v':v,'support_match':d['supports'][(u,v)]==c['supports'][(u,v)]})
      rows.append({'family':fam,'parameter':param,'n':n,'m':G.number_of_edges(),'n_pairs':n*(n-1)//2,'dp_status':ds,'dp_runtime_s':dt,
        'constraint_status':cs,'constraint_runtime_s':ct,'orientation_assignments':None if c is None else c['orientation_assignments'],
        'valid_extensions':None if c is None else c['valid_extensions'],'support_match_pairs':match,'support_mismatch_pairs':mis})
      pd.DataFrame(rows).to_csv(out/'constraint_enum_summary.csv',index=False);pd.DataFrame(checks).to_csv(out/'constraint_enum_pair_checks.csv',index=False)
      print(f'  DP {ds} {dt:.3f}s; constraint {cs} {ct:.3f}s; valid={None if c is None else c["valid_extensions"]}; mismatch={mis}',flush=True)
    print('DONE',out.resolve(),'rows',len(rows),'pair checks',len(checks))
if __name__=='__main__':main()
