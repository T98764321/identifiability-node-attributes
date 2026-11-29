#!/usr/bin/env python3
"""Repeated random-growth k-tree comparison: Chandran PEO Gray code vs pair-DP."""
import argparse, itertools, time
from pathlib import Path
import numpy as np
import networkx as nx
import pandas as pd
from benchmark_chandran_peo_vs_dp import run_limited, chandran_all_pair_supports, dp_all_pair_supports

def random_growth_ktree(n,k,seed):
    if not (1<=k<n): raise ValueError('require 1 <= k < n')
    rng=np.random.default_rng(seed)
    G=nx.complete_graph(k+1)
    cliques=[tuple(c) for c in itertools.combinations(range(k+1),k)]
    for v in range(k+1,n):
        parent=cliques[int(rng.integers(len(cliques)))]
        G.add_node(v)
        for u in parent: G.add_edge(v,u)
        for sub in itertools.combinations(parent,k-1):
            new=tuple(sorted((*sub,v)))
            cliques.append(new)
    return G

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--sizes',default='8,10,12,14')
    ap.add_argument('--widths',default='1,2,3')
    ap.add_argument('--seeds',default='20261101,20261102,20261103,20261104,20261105')
    ap.add_argument('--max-peos',type=int,default=2_000_000)
    ap.add_argument('--dp-timeout',type=float,default=300)
    ap.add_argument('--chandran-timeout',type=float,default=180)
    ap.add_argument('--outdir',default='/mnt/data/chandran_random_ktree')
    a=ap.parse_args(); sizes=[int(x) for x in a.sizes.split(',')]; widths=[int(x) for x in a.widths.split(',')]; seeds=[int(x) for x in a.seeds.split(',')]
    out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
    rows=[]; checks=[]; total=len(sizes)*len(widths)*len(seeds); idx=0
    for n in sizes:
      for k in widths:
       for seed in seeds:
        idx+=1;G=random_growth_ktree(n,k,seed)
        if not nx.is_chordal(G): raise RuntimeError('random growth generator produced nonchordal graph')
        print(f'[{idx}/{total}] n={n} k={k} seed={seed}',flush=True)
        d,dt,ds,_=run_limited(lambda:dp_all_pair_supports(G),a.dp_timeout,False)
        c,ct,cs,_=run_limited(lambda:chandran_all_pair_supports(G,a.max_peos),a.chandran_timeout,False)
        nmatch=nmismatch=None;speed=None
        if d is not None and c is not None:
          bad=[p for p in d['supports'] if d['supports'][p]!=c['supports'][p]]
          nmismatch=len(bad);nmatch=len(d['supports'])-nmismatch;speed=ct/dt if dt else None
          for u,v in itertools.combinations(range(n),2):
           checks.append({'n':n,'k':k,'seed':seed,'u':u,'v':v,'support_match':d['supports'][(u,v)]==c['supports'][(u,v)]})
        rows.append({'n':n,'k':k,'seed':seed,'m':G.number_of_edges(),'n_pairs':n*(n-1)//2,
          'dp_status':ds,'dp_runtime_s':dt,'dp_unique_states_sum_over_pairs':None if d is None else d['dp_unique_states_sum_over_pairs'],
          'chandran_status':cs,'chandran_runtime_s':ct,'chandran_peo_count':None if c is None else c['peo_count'],
          'chandran_pair_support_updates':None if c is None else c['pair_support_updates'],
          'support_match_pairs':nmatch,'support_mismatch_pairs':nmismatch,'speedup_chandran_over_dp':speed})
        pd.DataFrame(rows).to_csv(out/'random_ktree_chandran_summary.csv',index=False)
        pd.DataFrame(checks).to_csv(out/'random_ktree_chandran_pair_checks.csv',index=False)
        print(f'  DP {ds} {dt:.3f}s; Chandran {cs} {ct:.3f}s; PEO={None if c is None else c["peo_count"]}; mismatch={nmismatch}',flush=True)
    if rows:
      df=pd.DataFrame(rows)
      df.groupby(['n','k']).agg(n_instances=('seed','count'),dp_completed=('dp_status',lambda x:int((x=='ok').sum())),chandran_completed=('chandran_status',lambda x:int((x=='ok').sum())),dp_runtime_median_s=('dp_runtime_s','median'),chandran_runtime_median_s=('chandran_runtime_s','median'),chandran_over_dp_median=('speedup_chandran_over_dp','median'),peo_count_median=('chandran_peo_count','median'),support_matches=('support_match_pairs','sum'),support_mismatches=('support_mismatch_pairs','sum')).reset_index().to_csv(out/'random_ktree_chandran_grouped.csv',index=False)
    print('DONE',out.resolve(),'instances',len(rows),'pair checks',len(checks))
if __name__=='__main__':main()
