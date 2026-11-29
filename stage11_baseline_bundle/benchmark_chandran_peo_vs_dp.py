#!/usr/bin/env python3
"""Compare Chandran et al.'s CAT Gray-code PEO generator with pair-DP.

The generator is a direct implementation of the GenPEO scheme and constant-
time adjacent-transposition oracle described in Chandran et al. (TCS 307, 2003).
The benchmark streams PEOs and incrementally updates all-pairs direction supports:
consecutive emitted PEOs differ by at most two adjacent transpositions, so only
vertices whose outward counts change can affect their incident target-pair supports.
"""
from __future__ import annotations
import argparse, itertools, signal, time, tracemalloc
from pathlib import Path
import networkx as nx
import pandas as pd
from chandran_peo import ChandranPEOGenerator
from direction_support_instrumented import pair_direction_support_dp

class Timeout(RuntimeError): pass
class Cap(RuntimeError): pass

def alarm_handler(signum, frame): raise Timeout('wall-clock timeout')

def run_limited(fn, seconds, measure_memory=False):
    old=signal.signal(signal.SIGALRM,alarm_handler)
    signal.setitimer(signal.ITIMER_REAL,float(seconds))
    if measure_memory: tracemalloc.start()
    start=time.perf_counter(); peak=None
    try:
        result=fn(); elapsed=time.perf_counter()-start; status='ok'
    except Timeout:
        result=None; elapsed=time.perf_counter()-start; status='timeout'
    except Cap as e:
        result=None; elapsed=time.perf_counter()-start; status=f'capped:{e}'
    finally:
        if measure_memory:
            _,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)
    return result,elapsed,status,peak

def build_graph(family,n,param=None):
    if family=='complete': return nx.complete_graph(n)
    if family=='star': return nx.star_graph(n-1)
    if family=='split':
        c=int(param); G=nx.complete_graph(c); G.add_nodes_from(range(c,n))
        for v in range(c,n):
            for u in range(c): G.add_edge(u,v)
        return G
    if family=='clique_chain':
        k=int(param); G=nx.complete_graph(k+1)
        for v in range(k+1,n):
            for u in range(v-k,v): G.add_edge(u,v)
        return G
    raise ValueError(family)

def direction_counts(peo,n,edges):
    pos=[0]*n
    for i,v in enumerate(peo): pos[v]=i
    x=[0]*n
    for u,v in edges:
        # Later-eliminated endpoint is the tail of the oriented edge.
        if pos[u] < pos[v]: x[v]+=1
        else: x[u]+=1
    return x

def chandran_all_pair_supports(G,max_peos):
    nodes=tuple(sorted(G.nodes())); n=len(nodes)
    # Current benchmark graph builders use contiguous integer IDs.
    edges=tuple(sorted(tuple(sorted(e)) for e in G.edges()))
    pairs=list(itertools.combinations(nodes,2))
    supports={p:set() for p in pairs}
    prev_x=None; peo_count=0; pair_updates=0
    gen=ChandranPEOGenerator(nodes,edges)
    for peo in gen:
        if peo_count>=max_peos: raise Cap(f'PEO output cap {max_peos}')
        peo_count+=1
        x=direction_counts(peo,n,edges)
        if prev_x is None:
            for u,v in pairs:
                supports[(u,v)].add((x[u],x[v])); pair_updates+=1
        else:
            changed=[v for v in nodes if x[v]!=prev_x[v]]
            touched=set()
            for w in changed:
                for z in nodes:
                    if z==w: continue
                    pair=(w,z) if w<z else (z,w)
                    touched.add(pair)
            for u,v in touched:
                supports[(u,v)].add((x[u],x[v])); pair_updates+=1
        prev_x=x
    return {'supports':supports,'peo_count':peo_count,'pair_support_updates':pair_updates}

def dp_all_pair_supports(G):
    nodes=tuple(sorted(G.nodes())); edges=tuple(sorted(tuple(sorted(e)) for e in G.edges()))
    supports={}; state_sum=0; max_states=0
    for pair in itertools.combinations(nodes,2):
        ss,stats=pair_direction_support_dp(nodes,edges,pair,return_stats=True)
        supports[pair]={tuple(z) for z in ss}
        state_sum+=stats['unique_states'];max_states=max(max_states,stats['unique_states'])
    return {'supports':supports,'dp_unique_states_sum_over_pairs':state_sum,'dp_max_pair_unique_states':max_states}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--sizes',default='8,10,12,14')
    ap.add_argument('--families',default='complete,star,split,clique_chain')
    ap.add_argument('--split-cores',default='2,3,4')
    ap.add_argument('--widths',default='1,2,3')
    ap.add_argument('--max-peos',type=int,default=2_000_000)
    ap.add_argument('--dp-timeout',type=float,default=300)
    ap.add_argument('--chandran-timeout',type=float,default=300)
    ap.add_argument('--measure-memory',action='store_true')
    ap.add_argument('--outdir',default='data/algorithm_benchmark_stage11/chandran_baseline')
    a=ap.parse_args(); sizes=[int(x) for x in a.sizes.split(',')]
    families=[x.strip() for x in a.families.split(',') if x.strip()]
    cores=[int(x) for x in a.split_cores.split(',')]; widths=[int(x) for x in a.widths.split(',')]
    instances=[]
    for n in sizes:
      for fam in families:
        params=[None] if fam in ('complete','star') else (cores if fam=='split' else widths)
        for p in params:
          if p is not None and ((fam=='split' and not 1<=p<n) or (fam=='clique_chain' and not 1<=p<n)): continue
          instances.append((fam,p,build_graph(fam,n,p)))
    out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
    rows=[]; checks=[]
    for ix,(fam,param,G) in enumerate(instances,1):
      n=G.number_of_nodes(); m=G.number_of_edges(); pairs=n*(n-1)//2
      if not nx.is_chordal(G): raise RuntimeError('nonchordal input')
      print(f'[{ix}/{len(instances)}] {fam} n={n} p={param}',flush=True)
      dpr,dt,ds,dppeak=run_limited(lambda:dp_all_pair_supports(G),a.dp_timeout,a.measure_memory)
      cr,ct,cs,cpeak=run_limited(lambda:chandran_all_pair_supports(G,a.max_peos),a.chandran_timeout,a.measure_memory)
      nmatch=nmismatch=None; speed=None
      if dpr is not None and cr is not None:
        bad=[p for p in dpr['supports'] if dpr['supports'][p]!=cr['supports'][p]]
        nmismatch=len(bad);nmatch=pairs-nmismatch
        speed=ct/dt if dt>0 else None
        for u,v in itertools.combinations(range(n),2):
          checks.append({'family':fam,'parameter':param,'n':n,'u':u,'v':v,
                         'dp_support_size':len(dpr['supports'][(u,v)]),
                         'chandran_support_size':len(cr['supports'][(u,v)]),
                         'support_match':dpr['supports'][(u,v)]==cr['supports'][(u,v)]})
      row={'family':fam,'parameter':param,'n':n,'m':m,'n_pairs':pairs,'chordal':True,
           'dp_status':ds,'dp_runtime_s':dt,'dp_peak_tracemalloc_bytes':dppeak,
           'chandran_status':cs,'chandran_runtime_s':ct,'chandran_peak_tracemalloc_bytes':cpeak,
           'chandran_peo_count':None if cr is None else cr['peo_count'],
           'chandran_pair_support_updates':None if cr is None else cr['pair_support_updates'],
           'dp_unique_states_sum_over_pairs':None if dpr is None else dpr['dp_unique_states_sum_over_pairs'],
           'dp_max_pair_unique_states':None if dpr is None else dpr['dp_max_pair_unique_states'],
           'support_match_pairs':nmatch,'support_mismatch_pairs':nmismatch,
           'all_pairs_exact_match':None if nmismatch is None else nmismatch==0,
           'chandran_over_dp_speedup':speed}
      rows.append(row)
      pd.DataFrame(rows).to_csv(out/'chandran_dp_summary.csv',index=False)
      pd.DataFrame(checks).to_csv(out/'chandran_dp_pair_checks.csv',index=False)
      print(f'  DP {ds} {dt:.3f}s; Chandran {cs} {ct:.3f}s; PEOs={row["chandran_peo_count"]}; mismatch={nmismatch}',flush=True)
    if rows:
      df=pd.DataFrame(rows)
      df.groupby(['family','parameter','n'],dropna=False).agg(
        n_instances=('n','count'),dp_runtime_median_s=('dp_runtime_s','median'),
        chandran_runtime_median_s=('chandran_runtime_s','median'),
        speedup_median=('chandran_over_dp_speedup','median'),
        dp_states_median=('dp_unique_states_sum_over_pairs','median'),
        peos_median=('chandran_peo_count','median'),
        exact_match_instances=('all_pairs_exact_match','sum')).reset_index().to_csv(out/'chandran_dp_grouped_summary.csv',index=False)
    print('DONE',out.resolve(),'instances',len(rows),'pair checks',len(checks))
if __name__=='__main__': main()
