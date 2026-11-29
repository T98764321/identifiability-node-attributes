from __future__ import annotations
from typing import Iterable, Iterator


def _simplicial(v: int, remaining: set[int], nbrs: list[set[int]]) -> bool:
    ns = nbrs[v] & remaining
    return all(b in nbrs[a] for i, a in enumerate(ns) for b in list(ns)[i+1:])


def _initial_pair_elimination(nodes: list[int], nbrs: list[set[int]]):
    remaining=set(nodes)
    pairs=[]
    while len(remaining)>=2:
        simplicial=[v for v in sorted(remaining) if _simplicial(v,remaining,nbrs)]
        if len(simplicial)<2:
            raise ValueError('Input graph is not chordal or no simplicial pair exists')
        # Chandran et al.: remove two nonadjacent simplicial vertices whenever possible;
        # if the remaining graph is a clique, any two vertices are simplicial.
        pair=None
        for i,u in enumerate(simplicial):
            for v in simplicial[i+1:]:
                if v not in nbrs[u]:
                    pair=(u,v); break
            if pair: break
        if pair is None:
            pair=(simplicial[0],simplicial[1])
        a,b=pair
        pairs.append((a,b))
        remaining.remove(a); remaining.remove(b)
    tail=sorted(remaining)
    return pairs, tail


class ChandranPEOGenerator:
    """Direct implementation of the GenPEO/adjacent-transposition scheme.

    The initial PEO is constructed by repeatedly removing pairs of simplicial
    vertices. PrintIt emits every second PEO in the Hamilton-cycle traversal.
    """
    def __init__(self, nodes: Iterable[int], edges: Iterable[tuple[int,int]]):
        self.nodes=list(nodes)
        self.n=len(self.nodes)
        self.index={v:i for i,v in enumerate(self.nodes)}
        self.nbrs=[set() for _ in self.nodes]
        for u,v in edges:
            if u==v: raise ValueError('self-loop')
            i,j=self.index[u],self.index[v]
            self.nbrs[i].add(j); self.nbrs[j].add(i)
        pairs,tail=_initial_pair_elimination(list(range(self.n)),self.nbrs)
        self.a=[None]+[a for a,b in pairs]
        self.b=[None]+[b for a,b in pairs]
        self.m=len(pairs)
        order=[x for pair in pairs for x in pair]+tail
        self.peo=[None]+order # 1-based
        self.inv=[None]* (self.n+1)
        for pos,v in enumerate(order,1): self.inv[v]=pos
        self.h=[0]*(self.n+1)
        for v in range(self.n):
            self.h[v]=sum(self.inv[w]>self.inv[v] for w in self.nbrs[v])
        self.print_count=0
        self.emitted=0
        self.raw_steps=0

    def _is_adj(self,x,y): return y in self.nbrs[x]

    def _swappable(self,t:int)->bool:
        if t<1 or t>=self.n: return False
        x,y=self.peo[t],self.peo[t+1]
        return (not self._is_adj(x,y)) or (self.h[x]==self.h[y]+1)

    def _print_it(self):
        self.print_count+=1
        if self.print_count % 2 == 1:
            self.emitted+=1
            return tuple(self.peo[1:])
        return None

    def _move(self,t:int):
        if not (1<=t<self.n): raise RuntimeError(f'Move invalid t={t}, n={self.n}')
        x,y=self.peo[t],self.peo[t+1]
        self.peo[t],self.peo[t+1]=y,x
        self.inv[x],self.inv[y]=t+1,t
        if self._is_adj(x,y):
            self.h[y]+=1; self.h[x]-=1
        return self._print_it()

    def _switch(self,t:int):
        if t!=0:
            x,y=self.a[t],self.b[t]
            px,py=self.inv[x],self.inv[y]
            if abs(px-py)!=1:
                raise RuntimeError(f'Switch pair not adjacent: t={t}, x/y={x}/{y}, positions={px}/{py}, peo={self.peo[1:]}')
            self.peo[px],self.peo[py]=self.peo[py],self.peo[px]
            self.inv[x],self.inv[y]=py,px
            self.a[t],self.b[t]=self.b[t],self.a[t]
            if self._is_adj(x,y):
                self.h[y]+=1; self.h[x]-=1
        return self._print_it()

    def _gen(self, i: int):
        if i == 0:
            return
        yield from self._gen(i - 1)
        mrb = 0
        typical = False
        while self._swappable(self.inv[self.b[i]]):
            mrb += 1
            x = self._move(self.inv[self.b[i]])
            if x is not None:
                yield x
            yield from self._gen(i - 1)
            mra = 0
            pa = self.inv[self.a[i]]
            if pa < self.n and self.peo[pa + 1] != self.b[i] and self._swappable(pa):
                typical = True
                while True:
                    mra += 1
                    x = self._move(self.inv[self.a[i]])
                    if x is not None:
                        yield x
                    yield from self._gen(i - 1)
                    pa = self.inv[self.a[i]]
                    if not (pa < self.n and self.peo[pa + 1] != self.b[i] and self._swappable(pa)):
                        break
            if typical:
                x = self._switch(i - 1)
                if x is not None:
                    yield x
                yield from self._gen(i - 1)
                mla = (mra - 1) if (mrb % 2 == 1) else (mra + 1)
                for _ in range(mla):
                    t = self.inv[self.a[i]] - 1
                    x = self._move(t)
                    if x is not None:
                        yield x
                    yield from self._gen(i - 1)
        if typical and (mrb % 2 == 1):
            t = self.inv[self.a[i]] - 1
            x = self._move(t)
            if x is not None:
                yield x
        else:
            x = self._switch(i - 1)
            if x is not None:
                yield x
        yield from self._gen(i - 1)
        for _ in range(mrb):
            t = self.inv[self.b[i]] - 1
            x = self._move(t)
            if x is not None:
                yield x
            yield from self._gen(i - 1)

    def __iter__(self) -> Iterator[tuple[int, ...]]:
        first = self._print_it()
        if first is not None:
            yield first
        yield from self._gen(self.n // 2)
        x = self._switch(self.n // 2)
        if x is not None:
            yield x
        yield from self._gen(self.n // 2)


def iter_chandran_peos(nodes,edges):
    return iter(ChandranPEOGenerator(nodes,edges))
