# How does Corsica's depression hierarchy break into pieces on which the extended FSM could run independently?
# input: cors_lake/walk_dump2.txt (the lake network the model built: nodes with parent, children, neighbor,
#        spill_leaf, contained, sill, and each leaf's cells), grid 240 rows x 156 columns.
import sys, collections, numpy as np
f=open('cors_lake/walk_dump2.txt'); tau,nn,nc,og=f.readline().split(); nn=int(nn); nc=int(nc)
NY,NX=240,156; assert NY*NX==nc
nodes=[]
for k in range(nn):
    p=f.readline().split(); par,lc,rc,nb,sp,cont=map(int,p[:6]); m=int(p[7]); cells=list(map(int,p[8:8+m]))
    nodes.append(dict(parent=par,l=lc,r=rc,nb=nb,spill=sp,cont=cont,cells=cells))
leaves=[k for k,n in enumerate(nodes) if n['l']<0 and n['r']<0 and n['cells']]
print("nodes %d; leaf depressions with cells %d; cells in them %d of %d grid cells"%(nn,len(leaves),sum(len(nodes[k]['cells']) for k in leaves),nc))
# UNITS: leaves tied together by merging (a parent that CONTAINS its children). Within a unit lakes act on each
# other in both directions (two neighbors merge and split). Union-find over contained parent links.
par=list(range(nn))
def find(a):
    while par[a]!=a: par[a]=par[par[a]]; a=par[a]
    return a
for k,n in enumerate(nodes):
    for ch in (n['l'],n['r']):
        if ch>=0 and nodes[ch]['cont']: par[find(ch)]=find(k)
unit_of={k:find(k) for k in range(nn)}
units=collections.defaultdict(list)
for k in leaves: units[unit_of[k]].append(k)
ucells={u:sum(len(nodes[k]['cells']) for k in ls) for u,ls in units.items()}
sz=sorted(ucells.values(),reverse=True)
print("UNITS (sets of leaves that can merge with one another): %d; leaves per unit: max %d, units with more than one leaf: %d"%(len(units),max(len(v) for v in units.values()),sum(len(v)>1 for v in units.values())))
print("  cells per unit: largest %d, median %d, smallest %d; the 5 largest hold %d of %d cells"%(sz[0],sz[len(sz)//2],sz[-1],sum(sz[:5]),sum(sz)))
# ONE-WAY LINKS: a unit's overflow runs into the unit that holds its spill leaf. Upstream acts on downstream only.
edges=set(); to_ocean=0
for k,n in enumerate(nodes):
    if not n['cells'] and n['l']<0 and n['r']<0: continue
    u=unit_of[k]
    if u not in units: continue
    if n['spill']<0: to_ocean+=1; continue
    v=unit_of[n['spill']]
    if v!=u and v in units: edges.add((u,v))
down=collections.defaultdict(set); up=collections.defaultdict(set)
for u,v in edges: down[u].add(v); up[v].add(u)
import functools
sys.setrecursionlimit(10000)
@functools.lru_cache(None)
def depth(u): return 1+max((depth(v) for v in down[u]),default=0)
try:
    d=[depth(u) for u in units]
    print("ONE-WAY overflow links between units: %d; units that receive from no other: %d; longest chain of units: %d; chain length histogram %s"%(len(edges),sum(1 for u in units if not up[u]),max(d),dict(sorted(collections.Counter(d).items()))))
except RecursionError:
    print("the overflow links contain a cycle")
# WHERE THE UNITS LIE against a split of the grid into ranks.
cellunit=np.full(nc,-1)
for u,ls in units.items():
    for k in ls:
        for c in nodes[k]['cells']: cellunit[c]=u
def report(name,owner):
    span=collections.defaultdict(set)
    for c in np.nonzero(cellunit>=0)[0]: span[cellunit[c]].add(owner[c])
    inside=[u for u in units if len(span[u])==1]
    cross_e=sum(1 for u,v in edges if not (len(span[u])==1 and len(span[v])==1 and span[u]==span[v]))
    big=max(sum(ucells[u] for u in inside if span[u]=={r}) for r in set(owner))
    print("  %-22s units wholly inside one rank: %3d of %d (%5.1f %% of the cells); overflow links that cross ranks or touch a split unit: %3d of %d; busiest rank holds %d cells of whole units"%(name,len(inside),len(units),100*sum(ucells[u] for u in inside)/sum(sz),cross_e,len(edges),big))
jj,ii=np.divmod(np.arange(nc),NX)
print("SPLITS OF THE GRID (240 rows x 156 columns):")
for n in (4,16,64):
    report("%d strips of rows"%n, jj*n//NY)
    a=int(round(n**0.5)); report("%d x %d blocks"%(a,a), (jj*a//NY)*a+(ii*a//NX))
