import collections, sys
rows=[]
for l in open(sys.argv[1], errors='replace'):
    if not l.startswith('LAKECELL'): continue
    try: rows.append({k:float(v) for k,v in (x.split('=') for x in l.split()[1:])})
    except ValueError: pass
by=collections.defaultdict(list)
for r in rows: by[int(r['call'])].append(r)
out=[]
for c,rs in by.items():
    dry=[r for r in rs if r['eq_rate']<=r['land']*(1+1e-12)]
    part=[r for r in rs if r['land']*(1+1e-12)<r['eq_rate']<r['open']*(1-1e-12)]
    mis=sum(r['land']*(1-r['ramp'])*r['area'] for r in dry)
    ev=sum(r['final_rate']*r['area'] for r in rs)
    out.append((c,int(rs[0]['step']),len(rs),len(dry),len(part),sum(1 for r in dry if r['ramp']<1),mis,ev,mis/ev if ev else 0))
print(sys.argv[1],': calls',len(out),' calls with a dry candidate cell whose ramp A < 1:',sum(1 for o in out if o[5]>0))
print(" call step cells dry partial dryA<1  budgeted-not-charged m^3  evaporation charged m^3  ratio")
for o in sorted(out,key=lambda o:-o[6])[:4]+[out[-1]]: print(" %4d %4d %5d %4d %4d %5d   %.4e   %.4e   %.3e"%o)
