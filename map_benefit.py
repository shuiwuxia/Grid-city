"""Where does queue-aware risk really help? Matched collision targets x message loss x priority rule."""
from gridcity import *
from multiprocessing import Pool
import json
def match(target,d,l,prio,g):
    lo,hi=np.log(1e-4),np.log(1.0)
    for _ in range(9):
        mid=(lo+hi)/2
        c=sim(d,l,np.exp(mid),mode=1,gain=g,prio=prio,seeds=30,s0=50000)[1]
        if c>target: hi=mid
        else: lo=mid
    return float(np.exp((lo+hi)/2))
def job(j):
    t,d,l,prio,g=j; a=match(t,d,l,prio,g); r=sim(d,l,a,mode=1,gain=g,prio=prio,seeds=200)
    return dict(target=t,dens=d,loss=l,prio=prio,k=g,alpha0=a,coll=float(r[1]),grid=float(r[3]),thr=float(r[0]))
if __name__=="__main__":
    J=[(t,d,l,p,g) for p,d in ((0,.3),(1,.4)) for l in (.3,.6,.8) for t in (1,5) for g in (0,6)]
    with Pool(2) as p: R=p.map(job,J,chunksize=1)
    json.dump(R,open('map_benefit.json','w'))
    for a,b in zip(R[::2],R[1::2]):
        print(f"{'fullest-first' if a['prio'] else 'first-come'} loss {a['loss']} target {a['target']}: gridlock {a['grid']:.1%} -> {b['grid']:.1%}  collisions {a['coll']:.2f} / {b['coll']:.2f}")
