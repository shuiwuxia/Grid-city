"""Stage 1: try to break the idea. Crashes close the junction; some cars never send messages.
Both rules are tuned (on separate seeds) to the same collision rate, then compared on 300 fresh runs."""
from gridcity import *
from multiprocessing import Pool
import json,sys
def wilson(p,n,z=1.96):
    c=(p+z*z/2/n)/(1+z*z/n); h=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n); return c-h,c+h
def match(target,d,l,prio,k,**kw):
    lo,hi=np.log(1e-4),0.
    for _ in range(9):
        mid=(lo+hi)/2
        if sim(d,l,np.exp(mid),mode=1,gain=k,prio=prio,seeds=40,s0=50000,**kw)[1]>target: hi=mid
        else: lo=mid
    return float(np.exp((lo+hi)/2))
def job(j):
    name,t,d,l,prio,k,kw=j; a=match(t,d,l,prio,k,**kw); r=sim(d,l,a,mode=1,gain=k,prio=prio,seeds=300,**kw)
    return dict(name=name,target=t,dens=d,loss=l,prio=prio,k=k,**kw,alpha0=a,coll=float(r[1]),grid=float(r[3]),thr=float(r[0]))
# name, collisions per 1000, road fill, message loss, priority (1 = fullest first), extras
S=[("crash",t,d,.6,p,dict(block=60,silent=0.)) for t in (.1,1) for p in (1,0) for d in ((.2,.25,.3,.35,.4) if p else (.15,.2,.25,.3))]
if __name__=="__main__":
    out=[]
    with Pool(2) as P:
        it=P.imap(job,[(n,t,d,l,p,k,kw) for n,t,d,l,p,kw in S for k in (0,6)])
        for a in it:
            b=next(it); out+=[a,b]; ia,ib=wilson(a['grid'],300),wilson(b['grid'],300)
            print(f"{a['name']} {'fullest' if a['prio'] else 'fcfs'} fill {a['dens']} loss {a['loss']} silent {a['silent']} target {a['target']}: gridlock {a['grid']:.1%} [{ia[0]:.0%}-{ia[1]:.0%}] -> {b['grid']:.1%} [{ib[0]:.0%}-{ib[1]:.0%}] {'CLEAR' if ib[1]<ia[0] else 'NOT CLEAR'} coll {a['coll']:.2f}/{b['coll']:.2f} flow {a['thr']:.2f}/{b['thr']:.2f}",flush=True)
            json.dump(out,open('stage1_results.json','w'))
    print("done")
