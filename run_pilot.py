from gridcity import *
import time,json
from multiprocessing import Pool
def match(target,d,l,prio,g,**k):
    lo,hi=np.log(1e-3),np.log(.6)
    for _ in range(8):
        mid=(lo+hi)/2
        c=sim(d,l,np.exp(mid),mode=1,gain=g,prio=prio,seeds=30,s0=50000,**k)[1]
        if c>target: hi=mid
        else: lo=mid
    return float(np.exp((lo+hi)/2))
def job(j):
    tag,d,l,prio,g,k=j
    a=match(15,d,l,prio,g,**k); r=sim(d,l,a,mode=1,gain=g,prio=prio,seeds=100,**k)
    out=dict(tag=tag,d=d,l=l,prio=prio,g=g,k=k,a=a,thr=r[0],coll=r[1],ma=r[2],grid=r[3]); print({x:(round(v,3) if isinstance(v,float) else v) for x,v in out.items()},flush=True)
    return out
J=[("fcfs",d,.3,0,g,{}) for d in (.225,.25,.275,.3,.325,.35) for g in (0,6)]
J+=[("fcfsL8",d,.8,0,g,{}) for d in (.25,.3) for g in (0,6)]
J+=[("LQ",d,.3,1,g,{}) for d in (.35,.4,.45) for g in (-3,0,3,6)]
J+=[("LQ8",d,.8,1,g,{}) for d in (.35,.4) for g in (0,3,6)]
J+=[("N8",.275,.3,0,g,dict(N=8)) for g in (0,6)]+[("C12",.3,.3,0,g,dict(C=12)) for g in (0,6)]
if __name__=="__main__":
    t=time.time()
    with Pool(2) as p: R=list(p.imap_unordered(job,J))
    # the caution trap: one fixed alpha for every car (0 = full worst-case caution)
    for a in (0,.02,.05,.1,.2,.4):
        r=sim(.275,.3,a,mode=2 if a==0 else 0,seeds=100)
        R.append(dict(tag='trap',a=a,coll=r[1],grid=r[3])); print('trap',a,round(r[1],1),round(r[3],2))
    json.dump(R,open('pilot_results.json','w'),default=float); print(time.time()-t)
