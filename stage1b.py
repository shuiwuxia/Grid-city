"""Stage 1b. (A) where do crashes happen? (B) at what crash-blocking time does the best rule flip?
Tuning seeds and test seeds are both new: none were used in Stage 1."""
from stage1 import wilson
from gridcity import *
from multiprocessing import Pool
import json
RT,RS=700000,900000
def match(t,d,l,p,k,b):
    lo,hi=np.log(1e-4),0.
    for _ in range(9):
        m=(lo+hi)/2
        if sim(d,l,np.exp(m),mode=1,gain=k,prio=p,seeds=40,s0=RT,block=b)[1]>t: hi=m
        else: lo=m
    return float(np.exp((lo+hi)/2))
def job(j):
    p,d,b,k=j; a=match(1,d,.6,p,k,b); W=np.zeros((2,9)); A=np.zeros(4); S=[]
    for s in range(300):
        st,_,_,_,w,f=run(5,8,4,d,.6,a,1,k,.5,p,3000,RS+s,CT,S1,S0,B1,B0,DX,DY,b,0.); W+=w; A+=f; S.append(st)
    S=np.array(S).mean(0)
    return dict(prio=p,dens=d,block=b,k=k,alpha0=a,grid=float(S[3]),coll=float(1000*S[1]/S[0]),flow=float(S[0]),where=W.tolist(),after=A.tolist())
J=[(1,.35,b,k) for b in (0,2,4,6,8,10,15,30) for k in (-3,0,6)]+[(0,.25,b,k) for b in (0,4,8,15,30) for k in (-3,0,6)]
if __name__=="__main__":
    out=[]
    with Pool(2) as P:
        for a in P.imap(job,J):
            out.append(a); lo,hi=wilson(a['grid'],300); W=np.array(a['where']); A=a['after']
            busy=lambda i: W[i,5:].sum()/W[i].sum()
            print(f"{'fullest' if a['prio'] else 'fcfs'} block {a['block']:>2} k {a['k']:>2}: grid {a['grid']:.1%} [{lo:.0%}-{hi:.0%}] coll {a['coll']:.2f} flow {a['flow']:.2f} | road>=5/8 full: {busy(0):.0%} of crossings, {busy(1):.0%} of crashed cars | within 50 of last crash: {A[1]/A[0]:.0%} of crossings {A[3]/A[2]:.0%} of crashes",flush=True)
            json.dump(out,open('stage1b.json','w'))
    print("done")
