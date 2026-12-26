"""Stage 1b: why does the rule fail with crashes? Vary how long a crash blocks the junction.
k<0 = more caution on full roads, 0 = same risk for all, k>0 = more risk on full roads.
All tuned to 1 collision per 1,000 crossings; 60% message loss; fullest road first."""
from stage1 import *
J=[("why",1,.35,.6,1,k,dict(block=b,silent=0.)) for b in (0,5,15,30,60) for k in (-3,0,6)]
J+=[("why",1,d,.6,1,-3,dict(block=60,silent=0.)) for d in (.25,.3)]
if __name__=="__main__":
    out=[]
    with Pool(2) as P:
        for a in P.imap(job,J):
            out.append(a); lo,hi=wilson(a['grid'],300)
            print(f"block {a['block']:>2} fill {a['dens']} k {a['k']:>2}: gridlock {a['grid']:.1%} [{lo:.0%}-{hi:.0%}] coll {a['coll']:.2f} flow {a['thr']:.2f}",flush=True)
            json.dump(out,open('stage1_why.json','w'))
    print("done")
