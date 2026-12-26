"""Stage 0: watch one junction decide, step by step.
Change SEED, ALPHA or the cars below and run again."""
from gridcity import *
SEED=4; ALPHA=.05
MOVE=['right','straight','left']; HEAD=['north','east','south','west']
# heading, true movement, message received?, in order of arrival (first = highest priority)
CARS=[('north','straight',True),('west','left',False),('south','straight',True)]

@njit
def seed(s): np.random.seed(s)
seed(SEED); p=np.zeros(3)
print(f"alpha = {ALPHA}: each prediction may miss the truth {ALPHA:.0%} of the time\n")
going=[]
for i,(h,m,_) in enumerate(CARS):
    print(f"Car {i+1}: heading {h}, wants to go {m}")
    H,M=HEAD.index(h),MOVE.index(m); ok=True
    if i==0: print("   first to arrive, nobody to yield to")
    for j in range(i):
        hj,mj,got=CARS[j]
        probs(MOVE.index(mj),got,B1,B0,p)
        q=quant(S1 if got else S0,ALPHA)
        S=[k for k in range(3) if 1-p[k]<=q or k==np.argmax(p)]   # never empty
        clash=[MOVE[k] for k in S if CT[(HEAD.index(hj)-H)%4,M,k]]
        print(f"   looks at car {j+1} (message {'received' if got else 'LOST'})")
        print("      chances: "+", ".join(f"{MOVE[k]} {p[k]:.0%}" for k in range(3)))
        print(f"      cannot rule out: {', '.join(MOVE[k] for k in S)}")
        print(f"      would clash with: {', '.join(clash) or 'none'}")
        ok&=not clash
    print("   -> "+("ENTER" if ok else "YIELD")+"\n")
    if ok: going.append((H,M))
c=sum(bool(CT[(b[0]-a[0])%4,a[1],b[1]]) for x,a in enumerate(going) for b in going[x+1:])
print(f"{len(going)} cars move, {c} collisions")
