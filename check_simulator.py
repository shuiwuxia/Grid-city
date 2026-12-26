"""Stage 0: is the simulator doing what we think it does?"""
from gridcity import *
def show(name,ok,note=""): print(("PASS " if ok else "FAIL ")+name+("  | "+note if note else "")); return ok
R=[]
def full(seed,**k):
    p=dict(dens=.3,loss=.3,alpha=.05,mode=0,gain=0.,mu=.5,prio=0,N=5,C=8,TT=4,T=3000,block=0,silent=0.); p.update(k)
    return run(p['N'],p['C'],p['TT'],p['dens'],p['loss'],p['alpha'],p['mode'],p['gain'],p['mu'],p['prio'],p['T'],seed,CT,S1,S0,B1,B0,DX,DY,p['block'],p['silent'])
# 1-2 bookkeeping
b=np.zeros(3,int)
for d in (.1,.3,.5,.9):
    for pr in (0,1):
        for md in (0,1,2,3):
            for s in range(5): b+=full(s,dens=d,prio=pr,mode=md,gain=6. if md==1 else 0.,alpha=.2)[3]
R+=[show("no car vanishes or appears",b[0]==0,"160 runs, checked every step"),show("no road overfills",b[1]==0)]
# 3 conflict table against independent geometry: paths are chords between 8 lane ends round the junction
IN={0:1,1:7,2:5,3:3}; OUT={0:4,1:2,2:0,3:6}   # numbered anticlockwise from the south edge, west lane
def cross(a,b,c,d):
    if b==d: return True
    lo,hi=min(a,b),max(a,b); return (lo<c<hi)!=(lo<d<hi)
bad=0
for d in (1,2,3):
    for a in range(3):
        for c in range(3):
            t=lambda h,m:OUT[(h+[1,0,3][m])%4]
            bad+= cross(IN[0],t(0,a),IN[d],t(d,c))!=CT[d,a,c]
R.append(show("conflict table matches road geometry",bad==0,f"{bad} of 27 wrong"))
# 4 worst-case caution must never collide
c=sum(full(s,mode=2,dens=.2)[0][1] for s in range(50)); R.append(show("full caution gives zero collisions",c==0))
# 5 coverage on fresh data
for ok,S in ((True,S1),(False,S0)):
    t=calib(50000,ok,B1,B0,77); cov=(t<=quant(S,.05)).mean()
    R.append(show(f"95% sets cover 95% (message {'received' if ok else 'lost'})",abs(cov-.95)<.006,f"{cov:.3f}"))
# 6 every reported gridlock is a real one: each front car's exit road is full
locked=wrong=0
for s in range(100):
    st,n,mv,*_=full(s)
    if st[3]:
        locked+=1
        for x in range(5):
            for y in range(5):
                for h in range(4):
                    if n[x,y,h]:
                        g=(h+[1,0,3][mv[x,y,h,0]])%4
                        wrong+= n[(x+DX[g])%5,(y+DY[g])%5,g]<8
R.append(show("gridlock means every front car's exit is full",wrong==0 and locked>0,f"{locked} locked cities, {wrong} exceptions"))
# 7 same seed, same city
R.append(show("same seed gives same result",full(3)[0]==full(3)[0]))
# 8 however much risk is allowed, a car must still avoid the single most likely turn
R.append(show("sets are never empty",all(full(s,alpha=.99)[0][:2]==full(s,mode=3)[0][:2] for s in range(20)),"alpha .99 behaves like trusting the best guess"))
# 9 crashes: a closed junction lets nobody through
b=np.zeros(3,int); hit=0
for s in range(40):
    st,_,_,v,*_=full(s,alpha=.3,block=30,silent=.5,dens=.2); b+=v; hit+=st[1]>0
R.append(show("nobody crosses a closed junction",b.sum()==0 and hit>0,f"crashes happened in {hit} of 40 runs"))
# 10 silent cars: everyone silent must equal every message lost
R.append(show("all cars silent = all messages lost",abs(sim(.2,0.,.05,silent=1.,seeds=100)[1]-sim(.2,1.,.05,seeds=100)[1])<.35))
print(f"{sum(R)}/{len(R)} passed")
