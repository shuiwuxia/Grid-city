"""Grid-city pilot: decentralised cars, lossy intent messages, conformal intent sets.
Torus of N x N four-way junctions. Each approach is a FIFO road holding C cars.
Movement 0=right 1=straight 2=left. One step = one crossing slot."""
import numpy as np
from numba import njit
DX=np.array([0,1,0,-1]); DY=np.array([1,0,-1,0])   # heading N,E,S,W

def conflict_table():
    # c[d,mi,mj]: heading i conflicts with heading j=(i+d)%4
    c=np.ones((4,3,3),np.bool_)
    def dest(h,m): return (h+[1,0,3][m])%4
    for d in (1,2,3):
        for a in range(3):
            for b in range(3):
                same=dest(0,a)==dest(d,b)
                if same: r=True
                elif a==0 or b==0: r=False
                elif d==2: r=(a==2)!=(b==2)       # opposite: left vs straight
                else: r=True
                c[d,a,b]=r
    return c
CT=conflict_table()

@njit
def probs(m,ok,beta_ok,beta_lost,out):
    b=beta_ok if ok else beta_lost
    s=0.
    for k in range(3):
        out[k]=np.exp((b if k==m else 0.)+np.random.normal()); s+=out[k]
    for k in range(3): out[k]/=s

@njit
def calib(n,ok,b1,b0,seed):
    np.random.seed(seed); p=np.zeros(3); s=np.empty(n)
    for i in range(n):
        m=np.random.randint(3); probs(m,ok,b1,b0,p); s[i]=1-p[m]
    return np.sort(s)

@njit
def quant(s,a):
    n=len(s); k=int(np.ceil((n+1)*(1-a)))
    return 1.0 if k>n else s[k-1]

@njit
def run(N,C,TT,dens,loss,alpha0,mode,gain,mu,prio,T,seed,CT,s1,s0,b1,b0,DX,DY,block=0,silent=0.):
    """mode 0 uniform alpha; 1 alpha weighted by exp(gain*(occupancy-mu)); 2 full sets (robust); 3 argmax
    prio 0 = first come first served; 1 = fullest road first
    block: steps a junction stays closed after a crash; silent: share of cars that never send messages"""
    np.random.seed(seed)
    # queue q[x,y,h] = cars heading h arriving at junction x,y
    mv=np.zeros((N,N,4,C),np.int64); rdy=np.zeros((N,N,4,C),np.int64); mute=np.zeros((N,N,4,C),np.bool_); n=np.zeros((N,N,4),np.int64)
    tot=int(dens*4*N*N*C); k=0
    while k<tot:
        x=np.random.randint(N);y=np.random.randint(N);h=np.random.randint(4)
        if n[x,y,h]<C:
            i=n[x,y,h]; mv[x,y,h,i]=np.random.randint(3); rdy[x,y,h,i]=0; n[x,y,h]+=1;k+=1
            if silent>0: mute[x,y,h,i]=np.random.random()<silent
    closed=np.zeros((N,N),np.int64); bad=np.zeros(3,np.int64); cross=0;coll=0;asum=0.;acnt=0;last=0;late=0
    where=np.zeros((2,C+1)); after=np.zeros(4)   # where crashes happen; crashes soon after an earlier crash
    p=np.zeros(3)
    go=np.zeros(4,np.bool_)
    for t in range(1,T+1):
        n0=n.copy(); moved=0
        for x in range(N):
            for y in range(N):
                go[:]=False
                act=np.zeros(4,np.bool_)
                for h in range(4):
                    if n0[x,y,h]>0 and rdy[x,y,h,0]<=t and t>closed[x,y]:
                        m=mv[x,y,h,0]; g=(h+(1 if m==0 else 0 if m==1 else 3))%4
                        act[h]= n0[(x+DX[g])%N,(y+DY[g])%N,g]<C   # exit judged at start of step
                key=np.zeros(4)
                for h in range(4):
                    if act[h]:
                        key[h]=(rdy[x,y,h,0] if prio==0 else -n0[x,y,h])+0.01*np.random.random()
                for h in range(4):
                    if not act[h]: continue
                    safe=True; mi=mv[x,y,h,0]
                    a=alpha0
                    if mode==1:
                        a=min(0.5,alpha0*np.exp(gain*(n0[x,y,h]/C-mu)))
                    used=False
                    for j in range(4):
                        if j==h or not act[j] or key[j]>key[h]: continue
                        used=True
                        ok=np.random.random()>loss and not mute[x,y,j,0]
                        mj=mv[x,y,j,0]
                        probs(mj,ok,b1,b0,p)
                        d=(j-h)%4
                        if mode==3:
                            if CT[d,mi,np.argmax(p)]: safe=False
                        else:
                            q=1.0 if mode==2 else quant(s1 if ok else s0,a)
                            top=np.argmax(p)      # never empty: always keep the most likely turn
                            for c in range(3):
                                if (1-p[c]<=q or c==top) and CT[d,mi,c]: safe=False
                    if used: asum+=a; acnt+=1
                    go[h]=safe
                did=np.full(4,-1); was=closed[x,y]
                for h in range(4):
                    if go[h]:
                        m=mv[x,y,h,0]; g=(h+(1 if m==0 else 0 if m==1 else 3))%4
                        X=(x+DX[g])%N;Y=(y+DY[g])%N
                        if n[X,Y,g]>=C: go[h]=False; continue
                        did[h]=m; q0=mute[x,y,h,0]
                        if t<=closed[x,y]: bad[2]+=1   # moved through a closed junction
                        for i in range(n[x,y,h]-1):
                            mv[x,y,h,i]=mv[x,y,h,i+1]; mute[x,y,h,i]=mute[x,y,h,i+1]; rdy[x,y,h,i]=rdy[x,y,h,i+1]
                        n[x,y,h]-=1
                        if n[x,y,h]>0: rdy[x,y,h,0]=max(rdy[x,y,h,0],t+1)
                        i=n[X,Y,g]; mv[X,Y,g,i]=np.random.randint(3); rdy[X,Y,g,i]=t+TT; mute[X,Y,g,i]=q0; n[X,Y,g]+=1
                        cross+=1; moved+=1; where[0,n0[x,y,h]]+=1; after[0]+=1
                        if closed[x,y]>0 and t-closed[x,y]<=50: after[1]+=1
                for h in range(4):      # two moving cars whose paths conflict = one collision
                    for j in range(h+1,4):
                        if did[h]>=0 and did[j]>=0 and CT[(j-h)%4,did[h],did[j]]:
                            coll+=1; closed[x,y]=t+block
                            where[1,n0[x,y,h]]+=1; where[1,n0[x,y,j]]+=1; after[2]+=1
                            if was>0 and t-was<=50: after[3]+=1
        if n.sum()!=tot: bad[0]+=1            # a car vanished or appeared
        if n.max()>C or n.min()<0: bad[1]+=1  # a road overfilled
        if moved: last=t
        if t-last>150: break
        if t>T-200: late+=moved
    return (cross/T/(N*N), coll/T/(N*N), asum/max(acnt,1), 1.0 if t-last>100 else 0., late/200/(N*N)), n, mv, bad, where, after

B1,B0=6.0,1.5
S1=calib(20000,True,B1,B0,1); S0=calib(20000,False,B1,B0,2)
def sim(dens=.5,loss=.3,alpha=.05,mode=0,gain=0.,mu=.5,prio=0,N=5,C=8,TT=4,T=3000,seeds=20,s0=0,block=0,silent=0.):
    r=np.array([run(N,C,TT,dens,loss,alpha,mode,gain,mu,prio,T,s0+s,CT,S1,S0,B1,B0,DX,DY,block,silent)[0] for s in range(seeds)])
    m=r.mean(0); m[1]=1000*m[1]/max(m[0],1e-9)   # pooled collisions per 1000 crossings
    return m   # throughput/junction/step, collisions per 1000 crossings, mean alpha, gridlock frac, late throughput
