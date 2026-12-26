"""Stage 5: the side-by-side animation.   python make_demo.py   ->   demo.html

In each scenario three cities start with exactly the same cars in the same places; only the rule differs.
The city shown is the FIRST test city in which every rule does what it usually does (locks if it locked
more than half of the 300 Stage 4 cities, flows otherwise). It is not picked for looks.
"""
import base64, json, os, sys
from multiprocessing import Pool, cpu_count
import numpy as np
from gridcity3 import City, DX, DY
from stage4 import CITIES, FILE, QUICK, TARGET, TUNE, CALIB, our_k

SCENARIOS = [
    dict(title="Crashes block the road for 20 steps", city="main city", block=20,
         rules=[(6.0, "Always more risk on full roads"), (0.0, "Same risk everywhere"), (our_k(20), "Our rule: less risk on full roads here")]),
    dict(title="Crashes clear in 1 step", city="good links, 60% silent cars", block=1,
         rules=[(-3.0, "Always less risk on full roads"), (0.0, "Same risk everywhere"), (our_k(1), "Our rule: more risk on full roads here")]),
]
LOOK = 200              # how many test cities to search for a typical one


def prepare(j):
    """Repeat the Stage 4 tuning exactly, then see which test cities lock."""
    s, k = j
    c = City(**CITIES[s["city"]][0]); tune = range(600000, 600000 + TUNE)
    a = c.match(TARGET, k, s["block"], tune)
    for r in range(3):
        c.calibrate_driving(a, k, s["block"], range(700000 + 1000 * r, 700000 + 1000 * r + CALIB))
        a = c.match(TARGET, k, s["block"], tune)
    return a, c.S, c.L, [bool(c.one(800000 + i, a, k, s["block"])[2]) for i in range(LOOK)]


def record(s, k, a, S, L, seed):
    c = City(**CITIES[s["city"]][0]); c.S, c.L = S, L; N = c.w["N"]
    rec = np.zeros((3001, N, N), np.uint8)
    cross, coll, locked, _, _, n_end, _, _ = c.one(seed, a, k, s["block"], rec=rec)
    # work back from the final queues to the starting queues
    start = n_end.copy(); crashes = []
    for t, x, y in np.argwhere(rec):
        moves = []
        for h in range(4):
            m = (rec[t, x, y] >> (2 * h)) & 3
            if m:
                g = (h + [1, 0, 3][m - 1]) % 4
                start[x, y, h] += 1; start[(x + DX[g]) % N, (y + DY[g]) % N, g] -= 1; moves.append((h, int(m) - 1))
        from gridcity import CT
        if any(CT[(b[0] - p[0]) % 4, p[1], b[1]] for i, p in enumerate(moves) for b in moves[i + 1:]):
            crashes.append([int(t), int(x * N + y)])
    last = int(np.argwhere(rec)[-1][0])
    assert start.min() >= 0 and start.sum() == n_end.sum(), "the recording does not add up"
    return dict(start=start.ravel().tolist(), crashes=crashes, locked=bool(locked), end=last, N=N,
                moves=base64.b64encode(rec[:last + 1].tobytes()).decode())


def main():
    if not os.path.exists(FILE): raise SystemExit(f"{FILE} not found: run stage4.py first.")
    old = {(r["city"], r["block"], r["k"]): r for r in json.load(open(FILE))}
    jobs = [(s, k) for s in SCENARIOS for k, _ in s["rules"]]
    print("Repeating the Stage 4 tuning for 6 settings...", flush=True)
    with Pool(max(1, min(cpu_count() - 1, 6))) as pool: ready = pool.map(prepare, jobs, chunksize=1)
    same = all(abs(r[0] / old[s["city"], s["block"], k]["alpha0"] - 1) < 1e-6 for (s, k), r in zip(jobs, ready))
    print("tuning matches Stage 4:", "YES" if same else "NO (tell Claude)")
    out = []
    for i, s in enumerate(SCENARIOS):
        mine = ready[3 * i:3 * i + 3]; rates = [old[s["city"], s["block"], k]["gridlock"] for k, _ in s["rules"]]
        fits = [j for j in range(LOOK) if all(r[3][j] == (g > 0.5) for r, g in zip(mine, rates))]
        if not fits: raise SystemExit(f"no typical city found for: {s['title']}")
        seed = 800000 + fits[0]
        print(f"{s['title']}: city {seed} ({len(fits)} of {LOOK} cities behave typically for all three rules)")
        panels = [dict(record(s, k, r[0], r[1], r[2], seed), name=name, rate=g) for (k, name), r, g in zip(s["rules"], mine, rates)]
        out.append(dict(title=s["title"], block=s["block"], city=s["city"], seed=seed, panels=panels))
        for p in panels: print(f"   {p['name']:<42} {'locks at step ' + str(p['end'] + 1) if p['locked'] else 'keeps flowing'}, {len(p['crashes'])} crashes")
    data = dict(scenarios=out, quick=QUICK)
    with open("demo.html", "w", encoding="utf-8") as f: f.write(PAGE.replace("__DATA__", json.dumps(data)))
    print("saved demo.html: double-click it to open")


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>When should self-driving cars take more risk?</title><style>
*{box-sizing:border-box}body{margin:0;background:#fff;color:#191919;font:16px/1.45 "Segoe UI",system-ui,sans-serif}
main{max-width:1280px;margin:auto;padding:20px 24px}h1{font-size:25px;margin:0 0 12px;letter-spacing:-.01em}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:0 0 14px}
button{font:inherit;padding:7px 14px;border:1px solid #c9c9c9;background:#fff;color:#191919;border-radius:6px;cursor:pointer}
button:hover{background:#f3f3f3}button[aria-pressed=true]{background:#191919;color:#fff;border-color:#191919}
button:focus-visible,input:focus-visible{outline:3px solid #257de0;outline-offset:2px}
input[type=range]{flex:1;min-width:160px;accent-color:#257de0}#step{min-width:96px;font-variant-numeric:tabular-nums}
.row{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:22px}@media(max-width:800px){.row{grid-template-columns:1fr}}
h2{font-size:17px;margin:0;min-height:26px}.ours h2{color:#1b64be}canvas{width:100%;display:block;margin:6px 0}
.state{font-weight:600;font-size:18px}.lock{color:#b92526}.nums{color:#555;font-size:14.5px;font-variant-numeric:tabular-nums}
.key{display:flex;flex-wrap:wrap;gap:6px 22px;color:#555;font-size:14.5px;margin:14px 0 0}.key i{display:inline-block;width:14px;height:14px;margin-right:6px;vertical-align:-2px;border-radius:3px}
.warn{background:#fff0d0;padding:8px 12px;border-radius:6px}p{margin:10px 0 0;color:#555;font-size:14.5px;max-width:95ch}
</style></head><body><main><h1>When should self-driving cars take more risk?</h1><div id="quick"></div>
<div class="bar" id="tabs"></div><div class="row" id="row"></div>
<div class="bar" style="margin-top:14px"><button id="play">Play</button><button id="again">Restart</button>
<input type="range" id="seek" min="0" value="0" aria-label="Step"><span id="step"></span><span id="speeds" class="bar" style="margin:0"></span></div>
<div class="key"><span><i style="background:#3c4650"></i>car</span><span><i style="background:#f6b9b4"></i>completely full road</span><span><i style="background:#dc3c3d"></i>junction blocked by a crash</span></div>
<p id="note"></p></main><script>
const D=__DATA__,DX=[0,1,0,-1],DY=[1,0,-1,0],TURN=[1,0,3],C=8,$=i=>document.getElementById(i);
let sc=0,t=0,frac=0,playing=false,speed=20,P=[],prev=0;
if(D.quick)$('quick').innerHTML='<p class="warn">Test build: not real results.</p>';
class Panel{
 constructor(d,el){this.d=d;this.cv=el.querySelector('canvas');this.st=el.querySelector('.state');this.nu=el.querySelector('.nums');
  this.b=Uint8Array.from(atob(d.moves),c=>c.charCodeAt(0));this.size();this.reset()}
 size(){const w=this.cv.clientWidth||360,r=window.devicePixelRatio||1;this.cv.width=this.cv.height=w*r;this.cv.style.height=w+'px';this.w=w;this.r=r;this.s=w/(this.d.N+1)}
 reset(){const N=this.d.N;this.t=0;this.cross=0;this.q=[];let id=0;this.pos=[];this.shut=new Int32Array(N*N);this.ci=0;this.crash=0;
  for(let i=0;i<N*N*4;i++){const a=[];for(let j=0;j<this.d.start[i];j++)a.push(id++);this.q.push(a)}this.settle()}
 J(x,y){return[(x+1)*this.s,(this.d.N-y)*this.s]}
 slot(x,y,h,i){const s=this.s,[a,b]=this.J(x,y),g=s*.17+(i+.5)*s*.66/C,o=s*.075;return[a-DX[h]*g+DY[h]*o,b+DY[h]*g+DX[h]*o]}
 each(f){const N=this.d.N;for(let x=0;x<N;x++)for(let y=0;y<N;y++)for(let h=0;h<4;h++)f(this.q[(x*N+y)*4+h],x,y,h)}
 settle(){this.each((q,x,y,h)=>q.forEach((c,i)=>this.pos[c]=[...this.slot(x,y,h,i),h]))}
 step(){const N=this.d.N;this.t++;if(this.t<=this.d.end)for(let x=0;x<N;x++)for(let y=0;y<N;y++){const v=this.b[(this.t*N+x)*N+y];if(!v)continue;
   for(let h=0;h<4;h++){const m=(v>>(2*h))&3;if(!m)continue;const g=(h+TURN[m-1])%4,X=(x+DX[g]+N)%N,Y=(y+DY[g]+N)%N,c=this.q[(x*N+y)*4+h].shift();
    this.q[(X*N+Y)*4+g].push(c);const[a,b]=this.J(X,Y),o=this.s*.075;this.pos[c]=[a-DX[g]*this.s+DY[g]*o,b+DY[g]*this.s+DX[g]*o,g];this.cross++}}
  while(this.ci<this.d.crashes.length&&this.d.crashes[this.ci][0]<=this.t){const[k,j]=this.d.crashes[this.ci++];this.shut[j]=k+D.scenarios[sc].block;this.crash++}}
 ease(e){this.each((q,x,y,h)=>q.forEach((c,i)=>{const p=this.pos[c],[a,b]=this.slot(x,y,h,i);p[0]+=(a-p[0])*e;p[1]+=(b-p[1])*e}))}
 draw(){const g=this.cv.getContext('2d'),s=this.s,N=this.d.N,w=this.w,rw=s*.32;g.setTransform(this.r,0,0,this.r,0,0);g.clearRect(0,0,w,w);
  g.fillStyle='#e9ebed';for(let i=1;i<=N;i++){g.fillRect(i*s-rw/2,0,rw,w);g.fillRect(0,i*s-rw/2,w,rw)}
  this.each((q,x,y,h)=>{if(q.length<C)return;const[a,b]=this.J(x,y);g.fillStyle='#f6b9b4';const u=s*.16,v=s*.84,k=rw/2;
   if(h==0)g.fillRect(a,b+u,k,v-u);if(h==2)g.fillRect(a-k,b-v,k,v-u);if(h==1)g.fillRect(a-v,b,v-u,k);if(h==3)g.fillRect(a+u,b-k,v-u,k)});
  for(let x=0;x<N;x++)for(let y=0;y<N;y++){if(this.shut[x*N+y]<this.t||!this.shut[x*N+y])continue;const[a,b]=this.J(x,y),k=rw/2;g.fillStyle='#dc3c3d';g.fillRect(a-k,b-k,rw,rw);
   g.strokeStyle='#fff';g.lineWidth=Math.max(1.5,s*.03);g.beginPath();g.moveTo(a-k*.5,b-k*.5);g.lineTo(a+k*.5,b+k*.5);g.moveTo(a+k*.5,b-k*.5);g.lineTo(a-k*.5,b+k*.5);g.stroke()}
  g.fillStyle='#3c4650';const L=s*.062,W=s*.075;for(const p of this.pos){const v=p[2]%2==0;g.fillRect(p[0]-(v?W:L)/2,p[1]-(v?L:W)/2,v?W:L,v?L:W)}
  const lk=this.d.locked&&this.t>this.d.end;this.st.textContent=lk?'Locked since step '+(this.d.end+1):'Flowing';this.st.className='state'+(lk?' lock':'');
  this.nu.textContent=this.cross.toLocaleString('en')+' junction crossings, '+this.crash+' crashes. Locked in '+Math.round(this.d.rate*100)+'% of test cities.'}
}
const maxT=()=>Math.min(3000,Math.max(...P.map(p=>p.d.locked?p.d.end+60:p.d.end)));
function show(){P.forEach(p=>p.draw());$('seek').value=t;$('step').textContent='Step '+t}
function go(n){n=Math.max(0,Math.min(n,maxT()));if(n<t)P.forEach(p=>p.reset());const from=n<t?0:t;for(let i=from;i<n;i++)P.forEach(p=>p.step());P.forEach(p=>p.settle());t=n;show()}
function play(b){playing=b;$('play').textContent=b?'Pause':'Play'}
function load(i){sc=i;t=0;play(false);const s=D.scenarios[i];[...$('tabs').children].forEach((b,j)=>b.setAttribute('aria-pressed',j==i));
 $('row').innerHTML='';P=s.panels.map((d,j)=>{const e=document.createElement('section');if(j==2)e.className='ours';e.innerHTML='<h2></h2><canvas role="img"></canvas><div class="state" aria-live="polite"></div><div class="nums"></div>';
  e.querySelector('h2').textContent=d.name;e.querySelector('canvas').setAttribute('aria-label','City map: '+d.name);$('row').append(e);return new Panel(d,e)});
 $('seek').max=maxT();$('note').textContent='All three cities start with the same cars in the same places, and each rule is tuned to about 1 collision per 1,000 crossings. Shown: the first test city where every rule does what it usually does (number '+s.seed+', '+s.city+'). Cars that leave one edge return on the opposite edge.';show()}
D.scenarios.forEach((s,i)=>{const b=document.createElement('button');b.textContent=s.title;b.onclick=()=>load(i);$('tabs').append(b)});
[[8,'Slow'],[20,'Normal'],[80,'Fast']].forEach(([v,n])=>{const b=document.createElement('button');b.textContent=n;b.setAttribute('aria-pressed',v==speed);b.onclick=()=>{speed=v;[...$('speeds').children].forEach(c=>c.setAttribute('aria-pressed',c==b))};$('speeds').append(b)});
$('play').onclick=()=>{if(!playing&&t>=maxT())go(0);play(!playing)};$('again').onclick=()=>{go(0);play(true)};$('seek').oninput=e=>go(+e.target.value);
addEventListener('resize',()=>{P.forEach(p=>{p.size();p.settle()});show()});
function tick(now){const dt=Math.min(.1,(now-prev)/1000);prev=now;if(playing){frac+=dt*speed;let n=0;while(frac>=1&&t<maxT()){P.forEach(p=>p.step());t++;frac--;n++}if(t>=maxT()){play(false);frac=0}
 P.forEach(p=>p.ease(1-Math.pow(.6,dt*speed)));show()}requestAnimationFrame(tick)}
load(0);requestAnimationFrame(tick);
</script></body></html>"""

if __name__ == "__main__":
    main()
