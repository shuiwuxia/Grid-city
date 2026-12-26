"""Error checks for the Stage 3 city. Run this before stage3.py."""
from gridcity3 import *

results = []
def check(name, ok, note=""):
    results.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name + (f"  | {note}" if note else ""))

c = City()
bad = np.zeros(3, int); crashes = 0
for s in range(40):
    r = c.one(s, 0.3, 6, 30); bad += r[4]; crashes += r[1]
check("no car vanishes, no road overfills, closed junctions stay closed", bad.sum() == 0 and crashes > 0, f"{crashes} crashes tested")

X, y, age = make_cars(500, 5, seed=9)
mine, out = np.empty((len(y), 3)), np.zeros(3)
for i, r in enumerate(X):
    said = int(r[5:8].argmax()) if r[5:8].sum() else -1
    predict(int(r[0] - r[1]), r[2], bool(r[3]), r[4], said, int(age[i]), c.coef, c.inter, out); mine[i] = out
gap = abs(mine - c.sk.predict_proba(X)).max()
check("the city uses exactly the Stage 2 model", gap < 1e-9, f"largest difference {gap:.1e}")

# the city's clue generator must behave like drivers.py
seed_rng(1); rng = np.random.default_rng(1); mine = []
for i in range(40000):
    t = rng.integers(3); u = 0.5 if rng.random() < 0.25 else 0.95
    sg, sp, la, sd, ag = draw_clues(t, u, rng.normal() * 0.2, rng.normal() * 1.2, rng.random() < 0.2, 0.6)
    mine.append((t, sg == 1 - t, sp, la, sd == t, ag == MAX_AGE))
M = np.array(mine, float); X, y, age = make_cars(40000, 1, seed=77)
worst = 0
for t in range(3):
    a, b = M[M[:, 0] == t], y == t
    theirs = [(X[b, 0] - X[b, 1] == 1 - t).mean(), X[b & (X[:, 3] == 0), 2].mean() / 10, X[b, 4].mean(),
              (X[b, 5 + t] == 1).mean(), (age[b] == MAX_AGE).mean()]
    ours = [a[:, 1].mean(), a[:, 2].mean() / 10, a[:, 3].mean(), a[:, 4].mean(), a[:, 5].mean()]
    worst = max(worst, max(abs(np.array(theirs) - ours)))
check("clues in the city match drivers.py", worst < 0.025, f"largest difference {worst:.3f}")

check("full caution gives zero collisions", sum(c.one(s, 0.05, 0, 0, full=True)[1] for s in range(20)) == 0)
locked = wrong = 0
for s in range(60):
    r = c.one(s, 0.001, 0, 30)
    if r[2]:
        locked += 1; n, Q, turn = r[5], r[6], r[7]
        for x in range(5):
            for yy in range(5):
                for h in range(4):
                    if n[x, yy, h]:
                        g = (h + [1, 0, 3][turn[Q[x, yy, h, 0]]]) % 4
                        wrong += n[(x + DX[g]) % 5, (yy + DY[g]) % 5, g] < 8
check("every gridlock is real", locked > 0 and wrong == 0, f"{locked} locked cities, {wrong} exceptions")
a, b = c.one(3, 0.05, 6, 15), c.one(3, 0.05, 6, 15)
check("same seed gives the same city", a[:3] == b[:3] and np.array_equal(a[5], b[5]))
print(f"{sum(results)}/{len(results)} passed")
