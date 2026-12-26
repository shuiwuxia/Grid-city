"""Stage 3 city: the Stage 2 model predicts turns inside the grid city, and its prediction sets
are calibrated on looks taken while cars are driving.

Same road rules as gridcity.py. What is new:
  - every car has a driver whose habits travel with it (see drivers.py)
  - clues are drawn once when a car enters a road, so a misleading car stays misleading
  - a waiting car counts as stopped, and new messages can still arrive while it waits
Turn 0=right 1=straight 2=left. One step = one crossing slot."""
import joblib
import numpy as np
from numba import njit
from gridcity import CT, DX, DY
from drivers import MAX_AGE, make_cars

GROUP_NAMES = [f"{f}, {m}" for f in ("quiet road (1-2 cars)", "medium road (3-4)", "full road (5-8)")
               for m in ("fresh message", "older message", "no message")]
KEEP = 100000           # looks kept per group for calibration


def load_model(path="intent_model.joblib"):
    d = joblib.load(path)
    if d["name"] != "logistic regression":
        raise SystemExit("Stage 3 expects the logistic regression chosen in Stage 2.")
    sc, lr = d["model"].steps[0][1], d["model"].steps[1][1]
    coef = lr.coef_ / sc.scale_
    return np.ascontiguousarray(coef), lr.intercept_ - coef @ sc.mean_, d["model"]


@njit
def seed_rng(s):
    np.random.seed(s)


@njit
def draw_clues(turn, uses, lane_habit, pace, silent, loss):
    """Clues for one car entering a road. Must match drivers.py."""
    sig = (1 - turn) if np.random.random() < uses else 0
    if np.random.random() < 0.04:
        sig = np.random.randint(3) - 1
    base = 6.5 if turn == 0 else 11.0 if turn == 1 else 7.5
    speed = max(0.5, base + pace + np.random.normal() * 1.5)
    lane = (1 - turn) * 0.45 + lane_habit + np.random.normal() * 0.4
    age = 0
    while age < MAX_AGE and np.random.random() < loss:
        age += 1
    said = turn if np.random.random() < 0.98 * np.exp(-age / 10) else (turn + 1 + np.random.randint(2)) % 3
    if silent or age >= MAX_AGE:
        said, age = -1, MAX_AGE
    return sig, speed, lane, said, age


@njit
def predict(sig, speed, stopped, lane, said, age, coef, inter, out):
    v = 0.0 if stopped else speed
    s = 0.0
    for k in range(3):
        z = (inter[k] + coef[k, 0] * (sig == 1) + coef[k, 1] * (sig == -1) + coef[k, 2] * v
             + coef[k, 3] * stopped + coef[k, 4] * lane + coef[k, 8] * age / MAX_AGE)
        if said >= 0:
            z += coef[k, 5 + said]
        out[k] = np.exp(z)
        s += out[k]
    for k in range(3):
        out[k] /= s


@njit
def cutoff(S, L, g, a):
    n = L[g]
    k = int(np.ceil((n + 1) * (1 - a)))
    return 1.0 if k > n else S[g, k - 1]


@njit
def group(fill, age):
    return (0 if fill <= 2 else 1 if fill <= 4 else 2) * 3 + (0 if age <= 1 else 1 if age < MAX_AGE else 2)


@njit
def city(seed, alpha0, gain, block, prio, dens, loss, silent, careless, coef, inter, S, L, full, collect,
         buf, seen, CT, DX, DY, rec, N=5, C=8, TT=4, T=3000):
    """gain>0: more risk on full roads. gain<0: less. full=True: worst-case caution.
    collect=True stores 1 - p(true turn) for every look, to calibrate from.
    rec: empty, or (T+1, N, N) bytes that record every move for the animation."""
    np.random.seed(seed)
    tot = int(dens * 4 * N * N * C)
    Q = np.zeros((N, N, 4, C), np.int64); n = np.zeros((N, N, 4), np.int64)
    uses = np.empty(tot); lhab = np.empty(tot); pace = np.empty(tot); mute = np.empty(tot, np.bool_)
    turn = np.empty(tot, np.int64); rdy = np.zeros(tot, np.int64); sig = np.empty(tot, np.int64)
    spd = np.empty(tot); lane = np.empty(tot); said = np.empty(tot, np.int64); age = np.empty(tot, np.int64)
    k = 0
    while k < tot:
        x = np.random.randint(N); y = np.random.randint(N); h = np.random.randint(4)
        if n[x, y, h] < C:
            Q[x, y, h, n[x, y, h]] = k; n[x, y, h] += 1
            uses[k] = 0.5 if np.random.random() < careless else 0.95
            lhab[k] = np.random.normal() * 0.2; pace[k] = np.random.normal() * 1.2
            mute[k] = np.random.random() < silent; turn[k] = np.random.randint(3)
            sig[k], spd[k], lane[k], said[k], age[k] = draw_clues(turn[k], uses[k], lhab[k], pace[k], mute[k], loss)
            k += 1
    closed = np.zeros((N, N), np.int64); bad = np.zeros(3, np.int64)
    cov = np.zeros((9, 3))                       # looks, truth inside the set, sum of alpha
    P = np.zeros((4, 3)); go = np.zeros(4, np.bool_); act = np.zeros(4, np.bool_)
    key = np.zeros(4); did = np.zeros(4, np.int64)
    cross = 0; coll = 0; last = 0; t = 0
    for t in range(1, T + 1):
        n0 = n.copy(); moved = 0
        for x in range(N):
            for y in range(N):
                for h in range(4):
                    go[h] = False; act[h] = False; did[h] = -1
                    if n0[x, y, h] == 0: continue
                    c = Q[x, y, h, 0]
                    if rdy[c] > t: continue
                    if t > rdy[c] and not mute[c]:       # still waiting: maybe a new message
                        if np.random.random() >= loss:
                            age[c] = 0
                            said[c] = turn[c] if np.random.random() < 0.98 else (turn[c] + 1 + np.random.randint(2)) % 3
                        elif age[c] < MAX_AGE:
                            age[c] += 1
                            if age[c] == MAX_AGE: said[c] = -1
                    if t <= closed[x, y]: continue
                    g = (h + (1 if turn[c] == 0 else 0 if turn[c] == 1 else 3)) % 4
                    if n0[(x + DX[g]) % N, (y + DY[g]) % N, g] < C:
                        act[h] = True
                        key[h] = (rdy[c] if prio == 0 else -n0[x, y, h]) + 0.01 * np.random.random()
                        predict(sig[c], spd[c], t > rdy[c], lane[c], said[c], age[c], coef, inter, P[h])
                for h in range(4):
                    if not act[h]: continue
                    me = turn[Q[x, y, h, 0]]; fill = n0[x, y, h]
                    a = min(0.5, alpha0 * np.exp(gain * (fill / C - 0.5)))
                    safe = True
                    for j in range(4):
                        if j == h or not act[j] or key[j] > key[h]: continue
                        o = Q[x, y, j, 0]; g = group(fill, age[o])
                        q = 1.0 if full else cutoff(S, L, g, a)
                        top = 0
                        for m in range(1, 3):
                            if P[j, m] > P[j, top]: top = m
                        for m in range(3):
                            if 1 - P[j, m] <= q or m == top:
                                if m == turn[o]: cov[g, 1] += 1
                                if CT[(j - h) % 4, me, m]: safe = False
                        cov[g, 0] += 1; cov[g, 2] += a
                        if collect:                      # keep a fair random sample of all looks
                            seen[g] += 1
                            i = seen[g] - 1 if seen[g] <= KEEP else np.random.randint(seen[g])
                            if i < KEEP: buf[g, i] = 1 - P[j, turn[o]]
                    go[h] = safe
                for h in range(4):
                    if not go[h]: continue
                    c = Q[x, y, h, 0]; m = turn[c]
                    g = (h + (1 if m == 0 else 0 if m == 1 else 3)) % 4
                    X = (x + DX[g]) % N; Y = (y + DY[g]) % N
                    if n[X, Y, g] >= C: continue
                    if t <= closed[x, y]: bad[2] += 1
                    did[h] = m
                    for i in range(n[x, y, h] - 1): Q[x, y, h, i] = Q[x, y, h, i + 1]
                    n[x, y, h] -= 1
                    if n[x, y, h] > 0: rdy[Q[x, y, h, 0]] = max(rdy[Q[x, y, h, 0]], t + 1)
                    Q[X, Y, g, n[X, Y, g]] = c; n[X, Y, g] += 1
                    rdy[c] = t + TT; turn[c] = np.random.randint(3)
                    sig[c], spd[c], lane[c], said[c], age[c] = draw_clues(turn[c], uses[c], lhab[c], pace[c], mute[c], loss)
                    cross += 1; moved += 1
                for h in range(4):
                    for j in range(h + 1, 4):
                        if did[h] >= 0 and did[j] >= 0 and CT[(j - h) % 4, did[h], did[j]]:
                            coll += 1; closed[x, y] = t + block
                if rec.shape[0] > t:                    # 2 bits per heading: 0 = stays, 1-3 = turn + 1
                    rec[t, x, y] = (did[0] + 1) + 4 * (did[1] + 1) + 16 * (did[2] + 1) + 64 * (did[3] + 1)
        if n.sum() != tot: bad[0] += 1
        if n.max() > C or n.min() < 0: bad[1] += 1
        if moved: last = t
        if t - last > 150 + block: break
    return cross, coll, t - last > 100 + block, cov, bad, n, Q, turn


class City:
    """Holds the model and its calibration tables, and runs many cities."""
    def __init__(self, loss=0.6, silent=0.2, careless=0.25, dens=0.35, prio=1, N=5):
        self.coef, self.inter, self.sk = load_model()
        self.w = dict(loss=loss, silent=silent, careless=careless, dens=dens, prio=prio, N=N)
        self.use_offline()

    def use_offline(self):
        """Ordinary calibration: one table for everything, from Stage 2 style cars."""
        X, y, _ = make_cars(4000, 5, seed=50, loss=self.w["loss"], silent=self.w["silent"], careless=self.w["careless"])
        s = np.sort(1 - self.sk.predict_proba(X)[np.arange(len(y)), y])[:KEEP]
        self.S = np.tile(s, (9, 1)); self.L = np.full(9, len(s))

    def one(self, seed, alpha0, k, block, full=False, buf=None, seen=None, rec=None):
        collect = buf is not None
        if not collect: buf, seen = np.zeros((9, 1)), np.zeros(9, np.int64)
        w = self.w
        if rec is None: rec = np.zeros((0, 1, 1), np.uint8)
        return city(seed, alpha0, float(k), block, w["prio"], w["dens"], w["loss"], w["silent"], w["careless"],
                    self.coef, self.inter, self.S, self.L, full, collect, buf, seen, CT, DX, DY, rec, w["N"])

    def many(self, seeds, alpha0, k, block):
        cross = coll = lock = 0; cov = np.zeros((9, 3))
        for s in seeds:
            r = self.one(s, alpha0, k, block)
            cross += r[0]; coll += r[1]; lock += r[2]; cov += r[3]
        return dict(collisions=1000 * coll / max(cross, 1), gridlock=lock / len(seeds),
                    flow=cross / len(seeds) / 3000 / self.w["N"] ** 2, cov=cov)

    def match(self, target, k, block, seeds):
        """Find alpha0 that gives `target` collisions per 1,000 crossings."""
        lo, hi = np.log(1e-4), np.log(5.0)
        for _ in range(9):
            mid = (lo + hi) / 2
            if self.many(seeds, np.exp(mid), k, block)["collisions"] > target: hi = mid
            else: lo = mid
        return float(np.exp((lo + hi) / 2))

    def calibrate_driving(self, alpha0, k, block, seeds):
        """Collect looks while this rule is driving, then build one table per group."""
        buf, seen = np.zeros((9, KEEP)), np.zeros(9, np.int64)
        for s in seeds: self.one(s, alpha0, k, block, buf=buf, seen=seen)
        S, L = np.ones((9, KEEP)), np.minimum(seen, KEEP)
        for g in range(9): S[g, :L[g]] = np.sort(buf[g, :L[g]])
        self.S, self.L = S, L
