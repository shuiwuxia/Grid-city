"""Stage 4: the main experiment. Can one rule choose the right direction by itself?

Our method, the clearance-aware rule:   k = max(-3, 6 - 0.8 x blocking time)
  short blocking -> k > 0, more risk on full roads;  long blocking -> k < 0, less risk on full roads.
The formula was fixed from Stages 1b and 3 (blocking 0, 4, 8, 15, 30). It is tested here on blocking
times never used before (1, 7, 12, 20), and in cities it was not designed on.

python stage4.py          the real run. Safe to stop: run it again and it continues where it stopped.
python stage4.py --quick  a tiny run that only shows the code works; ignore its numbers
"""
import json, os, sys, time
from multiprocessing import Pool, cpu_count
import numpy as np
from gridcity3 import City, GROUP_NAMES
from stage3 import wilson, miss_ratio

QUICK = "--quick" in sys.argv
TUNE, CALIB, TEST = (4, 4, 6) if QUICK else (30, 30, 300)
TARGET, ALLOWED = 1.0, 1.25
FILE = "stage4_quick.json" if QUICK else "stage4_results.json"
CITIES = {  # name: (settings, blocking times)
    "main city": (dict(), (1, 7, 12, 20)),
    "first come, first served": (dict(prio=0, dens=0.25), (1, 7, 12, 20)),
    "larger 8x8 city": (dict(N=8, dens=0.30), (1, 20)),
    "good links, 60% silent cars": (dict(loss=0.05, silent=0.6), (1, 20)),
}
FIXED = {-3.0: "always less risk on full", 0.0: "same risk everywhere", 6.0: "always more risk on full"}


def our_k(block):
    return round(max(-3.0, 6 - 0.8 * block), 2)


def job(j):
    name, block, k = j
    c = City(**CITIES[name][0])
    tune = range(600000, 600000 + TUNE)            # none of these seeds were used in earlier stages
    a = c.match(TARGET, k, block, tune)
    for r in range(3):
        c.calibrate_driving(a, k, block, range(700000 + 1000 * r, 700000 + 1000 * r + CALIB))
        a = c.match(TARGET, k, block, tune)
    out = c.many(range(800000, 800000 + TEST), a, k, block)
    out.update(city=name, block=block, k=k, alpha0=a, cov=out["cov"].tolist(), cities=TEST)
    return out


def main():
    start = time.time()
    if QUICK: print("QUICK RUN: checks the code only, ignore the numbers\n")
    R = json.load(open(FILE)) if os.path.exists(FILE) and not QUICK else []
    done = {(r["city"], r["block"], r["k"]) for r in R}
    jobs = [(n, b, k) for n, (_, bs) in CITIES.items() for b in bs for k in sorted({*FIXED, our_k(b)})]
    todo = [j for j in jobs if j not in done]
    print(f"{len(jobs)} settings, {len(done)} already finished\n")
    with Pool(max(1, min(cpu_count() - 1, 8))) as pool:
        for i, r in enumerate(pool.imap_unordered(job, todo), 1):
            R.append(r)
            with open(FILE + ".part", "w") as f: json.dump(R, f)
            os.replace(FILE + ".part", FILE)       # never leaves a half-written file
            print(f"[{len(done) + i}/{len(jobs)}] {r['city']}, block {r['block']}, k {r['k']}: gridlock {r['gridlock']:.1%}", flush=True)
    get = {(r["city"], r["block"], r["k"]): r for r in R}

    wins = losses = ties = 0
    for name, (_, blocks) in CITIES.items():
        print(f"\n{name.upper()}  gridlock [95% range]")
        print(f"  {'rule':<27}" + "".join(f"{'block ' + str(b):>19}" for b in blocks) + f"{'average':>10}")
        ours = np.array([get[name, b, our_k(b)]["gridlock"] for b in blocks])
        rows = [("OUR RULE (clearance-aware)", our_k)] + [(t, lambda b, k=k: k) for k, t in FIXED.items()]
        for title, kf in rows:
            g = np.array([get[name, b, kf(b)]["gridlock"] for b in blocks])
            cells = "".join("{:>19}".format("{:.1%} [{:.0%}-{:.0%}]".format(v, *wilson(v, TEST))) for v in g)
            print(f"  {title:<27}{cells}{g.mean():>10.1%}")
        for k, title in FIXED.items():
            g = np.array([get[name, b, k]["gridlock"] for b in blocks])
            same = np.array([our_k(b) == k for b in blocks])      # identical rule there: no difference, no noise
            var = np.where(same, 0, ours * (1 - ours) + g * (1 - g)) / TEST
            diff, half = (g - ours).mean(), 1.96 * np.sqrt(var.sum()) / len(blocks)
            word = "BETTER" if diff > half else "WORSE" if diff < -half else "TIE"
            wins += word == "BETTER"; losses += word == "WORSE"; ties += word == "TIE"
            print(f"    ours against '{title}': {diff * 100:+.1f} points less gridlock on average (+/- {half * 100:.1f})  {word}")

    ratios = np.array([miss_ratio(r["cov"]) for r in R])
    kept = [float(np.nanmean(ratios[:, i])) if (~np.isnan(ratios[:, i])).any() else np.nan for i in range(9)]
    off_target = [(r["city"], r["block"], r["k"], round(r["collisions"], 2)) for r in R if not 0.8 <= r["collisions"] <= 1.2]
    worst = int(np.nanargmax(kept)) if not np.isnan(kept).all() else 0
    print("\nVERDICT")
    print(f"  our rule against the three fixed rules in {len(CITIES)} cities: {wins} better, {ties} ties, {losses} worse")
    print(f"  Stage 4 goal (at least 9 of 12 better, none worse): {'YES' if wins >= 9 and losses == 0 else 'NO'}")
    print(f"  collision target met in every setting: {'YES' if not off_target else 'NO ' + str(off_target)}")
    print(f"  sets keep their promise (limit {ALLOWED}): {'YES' if np.nanmax(kept) <= ALLOWED else 'NO'}, worst group {GROUP_NAMES[worst]} at {kept[worst]:.2f}")
    print(f"  time for this run: {(time.time() - start) / 60:.1f} minutes. Saved {FILE}")


if __name__ == "__main__":
    main()
