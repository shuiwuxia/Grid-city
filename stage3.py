"""Stage 3: do the sets keep their promise while cars are driving, and does the flip survive?

python stage3.py          the real run (prints as it goes, saves stage3_results.json)
python stage3.py --quick  a tiny run that only shows the code works; ignore its numbers
"""
import json, sys, time
from multiprocessing import Pool, cpu_count
import numpy as np
from gridcity3 import City, GROUP_NAMES

QUICK = "--quick" in sys.argv
TUNE, CALIB, TEST = (6, 6, 10) if QUICK else (30, 30, 300)      # number of cities for each job
BLOCKS, RULES = ((0, 30), (-3, 6)) if QUICK else ((0, 4, 15, 30), (-3, 0, 6))
TARGET = 1.0            # collisions per 1,000 crossings
ALLOWED = 1.25          # sets may miss the true turn at most 1.25 times as often as promised
MIN_MISSES = 5 if QUICK else 20      # skip a run's group if fewer misses than this are expected
RULE = {-3: "less risk on full roads", 0: "same risk everywhere", 6: "more risk on full roads"}


def wilson(p, n, z=1.96):
    mid = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return mid - h, mid + h


def job(j):
    block, k = j
    c = City()
    # tune, calibrate, and test on three separate sets of cities
    tune, test = range(100000, 100000 + TUNE), range(300000, 300000 + TEST)
    a = c.match(TARGET, k, block, tune)
    offline = c.many(test, a, k, block)["cov"]
    for r in range(3):          # calibrating changes the driving, so repeat until it settles
        c.calibrate_driving(a, k, block, range(200000 + 1000 * r, 200000 + 1000 * r + CALIB))
        a = c.match(TARGET, k, block, tune)
    out = c.many(test, a, k, block)
    out.update(block=block, k=k, alpha0=a, cov=out["cov"].tolist(), offline=offline.tolist())
    return out


def miss_ratio(cov):
    """Actual misses / promised misses for each group. 1 = exactly as promised, 2 = twice as many."""
    cov = np.array(cov)
    return np.where(cov[:, 2] >= MIN_MISSES, (cov[:, 0] - cov[:, 1]) / np.maximum(cov[:, 2], 1e-9), np.nan)


if __name__ == "__main__":
    start = time.time(); R = []
    if QUICK: print("QUICK RUN: checks the code only, ignore the numbers\n")
    print("Tuned to about 1 collision per 1,000 crossings. Fullest road goes first.\n")
    with Pool(max(1, min(cpu_count() - 1, 8))) as pool:
        for r in pool.imap(job, [(b, k) for b in BLOCKS for k in RULES]):
            R.append(r); lo, hi = wilson(r["gridlock"], TEST)
            print(f"block {r['block']:>2} | {RULE[r['k']]:<24} | gridlock {r['gridlock']:>6.1%} [{lo:.0%}-{hi:.0%}] "
                  f"| collisions {r['collisions']:.2f} | flow {r['flow']:.2f}", flush=True)
    json.dump(R, open("stage3_quick.json" if QUICK else "stage3_results.json", "w"), indent=1)

    print("\nDO THE SETS KEEP THEIR PROMISE? (actual misses / promised misses, averaged over the runs above)")
    print("  1.00 = exactly as promised. Above 1 = the true turn is missed too often.")
    print(f"  {'group':<40}{'ordinary calib.':>16}{'driving calib.':>16}{'runs':>6}")
    off = np.array([miss_ratio(r["offline"]) for r in R]); drv = np.array([miss_ratio(r["cov"]) for r in R])
    kept = []
    for i, name in enumerate(GROUP_NAMES):
        o, d = off[:, i][~np.isnan(off[:, i])], drv[:, i][~np.isnan(drv[:, i])]
        if len(o) == 0 or len(d) == 0:
            print(f"  {name:<40}   too few looks"); continue
        kept.append(d.mean()); print(f"  {name:<40}{o.mean():>16.2f}{d.mean():>16.2f}{len(d):>6}")
    print("\nVERDICT")
    print(f"  promise kept in every group (ratio at most {ALLOWED}): {'YES' if len(kept) == 9 and max(kept) <= ALLOWED else 'NO'}")
    print(f"  collision target met in every run (0.8 to 1.2): {'YES' if all(0.8 <= r['collisions'] <= 1.2 for r in R) else 'NO'}")
    for b in BLOCKS:
        best = min((r for r in R if r["block"] == b), key=lambda r: r["gridlock"])
        print(f"  block {b:>2}: lowest gridlock with {RULE[best['k']]}")
    print(f"  time: {(time.time() - start) / 60:.1f} minutes")
