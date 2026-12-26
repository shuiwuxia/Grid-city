"""Stage 5: report figures, drawn only from your saved results.   python make_figures.py"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gridcity3 import GROUP_NAMES
from stage3 import wilson, miss_ratio
from stage4 import CITIES, our_k

QUICK = "--quick" in sys.argv
S3 = json.load(open("stage3_quick.json" if QUICK else "stage3_results.json"))
S4 = json.load(open("stage4_quick.json" if QUICK else "stage4_results.json"))
N3 = 10 if QUICK else 300
OURS, MORE, LESS, SAME = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, QUIET, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": QUIET, "xtick.color": QUIET,
                     "ytick.color": QUIET, "axes.edgecolor": GRID, "figure.facecolor": "white"})


def frame(ax, title, sub, grid="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_title(sub, loc="left", fontsize=10.5, color=QUIET, pad=12)
    ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(0, 32 + 14 * sub.count("\n")), textcoords="offset points",
                fontsize=14, fontweight="bold")


def save(fig, name):
    fig.savefig(name, dpi=200, bbox_inches="tight"); plt.close(fig); print("saved", name)


# 1. the flip
fig, ax = plt.subplots(figsize=(8, 4.6))
blocks = sorted({r["block"] for r in S3})
for k, col, mark, name in ((6, MORE, "o", "More risk on full roads"), (0, SAME, "s", "Same risk everywhere"),
                           (-3, LESS, "^", "Less risk on full roads")):
    g = np.array([next((r["gridlock"] for r in S3 if r["block"] == b and r["k"] == k), np.nan) for b in blocks])
    if np.isnan(g).all(): continue
    ci = np.array([wilson(v, N3) for v in g])
    ax.errorbar(blocks, 100 * g, yerr=100 * np.abs(ci.T - g), color=col, marker=mark, ms=8, lw=2, capsize=3,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
ax.set_xticks(blocks); ax.set_ylim(0, 103); ax.set_xlabel("Steps a crash blocks the junction")
frame(ax, "The best rule flips when crashes block the road",
      f"Cities that end in gridlock (%), at about 1 collision per 1,000 crossings. {N3} cities per point, 95% ranges")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
save(fig, "fig1_flip.png")

# 2. our rule against fixed rules
def tied(city, k):
    """Same test as stage4.py: is the average gap within chance?"""
    n, bs = (6 if QUICK else 300), [b for b in CITIES[city][1]]
    gap = np.mean([get[city, b, k] - get[city, b, our_k(b)] for b in bs])
    var = sum(0 if our_k(b) == k else get[city, b, k] * (1 - get[city, b, k]) + get[city, b, our_k(b)] * (1 - get[city, b, our_k(b)]) for b in bs) / n
    return abs(gap) <= 1.96 * np.sqrt(var) / len(bs)


get = {(r["city"], r["block"], r["k"]): r["gridlock"] for r in S4}
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, (city, (_, bs)) in enumerate(CITIES.items()):
    y = len(CITIES) - 1 - i
    vals = [(np.mean([get[city, b, f(b)] for b in bs]) * 100, col, mark, name) for f, col, mark, name in (
        (lambda b: -3.0, LESS, "^", "Always less risk on full roads"), (lambda b: 0.0, SAME, "s", "Same risk everywhere"),
        (lambda b: 6.0, MORE, "o", "Always more risk on full roads"), (our_k, OURS, "D", "Our clearance-aware rule"))]
    ax.plot([min(v[0] for v in vals), max(v[0] for v in vals)], [y, y], color=GRID, lw=2, zorder=1)
    for v, col, mark, name in vals:
        ax.scatter(v, y, color=col, marker=mark, s=95, edgecolor="white", lw=1.5, zorder=4 if mark == "D" else 3,
                   label=name if i == 0 else None)
    ax.annotate(f"{vals[-1][0]:.0f}%", (vals[-1][0], y), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=10)
ties = [f"{c}, against '{n}'" for c in CITIES for k, n in ((-3.0, "less risk"), (0.0, "same risk"), (6.0, "more risk")) if tied(c, k)]
ax.set_yticks(range(len(CITIES)), [f"{c[0].upper()}{c[1:]}\n(blocking {', '.join(map(str, b))})" for c, (_, b) in reversed(CITIES.items())])
for t in ax.get_yticklabels(): t.set_color(INK)
ax.set_xlim(0, None); ax.set_ylim(-0.5, len(CITIES) - 0.4); ax.set_xlabel("Average gridlock (%), lower is better")
frame(ax, "Our rule has the lowest average gridlock" if all(
    np.mean([get[c, b, our_k(b)] for b in bs]) < min(np.mean([get[c, b, k] for b in bs]) for k in (-3.0, 0.0, 6.0))
    for c, (_, bs) in CITIES.items()) else "Average gridlock by rule",
      "Average over blocking times that were not used to design the rule" + ("\nWithin chance (a tie): " + "; ".join(ties) if ties else ""), grid="x")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2)
save(fig, "fig2_our_rule.png")

# 3. calibration
fig, ax = plt.subplots(figsize=(8, 4.8))
off = np.array([miss_ratio(r["offline"]) for r in S3]); drv = np.array([miss_ratio(r["cov"]) for r in S3])
for i, name in enumerate(GROUP_NAMES):
    o, d, y = np.nanmean(off[:, i]), np.nanmean(drv[:, i]), 8 - i
    ax.plot([o, d], [y, y], color=GRID, lw=2, zorder=1)
    ax.scatter(o, y, color=MORE, s=80, edgecolor="white", lw=1.5, zorder=3, label="Ordinary calibration" if i == 0 else None)
    ax.scatter(d, y, color=OURS, marker="D", s=70, edgecolor="white", lw=1.5, zorder=4, label="Calibrated while driving" if i == 0 else None)
ax.axvline(1, color=QUIET, lw=1.5, ls=(0, (6, 4)), zorder=2)
ax.annotate("exactly as promised (1.0)", (1, 8.62), ha="center", fontsize=9.5, color=QUIET, bbox=dict(fc="white", ec="none", pad=2))
ax.set_yticks(range(9), [g[0].upper() + g[1:] for g in reversed(GROUP_NAMES)]); ax.set_ylim(-0.6, 9.1); ax.set_xlim(0, None)
for t in ax.get_yticklabels(): t.set_color(INK)
ax.set_xlabel("Actual misses / promised misses")
frame(ax, "Calibrating while driving keeps the promise in every situation",
      "Right of the line, the sets miss the true turn more often than promised", grid="x")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=2)
save(fig, "fig3_calibration.png")
