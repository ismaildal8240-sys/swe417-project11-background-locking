# -*- coding: utf-8 -*-
"""Project 11 - Figures for the report. Run inside the dataset folder after evaluate.py:
  python code/plots.py      -> results/final/fig_*.png"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

D = "results/final/"
INK, SOFT, GRID, AXIS, BLUE, ORANGE, GRAY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230", "#c2c2c2"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.edgecolor": AXIS,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "axes.titlelocation": "left", "axes.titlesize": 11})
load = lambda n: list(csv.DictReader(open(D + n, encoding="utf-8")))
short = lambda m: m.replace("Baseline: ", "").replace("Reference: e", "E")


def bars(rows, title, file, main):
    fig, ax = plt.subplots(figsize=(7.6, 0.36 * len(rows) + 1.1))
    v = [float(r["f1"]) for r in rows]
    ax.barh([short(r["method"]) for r in rows], v, height=0.62, color=[BLUE if r["method"] == main else GRAY for r in rows])
    for i, x in enumerate(v):
        ax.text(x + 0.01, i, f"{x:.2f}", va="center", fontsize=9.5)
    ax.invert_yaxis(); ax.set_xlim(0, 1.08); ax.set_xlabel("Frame-level F1, all test frames pooled (20 videos)")
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0); ax.spines["left"].set_color(AXIS)
    ax.set_title(title); fig.tight_layout(); fig.savefig(D + file); plt.close(fig)


test = [r for r in load("summary.csv") if r["set"] == "test"]
bars(sorted([r for r in test if "without" not in r["method"] and "no ver" not in r["method"]], key=lambda r: -float(r["f1"])),
     "Detection results on the test videos", "fig_methods.png", "Fusion (ours)")
bars([r for r in test if r["method"] == "Fusion, no verification"] +
     sorted([r for r in test if "without" in r["method"]], key=lambda r: float(r["f1"])),
     "Ablation: interval search with one signal removed (no verification step)", "fig_ablation.png", "Fusion, no verification")

# --- F1 by forgery type
rows = load("by_type.csv")
types = ["freeze + synthetic noise", "loop + synthetic noise", "real noise", "loop", "pure freeze"]
ms = ["Fusion (ours)", "Method 1: grain", "Method 2: codec", "Method 3: light", "Repetition",
      "Baseline: Wang & Farid 2007 (tuned)", "Baseline: Hsu et al. 2008", "Baseline: Huang et al. 2011"]
get = {(r["type"], r["method"]): r for r in rows}
M = np.array([[float(get[t, m]["mean_video_f1"]) for t in types] for m in ms])
fig, ax = plt.subplots(figsize=(8.4, 4.2))
ax.imshow(M, cmap=LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#84b9f3", "#1757ac"]), vmin=0, vmax=1, aspect="auto")
for (i, j), x in np.ndenumerate(M):
    ax.text(j, i, f"{x:.2f}", ha="center", va="center", color="#ffffff" if x > 0.62 else INK)
ax.set_xticks(range(5), [f"{t.replace(' + ', ' +' + chr(10))}\n({get[t, ms[0]]['videos']} videos)" for t in types]); ax.xaxis.tick_top()
ax.set_yticks(range(len(ms)), [short(m) for m in ms]); ax.tick_params(length=0, colors=INK)
ax.set_xticks(np.arange(-.5, 5), minor=True); ax.set_yticks(np.arange(-.5, len(ms)), minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.set_title("Mean F1 per test video, by forgery type", pad=12); fig.tight_layout(); fig.savefig(D + "fig_types.png"); plt.close(fig)

# --- verdict of every video
v = load("verdicts.csv")
vids = sorted({r["video"] for r in v})
fig, ax = plt.subplots(figsize=(9, 3.9))
for kind, c, mk, dx in (("forged", BLUE, "o", -.16), ("authentic", ORANGE, "s", .16)):
    ax.scatter(np.arange(len(vids)) + dx, [next(float(r["verdict"]) for r in v if r["video"] == x and r["input"] == kind) for x in vids],
               s=48, color=c, marker=mk, edgecolor="white", lw=1, zorder=3, label=f"{kind} version")
ax.axhline(3, color=INK, lw=1, ls="--"); ax.text(len(vids) - .4, 3.08, "threshold", ha="right", fontsize=9, color=SOFT)
ax.axvline(5.5, color=AXIS, lw=1); ax.text(5.35, 7.6, "tuning", ha="right", color=SOFT); ax.text(5.65, 7.6, "test", color=SOFT)
ax.set_xticks(range(len(vids)), vids, rotation=60, fontsize=9); ax.set_ylim(0, 8); ax.set_ylabel("Verdict score"); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.14)); ax.set_title("Forged or authentic? Score of our method for both versions of each video", fontsize=10.5, pad=18)
fig.tight_layout(); fig.savefig(D + "fig_verdicts.png"); plt.close(fig)

# --- example signals
ex = [("v07", "freeze + synthetic noise"), ("v11", "real noise"), ("v12", "loop + synthetic noise"), ("v22", "loop, missed by the final decision")]
lab = {r["video"][:-4]: r for r in csv.DictReader(open("labels.csv", encoding="utf-8"))}
sig = [("grain", "Grain"), ("rep", "Repetition"), ("jump", "Light jump"), ("fusion", "Fusion")]
fig, ax = plt.subplots(4, 4, figsize=(12, 7), sharex="col")
for j, (x, t) in enumerate(ex):
    c = np.load(f"{D}curves/{x}.npz"); fps = float(c["fps"]); T = np.arange(len(c["rep"])) / fps
    a, b = int(lab[x]["forged_start_frame"]) / fps, (int(lab[x]["forged_end_frame"]) + 1) / fps
    for i, (k, n) in enumerate(sig):
        p = ax[i, j]; p.axvspan(a, b, color=ORANGE, alpha=0.18, lw=0); p.plot(T, c[k], color=BLUE, lw=1.3)
        p.tick_params(length=0, labelsize=8); p.yaxis.grid(True, color=GRID); p.set_axisbelow(True); p.margins(x=0)
        if j == 0: p.set_ylabel(n)
        if k == "fusion":
            p.axhline(0, color=AXIS, lw=1); p.set_xlabel("time (s)"); p.set_ylim(-3.2, 3.2)   # first/last second is never searched
    ax[0, j].set_title(f"{x}: {t}", fontsize=9.5)
fig.suptitle("Signals of four test videos (shaded = forged part)", x=0.01, ha="left"); fig.tight_layout(); fig.savefig(D + "fig_signals.png")
