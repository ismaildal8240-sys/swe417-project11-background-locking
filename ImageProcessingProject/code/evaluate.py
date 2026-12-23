# -*- coding: utf-8 -*-
"""
Project 11 - Runs every detector on the cached features and writes all result tables.

Tuning videos: v01-v06. Test videos: all others (never used to choose a parameter).
Usage (inside the dataset folder, after features.py for both sets):
  python code/evaluate.py CACHE_DIR
Output: results/final/*.csv and results/final/curves/*.npz (used by plots.py)
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import detectors as D
from method1_noise import auc

DEV = {"v01", "v02", "v03", "v04", "v05", "v06"}
OUT = os.path.join("results", "final")
SIGNALS = ("rep", "grain", "light", "codec", "jump", "still")
WF_TUNED = dict(D.PARAMS, wf_m=1.1, wf_t=0.95)


def kind(r):
    if r["noise"] == "real":
        return "real noise"
    if r["source"] == "loop":
        return "loop" if r["noise"] == "none" else "loop + synthetic noise"
    return "pure freeze" if r["noise"] == "none" else "freeze + synthetic noise"


def run(job):
    folder, name, video, r = job
    f = dict(np.load(f"{folder}/{name}/{video}/f.npz"))
    fps, T = float(f["fps"]), len(f["N"])
    P = np.load(f"{folder}/{name}/{video}/P.npy", mmap_mode="r")
    rep, lag = D.repetition_curve(P, fps)
    cand = D.wf_candidates(f, np.load(f"{folder}/{name}/{video}/B.npy", mmap_mode="r"))
    s, final, verdict, located = D.fuse_verified(f, rep)
    o = {"Reference: every frame forged": (np.zeros(T), np.ones(T, bool)),
         "Baseline: Wang & Farid 2007 (published)": D.wang_farid2007(f, None, D.PARAMS, cand),
         "Baseline: Wang & Farid 2007 (tuned)": D.wang_farid2007(f, None, WF_TUNED, cand),
         "Baseline: Hsu et al. 2008": D.hsu2008(f),
         "Baseline: Huang et al. 2011": D.huang2011(f),
         "Method 1: grain": D.grain(f), "Method 2: codec": D.codec(f),
         "Method 3: light": D.light(f), "Repetition": D.repetition(rep, fps),
         "Fusion (ours)": (s, final), "Fusion, no verification": (s, located)}
    if name == "manipulated":
        for k in SIGNALS:
            o[f"Fusion without {k}"] = D.fuse(f, rep, use=[x for x in SIGNALS if x != k])[:2]
        os.makedirs(OUT + "/curves", exist_ok=True)
        np.savez_compressed(f"{OUT}/curves/{video}.npz", fps=fps, rep=rep, lag=lag, grain=o["Method 1: grain"][0],
                            jump=D.jump_curve(f), codec=o["Method 2: codec"][0], fusion=s, final=final, located=located)
    gt = np.zeros(T, bool)
    if name == "manipulated":
        gt[int(r["forged_start_frame"]):int(r["forged_end_frame"]) + 1] = True
    rows = []
    for k, (sc, p) in o.items():
        tp, fp, fn = int((p & gt).sum()), int((p & ~gt).sum()), int((~p & gt).sum())
        q = np.flatnonzero(p)
        rows.append({"video": video, "set": "dev" if video in DEV else "test", "type": kind(r), "scope": r["scope"],
                     "method": k, "frames": T, "tp": tp, "fp": fp, "fn": fn,
                     "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
                     "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0,
                     "auc": auc(np.asarray(sc, float) + 0.0, gt) if gt.any() and np.ptp(sc) > 0 else 0.5,
                     "true_s": f"{int(r['forged_start_frame']) / fps:.2f}-{(int(r['forged_end_frame']) + 1) / fps:.2f}",
                     "found_s": f"{q[0] / fps:.2f}-{(q[-1] + 1) / fps:.2f}" if len(q) else "-",
                     "verdict": round(verdict, 2)})
    return rows


def write(name, rows):
    with open(f"{OUT}/{name}", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def summarise(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    p, q = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    return {"videos": len(rows), "precision": p, "recall": q, "f1": 2 * p * q / (p + q) if p + q else 0.0,
            "mean_video_f1": float(np.mean([r["f1"] for r in rows])), "mean_auc": float(np.mean([r["auc"] for r in rows]))}


def main():
    cache = sys.argv[1]
    labels = list(csv.DictReader(open("labels.csv", encoding="utf-8")))
    os.makedirs(OUT, exist_ok=True)
    jobs = [(cache, n, r["video"][:-4], r) for n in ("manipulated", "authentic") for r in labels]
    jobs.sort(key=lambda j: -int(j[3]["total_frames"]))
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(run, jobs))
    forged = sorted((x for j, rs in zip(jobs, res) if j[1] == "manipulated" for x in rs), key=lambda x: x["video"])
    auth = sorted((x for j, rs in zip(jobs, res) if j[1] == "authentic" for x in rs), key=lambda x: x["video"])
    write("per_video.csv", forged)
    methods = list(dict.fromkeys(r["method"] for r in forged))
    summ = [{"set": s, "method": m, **summarise([r for r in forged if r["set"] == s and r["method"] == m])}
            for s in ("dev", "test") for m in methods]
    write("summary.csv", summ)
    types = sorted({r["type"] for r in forged})
    write("by_type.csv", [{"type": t, "method": m, **summarise([r for r in forged if r["set"] == "test" and r["type"] == t and r["method"] == m])}
                          for t in types for m in methods if any(r["set"] == "test" and r["type"] == t for r in forged)])
    am = list(dict.fromkeys(r["method"] for r in auth))
    false = [{"set": s, "method": m, "videos": sum(r["set"] == s for r in auth) // len(am),
              "videos_with_false_alarm": sum(r["fp"] > 0 for r in auth if r["set"] == s and r["method"] == m),
              "forged_videos_missed": sum(r["tp"] + r["fp"] == 0 for r in forged if r["set"] == s and r["method"] == m),
              "false_frames_pct": 100 * sum(r["fp"] for r in auth if r["set"] == s and r["method"] == m)
              / sum(r["frames"] for r in auth if r["set"] == s and r["method"] == m)} for s in ("dev", "test") for m in am]
    write("authentic_videos.csv", false)
    write("verdicts.csv", [{"video": r["video"], "set": r["set"], "input": n, "verdict": r["verdict"], "found_s": r["found_s"], "true_s": r["true_s"] if n == "forged" else "-", "f1": r["f1"] if n == "forged" else ""}
                           for n, g in (("forged", forged), ("authentic", auth)) for r in g if r["method"] == "Fusion (ours)"])
    for s in ("dev", "test"):
        print(f"\n{s.upper():<42}{'P':>7}{'R':>7}{'F1':>7}{'meanF1':>8}{'AUC':>7}{'false-alarm videos':>20}")
        for x in summ:
            if x["set"] == s:
                fa = [q for q in false if q["set"] == s and q["method"] == x["method"]]
                print(f"{x['method']:<42}{x['precision']:7.3f}{x['recall']:7.3f}{x['f1']:7.3f}{x['mean_video_f1']:8.3f}{x['mean_auc']:7.3f}"
                      + (f"{fa[0]['videos_with_false_alarm']:>14}/{fa[0]['videos']}" if fa else ""))


if __name__ == "__main__":
    main()
