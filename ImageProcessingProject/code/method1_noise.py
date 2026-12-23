# -*- coding: utf-8 -*-
"""
Project 11 - Detection Method 1: Spatio-Temporal Camera Grain Discontinuity

Idea
  In a live camera feed, the frame-to-frame change caused by sensor grain has a
  roughly stable level at every location over time. In a background-locked
  (frozen) segment the underlying image is static, so the temporal change is
  either ~zero (no noise added) or set by the synthetic noise, whose level and
  statistics differ from the real sensor. We measure the local temporal noise
  level of every block over time and flag where it deviates from that block's
  normal behaviour.

Pipeline (per forged video)
  1. Grayscale, downscale x2 (speed; noise is reduced equally everywhere).
  2. Temporal difference D_t = |G_t - G_(t-1)|, clipped at CLIP so that
     real motion does not dominate the noise estimate.
  3. Local noise level N[t, block] = mean of clipped D_t inside each BxB block.
  4. Temporal smoothing with a moving average of SMOOTH frames
     (suppresses keyframe spikes).
  5. Baseline per block = median of N over the whole video.
  6. Anomaly A[t, block] = |log((N + eps) / (baseline + eps))|
     (symmetric: catches both "too static" and "too noisy").
  7. Frame score S_t = mean of the top 10 % most anomalous blocks.
  8. Otsu threshold on S_t splits frames into a low and a high group; a
     forgery is declared only if the high group lies more than K robust
     standard deviations above the low group (otherwise nothing is flagged).
  9. Temporal clean-up: fill gaps < 0.5 s, drop runs < 1 s.
 10. Spatial map = mean A over predicted forged frames; blocks above
     BLOCK_T form the predicted forged region.

Evaluation (against labels.csv and masks/)
  frame level : precision, recall, F1, ROC-AUC of S_t (threshold-free)
  temporal    : start / end error of the detected segment (frames)
  pixel level : IoU between predicted region and ground-truth mask

Run INSIDE the dataset folder (labels.csv, manipulated/, masks/):
    python method1_noise.py
    python method1_noise.py --k 4 --block 16
Requirements: pip install opencv-python numpy matplotlib
"""

import argparse
import csv
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join("results", "method1")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=float, default=3.0, help="min. separation (robust std units) to declare a forgery")
    p.add_argument("--block", type=int, default=16, help="block size (pixels, after downscaling)")
    p.add_argument("--clip", type=float, default=20.0, help="clip for temporal differences")
    p.add_argument("--smooth", type=int, default=15, help="moving-average length (frames)")
    p.add_argument("--block_t", type=float, default=0.4, help="anomaly threshold for region map")
    return p.parse_args()


# ----------------------------------------------------------------------------
# Feature extraction
# ----------------------------------------------------------------------------
def noise_levels(path, B, clip):
    """Return N[t, by, bx] (local temporal noise level), fps, frame size, first frame."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    prev, rows, first = None, [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if first is None:
            first = frame.copy()
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
        if prev is not None:
            d = np.minimum(np.abs(g - prev), clip)
            H, W = (d.shape[0] // B) * B, (d.shape[1] // B) * B
            blocks = d[:H, :W].reshape(H // B, B, W // B, B).mean(axis=(1, 3))
            rows.append(blocks)
        prev = g
    cap.release()
    N = np.stack(rows)
    N = np.concatenate([N[:1], N])          # align: one value per frame
    return N, fps, first


def moving_average(x, n):
    """Centered moving average along axis 0."""
    if n <= 1:
        return x
    pad = n // 2
    xp = np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], n - 1 - pad, 0)])
    c = np.cumsum(xp, axis=0, dtype=np.float64)
    c = np.concatenate([np.zeros_like(c[:1]), c])
    return ((c[n:] - c[:-n]) / n).astype(np.float32)


# ----------------------------------------------------------------------------
# Decision and evaluation helpers
# ----------------------------------------------------------------------------
def otsu_threshold(s, bins=256):
    """Otsu's method on a 1-D score: the split that maximises between-class variance."""
    hist, edges = np.histogram(s, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[np.argmax(between)])


def separation(s, thr):
    """How far the high group sits above the low group, in robust std units of the low group."""
    low, high = s[s <= thr], s[s > thr]
    if len(low) < 2 or len(high) < 2:
        return 0.0
    mad = np.median(np.abs(low - np.median(low))) * 1.4826 + 1e-6
    return float((np.median(high) - np.median(low)) / mad)


def clean_runs(pred, fps):
    """Fill short gaps (< 0.5 s) and remove short detections (< 1 s)."""
    pred = pred.copy()
    gap, min_len = int(0.5 * fps), int(1.0 * fps)

    def runs(v, val):
        out, i = [], 0
        while i < len(v):
            if v[i] == val:
                j = i
                while j < len(v) and v[j] == val:
                    j += 1
                out.append((i, j))
                i = j
            else:
                i += 1
        return out

    for s, e in runs(pred, False):
        if s > 0 and e < len(pred) and e - s < gap:
            pred[s:e] = True
    for s, e in runs(pred, True):
        if e - s < min_len:
            pred[s:e] = False
    return pred


def auc(scores, labels):
    """ROC-AUC via the Mann-Whitney U statistic (no sklearn needed)."""
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def longest_run(pred):
    best, cur, start = (None, None), 0, 0
    for i, v in enumerate(list(pred) + [False]):
        if v:
            if cur == 0:
                start = i
            cur += 1
        else:
            if cur and (best[0] is None or cur > best[1] - best[0] + 1):
                best = (start, i - 1)
            cur = 0
    return best


def read_mask_frame(path, idx):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, m = cap.read()
    cap.release()
    return (m[..., 0] > 127) if ok else None


# ----------------------------------------------------------------------------
# Main per-video routine
# ----------------------------------------------------------------------------
def analyse(row, a):
    fake = os.path.join("manipulated", row["fake_video"])
    mask = os.path.join("masks", row["mask_video"])
    stem = os.path.splitext(row["video"])[0]
    print(f"  {stem}: reading {fake} ...", flush=True)

    N, fps, first = noise_levels(fake, a.block, a.clip)
    Ns = moving_average(N, a.smooth)
    base = np.median(Ns, axis=0)
    eps = 0.05
    A = np.abs(np.log((Ns + eps) / (base + eps)))                 # [T, by, bx]

    flat = A.reshape(len(A), -1)
    top = max(1, int(0.10 * flat.shape[1]))
    S = np.sort(flat, axis=1)[:, -top:].mean(axis=1)              # frame score
    thr = otsu_threshold(S)
    sep = separation(S, thr)
    # Forgery is declared only if the two groups are clearly separated (sep > K);
    # otherwise the variation is treated as normal and nothing is flagged.
    pred = clean_runs(S > thr, fps) if sep > a.k else np.zeros(len(S), bool)

    T = len(S)
    gs, ge = int(row["forged_start_frame"]), int(row["forged_end_frame"])
    gt = np.zeros(T, bool)
    gt[gs:ge + 1] = True

    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    roc = auc(S, gt)
    ps, pe = longest_run(pred)

    # --- spatial map and pixel IoU ---
    sel = pred if pred.any() else gt                              # fall back to GT frames for the map only
    amap = A[sel].mean(axis=0)
    H, W = first.shape[:2]
    by, bx = amap.shape
    region_small = (amap > a.block_t).astype(np.uint8)
    region = np.zeros((H, W), bool)
    full_b = a.block * 2                                           # block size in full-resolution pixels
    region[:by * full_b, :bx * full_b] = cv2.resize(region_small, (bx * full_b, by * full_b),
                                                    interpolation=cv2.INTER_NEAREST).astype(bool)
    gtm = read_mask_frame(mask, gs)
    iou = float((region & gtm).sum() / max(1, (region | gtm).sum())) if (gtm is not None and pred.any()) else 0.0

    # --- figures ---
    os.makedirs(OUT, exist_ok=True)
    t = np.arange(T) / fps
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axvspan(gs / fps, ge / fps, color="#d62728", alpha=0.15, label="ground truth (forged)")
    if pred.any():
        ax.fill_between(t, 0, 1, where=pred, transform=ax.get_xaxis_transform(),
                        color="#1f77b4", alpha=0.20, label="detected")
    ax.plot(t, S, color="#222222", lw=1.2, label="noise anomaly score S")
    ax.axhline(thr, color="#1f77b4", ls="--", lw=1, label=f"Otsu threshold (separation={sep:.1f})")
    ax.set_xlabel("time (s)"); ax.set_ylabel("anomaly score")
    ax.set_title(f"{stem} - Method 1 (grain discontinuity)   F1={f1:.2f}  AUC={roc:.2f}")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{stem}_timeline.png"), dpi=120)
    plt.close(fig)

    heat = cv2.resize(np.clip(amap / max(1e-6, amap.max()), 0, 1), (bx * full_b, by * full_b),
                      interpolation=cv2.INTER_NEAREST)
    heat_full = np.zeros((H, W), np.float32)
    heat_full[:heat.shape[0], :heat.shape[1]] = heat
    color = cv2.applyColorMap((heat_full * 255).astype(np.uint8), cv2.COLORMAP_JET)
    over = cv2.addWeighted(first, 0.55, color, 0.45, 0)
    if gtm is not None:
        cnts, _ = cv2.findContours(gtm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(over, cnts, -1, (255, 255, 255), 4)
    cv2.putText(over, f"{stem}  anomaly map (white = ground-truth mask)", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
    cv2.imwrite(os.path.join(OUT, f"{stem}_heatmap.jpg"), cv2.resize(over, (W // 2, H // 2)))

    return {
        "video": row["video"], "noise": row["noise"], "scope": row["scope"], "source": row["source"],
        "gt_frames": f"{gs}-{ge}", "detected_frames": f"{ps}-{pe}" if ps is not None else "-",
        "start_err": (ps - gs) if ps is not None else "", "end_err": (pe - ge) if ps is not None else "",
        "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
        "auc": round(roc, 3), "pixel_iou": round(iou, 3),
        "tp": tp, "fp": fp, "fn": fn,
    }


def main():
    a = parse_args()
    if not os.path.exists("labels.csv"):
        raise SystemExit("ERROR: run this inside the dataset folder (labels.csv not found).")
    with open("labels.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Method 1 - grain discontinuity  (k={a.k}, block={a.block}, clip={a.clip}, smooth={a.smooth})")
    res = [analyse(r, a) for r in rows]

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader(); w.writerows(res)

    print("\n" + "=" * 98)
    print(f"{'video':<9}{'noise':<10}{'scope':<8}{'source':<7}{'GT frames':>12}{'detected':>12}"
          f"{'P':>7}{'R':>7}{'F1':>7}{'AUC':>7}{'IoU':>7}")
    print("-" * 98)
    for r in res:
        print(f"{r['video']:<9}{r['noise']:<10}{r['scope']:<8}{r['source']:<7}{r['gt_frames']:>12}"
              f"{r['detected_frames']:>12}{r['precision']:>7}{r['recall']:>7}{r['f1']:>7}"
              f"{r['auc']:>7}{r['pixel_iou']:>7}")
    TP = sum(r["tp"] for r in res); FP = sum(r["fp"] for r in res); FN = sum(r["fn"] for r in res)
    P = TP / (TP + FP) if TP + FP else 0.0; R = TP / (TP + FN) if TP + FN else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    print("-" * 98)
    print(f"Overall (all frames pooled): precision={P:.3f}  recall={R:.3f}  F1={F:.3f}")
    print(f"Figures and summary.csv saved in {OUT}")


if __name__ == "__main__":
    main()
