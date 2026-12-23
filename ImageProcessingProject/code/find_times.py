# -*- coding: utf-8 -*-
"""
Project 11 - Entry / exit time finder

For every video it finds the first and last second in which a person (or the
person's shadow) is visible, so that entry_s / exit_s in settings.csv can be filled.

Idea
  1. Two references of the empty scene: the median image of seconds 1-3 and the
     median image of the last 2.5-0.5 seconds.
  2. A pixel counts as "person" only if it differs from BOTH references. An object
     the person moved matches one of the two, so it raises no false alarm.
  3. Every frame is brightness-matched to each reference (auto-exposure changes).
  4. The largest connected changed blob is measured in every sampled frame. The
     person is present while it exceeds MIN_AREA for at least MIN_RUN_S seconds.

Warnings are printed when the scene does not look empty around second 3 or at the
end, or when there is too little empty time for forge.py.

Times are frame_index / fps, the same convention as forge.py.

Usage:
  python find_times.py OUT_DIR FOLDER [FOLDER ...]
Output:
  OUT_DIR/times.csv and one contact sheet per video (OUT_DIR/vXX_times.jpg)
Requirements: pip install opencv-python numpy
"""

import csv
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

WORK_LONG = 480      # longer image side used for the analysis (pixels)
SAMPLE_FPS = 15      # frames analysed per second
DIFF_T = 18          # pixel difference (0-255) that counts as a change
MIN_AREA = 0.0010    # smallest blob, as a fraction of the frame
MIN_RUN_S = 0.25     # the blob must last at least this long
WORKERS = int(os.environ.get("WORKERS", 4))   # parallel videos (about 0.5 GB RAM each)


def load(path):
    """Return small frames sampled at about SAMPLE_FPS, their indices, fps and frame count."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / SAMPLE_FPS)))
    frames, idx, i = [], [], 0
    while cap.grab():
        if i % step == 0:
            ok, f = cap.retrieve()
            if ok:
                s = WORK_LONG / max(f.shape[:2])
                f = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                frames.append(cv2.GaussianBlur(f, (5, 5), 0))
                idx.append(i)
        i += 1
    cap.release()
    return frames, np.array(idx), fps, i


def change_map(frame, ref):
    """Largest per-channel difference after matching the median brightness ratio."""
    f, r = frame.astype(np.float32), ref.astype(np.float32)
    ok = (r > 20) & (r < 235)
    gain = float(np.median((f[ok] + 1) / (r[ok] + 1))) if ok.any() else 1.0
    return np.abs(f / np.clip(gain, 0.7, 1.4) - r).max(axis=2)


def biggest_blob(binary):
    """Area fraction of the largest connected component, and its mask."""
    b = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b)
    if n < 2:
        return 0.0, b
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return stats[k, cv2.CC_STAT_AREA] / b.size, (lab == k).astype(np.uint8)


def long_runs(flags, min_len):
    out, start = [], None
    for i, v in enumerate(list(flags) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i - 1))
            start = None
    return out


def analyse(job):
    path, out_dir = job
    cv2.setNumThreads(2)
    name = os.path.basename(path)
    frames, idx, fps, n = load(path)
    if len(frames) < 10:
        return {"video": name, "warnings": "could not read the video"}
    t, dur = idx / fps, n / fps

    head = np.flatnonzero((t >= 1) & (t <= 3))
    tail = np.flatnonzero((t >= dur - 2.5) & (t <= dur - 0.5))
    ref_a = np.median([frames[i] for i in head], axis=0)
    ref_b = np.median([frames[i] for i in tail], axis=0)

    area = np.zeros(len(frames))
    area_a = np.zeros(len(frames))   # against the start reference only
    area_b = np.zeros(len(frames))   # against the end reference only
    for i, f in enumerate(frames):
        da, db = change_map(f, ref_a), change_map(f, ref_b)
        area[i] = biggest_blob(np.minimum(da, db) > DIFF_T)[0]
        area_a[i] = biggest_blob(da > DIFF_T)[0]
        area_b[i] = biggest_blob(db > DIFF_T)[0]

    runs = long_runs(area > MIN_AREA, max(2, int(round(MIN_RUN_S * SAMPLE_FPS))))
    warn = []
    if area_a[head].max() > MIN_AREA:
        warn.append("scene moves during seconds 1-3")
    if area_b[tail].max() > MIN_AREA:
        warn.append("scene moves during the last seconds")
    changed = biggest_blob(change_map(ref_b, ref_a) > DIFF_T)[0]
    if changed > MIN_AREA:
        warn.append(f"start and end scenes differ ({changed * 100:.1f}% blob): check the sheet")

    res = {"video": name, "fps": round(fps, 2), "duration_s": round(dur, 1)}
    if runs:
        i0, i1 = runs[0][0], runs[-1][1]
        entry, exit_ = t[i0], t[i1]
        gaps = [f"{t[a[1]]:.1f}-{t[b[0]]:.1f}" for a, b in zip(runs, runs[1:]) if t[b[0]] - t[a[1]] > 1]
        if entry < 5.6:   # clean_s 3 + 1.5 s loop + 1 s margin
            warn.append(f"only {entry:.1f} s empty before entry (clean_s must be earlier)")
        if dur - exit_ < 1.5:
            warn.append("person visible until (almost) the end")
        res.update(entry_s=round(entry, 2), exit_s=round(exit_, 2),
                   forged_s=round(exit_ - entry + 2, 1), empty_gaps=" ".join(gaps),
                   max_area_pct=round(area.max() * 100, 1))
        shots = [3, entry - 1, entry, entry + 0.5, (entry + exit_) / 2, exit_ - 0.5, exit_, exit_ + 1, dur - 0.5]
        titles = ["3 s", "entry-1", "ENTRY", "entry+.5", "middle", "exit-.5", "EXIT", "exit+1", "end"]
    else:
        warn.append("no person found")
        shots = list(np.linspace(1, dur - 0.5, 9))
        titles = ["-"] * 9
    res["warnings"] = " | ".join(warn)

    # --- contact sheet: detected blob outlined in red, area curve underneath ---
    tiles = []
    for s, title in zip(shots, titles):
        i = int(np.argmin(np.abs(t - s)))
        img = frames[i].copy()
        _, m = biggest_blob(np.minimum(change_map(img, ref_a), change_map(img, ref_b)) > DIFF_T)
        if area[i] > MIN_AREA:
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, (0, 0, 255), 1)
        cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(img, f"{title} {t[i]:.1f}s", (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(img)
    sheet = np.hstack(tiles)
    W, H = sheet.shape[1], 110
    plot = np.full((H, W, 3), 255, np.uint8)
    x = (t / dur * (W - 1)).astype(int)
    y = H - 5 - (np.sqrt(area / max(area.max(), 1e-6)) * (H - 25)).astype(int)
    cv2.polylines(plot, [np.stack([x, y], 1).astype(np.int32)], False, (0, 0, 0), 1)
    if runs:
        for s in (entry, exit_):
            cv2.line(plot, (int(s / dur * W), 0), (int(s / dur * W), H), (0, 0, 255), 2)
    cv2.putText(plot, f"{name}  {dur:.1f} s  (sqrt of changed area over time)", (6, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 0, 0), 1)
    cv2.imwrite(os.path.join(out_dir, os.path.splitext(name)[0] + "_times.jpg"), np.vstack([sheet, plot]))
    return res


def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: python find_times.py OUT_DIR FOLDER [FOLDER ...]")
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    paths = [p for d in sys.argv[2:] for p in sorted(glob.glob(os.path.join(d, "*.mp4")))]
    if not paths:
        sys.exit("ERROR: no .mp4 files found.")
    rows = []
    with ProcessPoolExecutor(min(WORKERS, len(paths))) as ex:
        for r in ex.map(analyse, [(p, out_dir) for p in paths]):
            rows.append(r)
            print(f"{r['video']:<9} {r.get('duration_s', '-'):>6} s  entry {r.get('entry_s', '-'):>6}  "
                  f"exit {r.get('exit_s', '-'):>6}  gaps [{r.get('empty_gaps', '')}]  {r['warnings']}", flush=True)
    fields = ["video", "fps", "duration_s", "entry_s", "exit_s", "forged_s", "empty_gaps", "max_area_pct", "warnings"]
    with open(os.path.join(out_dir, "times.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
