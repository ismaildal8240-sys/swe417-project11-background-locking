# -*- coding: utf-8 -*-
"""
Project 11 - Background-Locking forgery + ground-truth mask generator

For every row in settings.csv this script:
  1) takes the time range in which a person is visible (entry - exit),
  2) covers that range with footage captured while the scene was EMPTY
     (a single frozen frame, or a short looped clip),
  3) injects synthetic camera grain/noise so the frozen region mimics a live feed,
  4) writes the forged video (H.264 .mp4) and a binary mask video (lossless FFV1 .avi),
  5) writes a preview image for visual checking and a labels.csv describing every forgery.

Mask convention: forged pixel = 255 (white), authentic pixel = 0 (black).

Optional settings column "align" (yes/no, default no): for cameras that drift
slightly (phones), the frozen image is moved and brightness-matched so that it
lines up with the real frames just before and just after the forged range
(ECC rigid alignment + per-channel gain, interpolated over the range).

Usage:
    python forge.py settings.csv
Requirements:
    pip install opencv-python numpy      (ffmpeg must be on PATH)
"""

import csv
import os
import subprocess
import sys

import cv2
import numpy as np

MARGIN_S = 1.0        # freeze starts 1 s before entry and ends 1 s after exit
MIN_FORGED_S = 5.0    # assignment requirement: forged part must last >= 5 s
LOOP_S = 1.5          # length of the empty clip repeated in 'loop' mode
REAL_NOISE_S = 1.0    # length of the empty clip used to harvest real sensor noise
OUT = "output"

rng = np.random.default_rng(417)  # fixed seed -> reproducible dataset


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def video_info(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"ERROR: cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = 0
    while cap.grab():          # count frames exactly (container metadata can be inaccurate)
        n += 1
    cap.release()
    return fps, w, h, n


def read_frames(path, indices):
    """Read the requested frame indices and return them as {index: frame}."""
    wanted = set(indices)
    last = max(wanted)
    cap = cv2.VideoCapture(path)
    frames, i = {}, 0
    while i <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            frames[i] = frame
        i += 1
    cap.release()
    return frames


def ffmpeg_writer(path, w, h, fps, mask=False):
    """Open an ffmpeg process that receives raw frames through a pipe."""
    if mask:
        # Lossless, so the black/white edges stay exact
        inp, out = ["-pix_fmt", "gray"], ["-c:v", "ffv1", "-pix_fmt", "gray"]
    else:
        inp = ["-pix_fmt", "bgr24"]
        out = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
    cmd = (["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo"] + inp +
           ["-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-"] + out + [path])
    try:
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)
    except FileNotFoundError:
        sys.exit("ERROR: ffmpeg not found. Make sure it is installed and on PATH.")


def find_region(path, clean, start, end, w, h):
    """
    Automatically find the area the person moves through during the forged range:
    compare every frame with the clean (empty) frame, accumulate changed pixels,
    and return a padded bounding rectangle around all of them.
    """
    clean_gray = cv2.GaussianBlur(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), (21, 21), 0)
    counter = np.zeros((h, w), np.uint16)
    cap = cv2.VideoCapture(path)
    i = 0
    while i < end:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= start:
            gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
            counter += (cv2.absdiff(gray, clean_gray) > 30).astype(np.uint16)
        i += 1
    cap.release()

    changed = (counter >= 3).astype(np.uint8)          # changed in at least 3 frames
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if changed.sum() == 0:
        return None
    ys, xs = np.nonzero(changed)
    pad = 60
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(w, xs.max() + pad), min(h, ys.max() + pad)
    if (x1 - x0) * (y1 - y0) > 0.7 * w * h:            # almost the whole frame changed
        return None
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def add_noise(base, kind, level):
    """Add FRESH random noise to the frozen image on every frame (live-feed imitation)."""
    if kind == "gaussian":
        n = rng.normal(0.0, level, base.shape)
    elif kind == "poisson":
        # Signal-dependent noise: stronger in bright areas, like a real sensor
        std = level * 4.0 * np.sqrt(base / 255.0)
        n = rng.normal(0.0, 1.0, base.shape) * std
    else:
        return base
    return base + n


def estimate_alignment(src, dst):
    """
    Camera drift between two EMPTY frames: a rigid (euclidean) motion found with
    OpenCV's ECC algorithm on downscaled grayscale images, plus a per-channel
    gain that matches brightness. Returns (angle, tx, ty, gains) or None.
    """
    s = 4
    a = cv2.cvtColor(cv2.resize(src, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(cv2.resize(dst, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    a = cv2.GaussianBlur(a, (5, 5), 0).astype(np.float32)
    b = cv2.GaussianBlur(b, (5, 5), 0).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(b, a, warp, cv2.MOTION_EUCLIDEAN,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    except cv2.error:
        return None
    angle = float(np.arctan2(warp[1, 0], warp[0, 0]))
    tx, ty = float(warp[0, 2]) * s, float(warp[1, 2]) * s
    M = make_matrix(angle, tx, ty)
    h, w = src.shape[:2]
    warped = cv2.warpAffine(src, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REFLECT)
    gains = np.clip(dst.reshape(-1, 3).mean(0) / np.maximum(warped.reshape(-1, 3).mean(0), 1), 0.8, 1.25)
    return angle, tx, ty, gains.astype(np.float32)


def make_matrix(angle, tx, ty):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, tx], [s, c, ty]], np.float32)


# ----------------------------------------------------------------------------
# Forge one video
# ----------------------------------------------------------------------------
def forge(row, labels):
    global rng
    rng = np.random.default_rng(417)   # reseed: the result does not depend on the other rows
    name = row["video"].strip()
    path = name if os.path.exists(name) else name + ".avi"
    stem = os.path.splitext(os.path.basename(path))[0]
    entry, exit_ = float(row["entry_s"]), float(row["exit_s"])
    scope = row["scope"].strip()              # full / region
    source = row["source"].strip()            # frame / loop
    noise = row["noise"].strip()              # none / gaussian / poisson / real
    level = float(row["level"] or 0)
    feather = int(float(row["feather_px"] or 0))
    clean_s = float(row.get("clean_s") or 3)
    manual_region = (row.get("region") or "").strip()
    align = (row.get("align") or "").strip().lower() in ("1", "yes", "y", "true")

    print(f"\n=== {stem} ===")
    fps, w, h, n = video_info(path)
    print(f"  {w}x{h}, {fps:.0f} fps, {n} frames ({n / fps:.1f} s)")

    # --- Forged range (frame indices, end exclusive) ---
    start = max(0, int(round((entry - MARGIN_S) * fps)))
    end = min(n, int(round((exit_ + MARGIN_S) * fps)))
    if (end - start) < MIN_FORGED_S * fps:
        end = min(n, start + int(np.ceil(MIN_FORGED_S * fps)))
    clean_i = int(round(clean_s * fps))
    window = int(round((LOOP_S if source == "loop" else REAL_NOISE_S) * fps))
    if clean_i + window >= start:
        sys.exit(f"ERROR ({stem}): clean_s ({clean_s}) is too close to the entry time. Pick an earlier second.")

    # --- Prepare the clean (empty scene) source ---
    needed = [clean_i]
    if source == "loop" or noise == "real":
        needed = list(range(clean_i, clean_i + window))
    empty = read_frames(path, needed)
    clean = empty[clean_i]
    loop = [empty[i] for i in sorted(empty)] if source == "loop" else None

    real_residuals, mean_bg = None, None
    if noise == "real":
        # Mean of empty frames = noise-free scene; each frame minus the mean = real sensor noise
        # (summed frame by frame: a 60 fps Full HD stack would need > 1.5 GB of RAM)
        total = np.zeros((h, w, 3), np.float32)
        for i in empty:
            total += empty[i]
        mean_bg = total / len(empty)
        real_residuals = [(empty[i] - mean_bg).astype(np.float16) for i in sorted(empty)]

    # --- Optional drift compensation (handheld / phone cameras) ---
    # The clean frame was taken seconds before the forged range. If the camera
    # drifted or the auto-exposure changed meanwhile, the scene "jumps" when the
    # freeze starts and ends. We measure the drift against the real frames just
    # BEFORE and just AFTER the forged range (both empty) and move the frozen
    # image smoothly from the first to the second over the forged range.
    align_a = align_b = None
    if align:
        b = read_frames(path, [max(0, start - 1), min(n - 1, end)])
        align_a = estimate_alignment(clean, b[max(0, start - 1)])
        align_b = estimate_alignment(clean, b[min(n - 1, end)])
        if align_a is None or align_b is None:
            print("  WARNING: alignment failed, frozen image is not moved.")
            align_a = align_b = None
        else:
            print(f"  Drift at start: dx={align_a[1]:.1f}px dy={align_a[2]:.1f}px rot={np.degrees(align_a[0]):.2f}deg | "
                  f"at end: dx={align_b[1]:.1f}px dy={align_b[2]:.1f}px rot={np.degrees(align_b[0]):.2f}deg")

    def place(img, k):
        """Move/brighten the frozen image for forged frame k (identity when not aligning)."""
        if align_a is None:
            return img
        t = k / max(1, (end - start - 1))
        ang = (1 - t) * align_a[0] + t * align_b[0]
        tx = (1 - t) * align_a[1] + t * align_b[1]
        ty = (1 - t) * align_a[2] + t * align_b[2]
        g = (1 - t) * align_a[3] + t * align_b[3]
        out = cv2.warpAffine(img, make_matrix(ang, tx, ty), (w, h),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        return out.astype(np.float32) * g

    # --- Which pixels are forged? (alpha map) ---
    if scope == "full":
        alpha = np.ones((h, w), np.float32)
        region = (0, 0, w, h)
    else:
        if manual_region:
            region = tuple(int(v) for v in manual_region.split())
        else:
            region = find_region(path, clean, start, end, w, h)
            if region is None:
                print("  WARNING: region not found automatically, using full frame.")
                region, scope = (0, 0, w, h), "full"
        x, y, rw, rh = region
        alpha = np.zeros((h, w), np.float32)
        alpha[y:y + rh, x:x + rw] = 1.0
        if feather > 0:                        # soft blending edge
            k = feather * 2 + 1
            alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    alpha3 = alpha[..., None]
    mask_frame = ((alpha > 0.01) * 255).astype(np.uint8)
    empty_mask = np.zeros((h, w), np.uint8)

    # --- Write ---
    for d in ("manipulated", "masks", "previews"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
    fake_path = f"{OUT}/manipulated/{stem}_fake.mp4"
    mask_path = f"{OUT}/masks/{stem}_mask.avi"
    vw = ffmpeg_writer(fake_path, w, h, fps)
    mw = ffmpeg_writer(mask_path, w, h, fps, mask=True)

    middle = (start + end) // 2
    preview = None
    cap = cv2.VideoCapture(path)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if start <= i < end:
            k = i - start
            if noise == "real":
                bg = place(mean_bg, k) if align_a is not None else mean_bg
                fake = bg + real_residuals[k % len(real_residuals)].astype(np.float32) * (level if level > 0 else 1.0)
            else:
                base = place(loop[k % len(loop)] if loop else clean, k)
                fake = add_noise(np.asarray(base, np.float32), noise, level)
            out = alpha3 * fake + (1.0 - alpha3) * frame.astype(np.float32)
            out = np.clip(out, 0, 255).astype(np.uint8)
            m = mask_frame
            if i == middle:
                preview = (frame.copy(), out.copy())
        else:
            out, m = frame, empty_mask
        vw.stdin.write(out.tobytes())
        mw.stdin.write(m.tobytes())
        i += 1
    cap.release()
    vw.stdin.close(); mw.stdin.close()
    vw.wait(); mw.wait()

    # --- Preview: original | forged | mask ---
    if preview:
        o, f = preview
        m3 = cv2.cvtColor(mask_frame, cv2.COLOR_GRAY2BGR)
        small = [cv2.resize(x, (w // 3, h // 3)) for x in (o, f, m3)]
        cv2.imwrite(f"{OUT}/previews/{stem}_preview.jpg", np.hstack(small))

    dur = (end - start) / fps
    print(f"  Forged range: frames {start}-{end - 1}  ({start / fps:.2f}-{end / fps:.2f} s, {dur:.1f} s)")
    print(f"  Scope: {scope}  region(x,y,w,h): {region}  source: {source}  noise: {noise} {level}")
    labels.append({
        "video": os.path.basename(path), "fake_video": os.path.basename(fake_path),
        "mask_video": os.path.basename(mask_path), "width": w, "height": h,
        "fps": round(fps, 3), "total_frames": n,
        "forged_start_frame": start, "forged_end_frame": end - 1,
        "forged_start_s": round(start / fps, 3), "forged_end_s": round((end - 1) / fps, 3),
        "forged_duration_s": round(dur, 2), "scope": scope,
        "region_x": region[0], "region_y": region[1], "region_w": region[2], "region_h": region[3],
        "source": source, "noise": noise, "noise_level": level,
        "feather_px": feather, "clean_frame": clean_i,
        "aligned": "yes" if align_a is not None else "no",
    })


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python forge.py settings.csv")
    with open(sys.argv[1], newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f, delimiter=";") if r.get("video", "").strip()]

    labels = []
    for r in rows:
        forge(r, labels)

    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(labels[0].keys()))
        writer.writeheader()
        writer.writerows(labels)
    print(f"\nDone. {len(labels)} videos processed. Results are in '{OUT}'.")


if __name__ == "__main__":
    main()
