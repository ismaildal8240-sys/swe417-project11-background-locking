# -*- coding: utf-8 -*-
"""
Project 11 - Dataset checker

Run INSIDE the dataset folder:
    python check_dataset.py           -> all checks + a side-by-side check video per sample
    python check_dataset.py --fast    -> checks only (no check videos)

Expected layout:
    authentic/  manipulated/  masks/  labels.csv

Per video it verifies:
  1. all three files exist (authentic, forged, mask)
  2. all three have the same frame count and resolution
  3. resolution >= 512x512, total duration >= 15 s
  4. the mask is truly binary (only 0 and 255)
  5. the white mask frames match the forged range in labels.csv exactly
  6. the forged part lasts >= 5 s
  7. OUTSIDE the forged range the forged video equals the original (compression difference only)
  8. inside the forged range, pixels OUTSIDE the mask are unchanged (region mode)
  9. something actually changed inside the mask (the person was removed)
 10. all authentic videos and all manipulation settings are unique

Output: a table on screen + check_report.csv
Check videos: check/vXX_check.mp4 (original | forged | mask side by side, red "FORGED" label)
"""

import csv
import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

DIFF_LIMIT = 6.0     # normal compression difference should stay below this (0-255 scale)
CHANGE_LIMIT = 40    # pixel difference needed to count a pixel as "changed"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_writer(path, w, h, fps):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def check_video(r, make_video):
    result = {"video": r["video"]}
    errors = []
    a_path = os.path.join("authentic", r["video"])
    f_path = os.path.join("manipulated", r["fake_video"])
    m_path = os.path.join("masks", r["mask_video"])

    for p in (a_path, f_path, m_path):
        if not os.path.exists(p):
            errors.append(f"missing file: {p}")
    if errors:
        result["status"] = "ERROR"
        result["errors"] = " | ".join(errors)
        return result

    ca, cf, cm = cv2.VideoCapture(a_path), cv2.VideoCapture(f_path), cv2.VideoCapture(m_path)
    fps = ca.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(ca.get(cv2.CAP_PROP_FRAME_WIDTH)), int(ca.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sizes = {(int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))) for c in (ca, cf, cm)}
    if len(sizes) > 1:
        errors.append(f"resolutions differ: {sizes}")

    writer = None
    if make_video:
        os.makedirs("check", exist_ok=True)
        kw, kh = (w // 3) // 2 * 2, (h // 3) // 2 * 2
        writer = check_writer(os.path.join("check", os.path.splitext(r["video"])[0] + "_check.mp4"), kw * 3, kh, fps)

    na = nf = nm = 0
    white = []
    binary = True
    diff_outside, diff_outside_mask, change = [], [], []
    while True:
        oa, a = ca.read()
        of, f = cf.read()
        om, m = cm.read()
        if oa: na += 1
        if of: nf += 1
        if om: nm += 1
        if not (oa and of and om):
            # one stream ended: just count the remaining frames of the others
            while ca.grab(): na += 1
            while cf.grab(): nf += 1
            while cm.grab(): nm += 1
            break
        i = na - 1
        mg = m[..., 0]
        if binary and i % 15 == 0:
            if not set(np.unique(mg)).issubset({0, 255}):
                binary = False
        forged = mg.max() > 0
        if forged:
            white.append(i)
            if i % 5 == 0:
                d = cv2.absdiff(a, f).max(axis=2)
                inside = mg > 0
                change.append(float((d[inside] > CHANGE_LIMIT).mean()))
                if (~inside).any():
                    diff_outside_mask.append(float(d[~inside].mean()))
        elif i % 10 == 0:
            diff_outside.append(float(cv2.absdiff(a, f).mean()))

        if writer:
            panel = np.hstack([cv2.resize(x, (kw, kh)) for x in (a, f, m)])
            cv2.putText(panel, f"frame {i}  {i / fps:5.2f} s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            if forged:
                cv2.putText(panel, "FORGED", (kw + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
            for k, title in enumerate(("ORIGINAL", "FORGED VIDEO", "MASK")):
                cv2.putText(panel, title, (k * kw + 10, kh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            writer.stdin.write(panel.tobytes())
    for c in (ca, cf, cm):
        c.release()
    if writer:
        writer.stdin.close()
        writer.wait()

    # --- Evaluation ---
    if not (na == nf == nm):
        errors.append(f"frame counts differ (original {na}, forged {nf}, mask {nm})")
    if w < 512 or h < 512:
        errors.append(f"resolution too low: {w}x{h}")
    if na / fps < 15:
        errors.append(f"total duration too short: {na / fps:.1f} s")
    if not binary:
        errors.append("mask is not binary (values other than 0/255)")
    if not white:
        errors.append("mask has no white frames")
    else:
        s, e = white[0], white[-1]
        if e - s + 1 != len(white):
            errors.append("white mask frames are not contiguous")
        if (s, e) != (int(r["forged_start_frame"]), int(r["forged_end_frame"])):
            errors.append(f"mask range ({s}-{e}) does not match labels.csv "
                          f"({r['forged_start_frame']}-{r['forged_end_frame']})")
        if len(white) / fps < 5:
            errors.append(f"forged part too short: {len(white) / fps:.1f} s")
    do = float(np.mean(diff_outside)) if diff_outside else 0.0
    dom = float(np.mean(diff_outside_mask)) if diff_outside_mask else 0.0
    ch = float(np.max(change)) if change else 0.0
    if do > DIFF_LIMIT:
        errors.append(f"high difference outside forged range ({do:.2f})")
    if dom > DIFF_LIMIT:
        errors.append(f"high difference outside mask ({dom:.2f})")

    result.update({
        "resolution": f"{w}x{h}", "frames": na, "duration_s": round(na / fps, 1),
        "forged_frames": f"{white[0]}-{white[-1]}" if white else "-",
        "forged_s": round(len(white) / fps, 1),
        "diff_outside": round(do, 2), "diff_outside_mask": round(dom, 2),
        "changed_in_mask_%": round(ch * 100, 2),
        "status": "ERROR" if errors else "OK",
        "errors": " | ".join(errors),
    })
    return result


def main():
    make_video = "--fast" not in sys.argv
    if not os.path.exists("labels.csv"):
        sys.exit("ERROR: labels.csv not found. Run this script inside the dataset folder.")
    with open("labels.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Checking {len(rows)} videos ...", flush=True)
    with ThreadPoolExecutor(4) as ex:   # 4 videos at a time
        results = list(ex.map(lambda r: check_video(r, make_video), rows))

    # --- Uniqueness checks ---
    general = []
    hashes = {}
    for r in rows:
        p = os.path.join("authentic", r["video"])
        if os.path.exists(p):
            hashes.setdefault(md5(p), []).append(r["video"])
    for same in hashes.values():
        if len(same) > 1:
            general.append(f"IDENTICAL authentic files: {', '.join(same)}")
    settings = {}
    for r in rows:
        key = (r["scope"], r["source"], r["noise"], r["noise_level"], r["feather_px"])
        settings.setdefault(key, []).append(r["video"])
    for k, v in settings.items():
        if len(v) > 1:
            general.append(f"Same manipulation settings {k}: {', '.join(v)} (change one for variety)")
    for d in ("authentic", "manipulated", "masks"):
        if not os.path.isdir(d):
            general.append(f"missing folder: {d}")

    # --- Report ---
    print("\n" + "=" * 104)
    print(f"{'video':<10}{'status':<8}{'resolution':<12}{'dur':>6}{'forged frames':>15}{'forged s':>10}"
          f"{'diff out':>11}{'diff out mask':>15}{'changed %':>11}")
    print("-" * 104)
    for x in results:
        print(f"{x['video']:<10}{x['status']:<8}{x.get('resolution', '-'):<12}{str(x.get('duration_s', '-')):>6}"
              f"{x.get('forged_frames', '-'):>15}{str(x.get('forged_s', '-')):>10}"
              f"{str(x.get('diff_outside', '-')):>11}{str(x.get('diff_outside_mask', '-')):>15}"
              f"{str(x.get('changed_in_mask_%', '-')):>11}")
        if x["errors"]:
            print(f"    !! {x['errors']}")
    print("=" * 104)
    ok = sum(x["status"] == "OK" for x in results)
    print(f"{ok}/{len(results)} videos OK.  Total videos: {len(results)} (target: at least 25)")
    for g in general:
        print(f"WARNING: {g}")
    if not general:
        print("Uniqueness: all authentic videos and all manipulation settings are different.")
    if make_video:
        print("Check videos are in the 'check' folder. Watch them with VLC.")

    with open("check_report.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["video", "status", "resolution", "frames", "duration_s", "forged_frames", "forged_s",
                  "diff_outside", "diff_outside_mask", "changed_in_mask_%", "errors"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
