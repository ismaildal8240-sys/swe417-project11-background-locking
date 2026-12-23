# -*- coding: utf-8 -*-
"""
Project 11 - Feature extraction (one pass over every forged video)

All detectors and baselines read these cached features, so every video is decoded
only once and thresholds can be changed without reading the videos again.

Per frame (gray, half resolution unless noted):
  N   Method 1: mean |frame - previous frame| (clipped at 20) in 16x16 blocks
  M   Method 3: mean brightness of 16x16 blocks
  P   Repetition: 512 sampled pixels in each cell of a 12x8 grid
  R   Baseline Hsu 2008: correlation of the noise residue with the previous frame,
      16x16 blocks; residue = frame - wavelet/Wiener denoised frame
  G   Baseline Wang 2014: gray-value correlation with the previous frame
  K,B Baseline Wang & Farid 2007 (frame down-sampled by 8): correlation with the 29
      previous frames, and the 15x15-block spatial correlation matrix
  V   Method 2: H.264 data (packet size, picture type, motion vector statistics)

Usage (inside the dataset folder):
  python code/features.py CACHE_DIR [--set manipulated|authentic] [--workers 6] [v01 v02 ...]
Requirements: pip install opencv-python numpy av PyWavelets
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import av
import cv2
import numpy as np
import pywt
from av.codec.context import Flags2

BLOCK, CLIP, SAMPLES, NSEQ, WAVELET = 16, 20.0, 512, 30, "db4"


def blocks(a, b=BLOCK):
    """View of a 2-D array as [by, bx, b*b] non-overlapping blocks."""
    h, w = a.shape[0] // b, a.shape[1] // b
    return a[:h * b, :w * b].reshape(h, b, w, b).swapaxes(1, 2).reshape(h, w, b * b)


def denoise(img, var0=25.0):
    """Wavelet Wiener filter used by Hsu et al. (4 levels, sigma0 = 5, windows 3, 5, 7, 9)."""
    coef = pywt.wavedec2(img, WAVELET, level=4, mode="periodization")
    out = [coef[0]]
    for bands in coef[1:]:
        new = []
        for c in bands:
            c = np.ascontiguousarray(c, np.float32)
            var = None
            for w in (3, 5, 7, 9):
                v = np.maximum(cv2.blur(c * c, (w, w)) - var0, 0)
                var = v if var is None else np.minimum(var, v)
            new.append(c * var / (var + var0))
        out.append(tuple(new))
    return pywt.waverec2(out, WAVELET, mode="periodization")[:img.shape[0], :img.shape[1]]


def unit(x, axis=-1):
    x = x - x.mean(axis=axis, keepdims=True)
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-6)


def sample_index(h, w):
    """Fixed pseudo-random pixel positions: 96 cells x SAMPLES pixels."""
    rng = np.random.default_rng(417)
    gy, gx = (8, 12) if w >= h else (12, 8)
    ys, xs = np.linspace(0, h, gy + 1).astype(int), np.linspace(0, w, gx + 1).astype(int)
    idx = []
    for a in range(gy):
        for b in range(gx):
            cw = xs[b + 1] - xs[b]
            k = np.sort(rng.choice((ys[a + 1] - ys[a]) * cw, SAMPLES, replace=False))
            idx.append((ys[a] + k // cw) * w + xs[b] + k % cw)
    return np.concatenate(idx)


def codec_features(path):
    """One row per displayed frame: bytes, type (1 I, 2 P, 3 B), motion statistics."""
    c = av.open(path)
    s = c.streams.video[0]
    s.codec_context.flags2 |= Flags2.export_mvs
    size = {p.pts: p.size for p in c.demux(s) if p.pts is not None}
    c.seek(0)
    rows = []
    for f in c.decode(s):
        n = cov = zero = mag = 0.0
        d = f.side_data.get("MOTION_VECTORS")
        if d is not None:
            a = d.to_ndarray()
            if len(a):
                ar = a["w"].astype(np.float32) * a["h"]
                m = np.hypot(a["motion_x"].astype(np.float32), a["motion_y"].astype(np.float32)) / 4
                n, cov = len(a), float(ar.sum()) / (f.width * f.height)
                zero = float(ar[m == 0].sum() / max(ar.sum(), 1))
                mag = float((np.minimum(m, 16) * ar).sum() / max(ar.sum(), 1))
        rows.append((size.get(f.pts, 0), int(f.pict_type), n, cov, zero, mag))
    c.close()
    return np.array(rows, np.float32)


def extract(path, out):
    cv2.setNumThreads(2)
    t0 = time.time()
    cap = cv2.VideoCapture(path)
    fps, T = cap.get(cv2.CAP_PROP_FPS), 0
    while cap.grab():
        T += 1
    cap.release()
    cap = cv2.VideoCapture(path)
    os.makedirs(out, exist_ok=True)
    N, M, R, G, K = [], [], [], [], np.zeros((T, NSEQ), np.float32)
    prev = prev_res = prev_unit = None
    ring = []
    for t in range(T):
        ok, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(gray.astype(np.float32), (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
        if t == 0:
            idx = sample_index(*g.shape)
            P = np.lib.format.open_memmap(f"{out}/P.npy", "w+", np.uint16, (T, len(idx)))
            tri = None
        P[t] = np.round(g.ravel()[idx] * 64)
        M.append(blocks(g).mean(-1))
        crop = g[:g.shape[0] // 16 * 16, :g.shape[1] // 16 * 16]
        res = unit(blocks(crop - denoise(crop)))
        gu = unit(g.ravel())
        if prev is None:
            N.append(None); R.append(None); G.append(1.0)
        else:
            N.append(blocks(np.minimum(np.abs(g - prev), CLIP)).mean(-1))
            R.append((res * prev_res).sum(-1))
            G.append(float(gu @ prev_unit))
        prev, prev_res, prev_unit = g, res, gu
        small = cv2.resize(gray.astype(np.float32), (gray.shape[1] // 8, gray.shape[0] // 8), interpolation=cv2.INTER_AREA)
        su = unit(small.ravel())
        ring = [su] + ring[:NSEQ - 1]
        K[t, :len(ring)] = [su @ r for r in ring]
        bu = unit(blocks(small, 15).reshape(-1, 225))
        if tri is None:
            tri = np.triu_indices(len(bu), 1)
            B = np.lib.format.open_memmap(f"{out}/B.npy", "w+", np.float16, (T, len(tri[0])))
        B[t] = (bu @ bu.T)[tri]
    cap.release()
    N[0], R[0] = N[1], R[1]
    V = codec_features(path)
    np.savez(f"{out}/f.npz", N=np.float32(N), M=np.float32(M), R=np.float32(R), G=np.float64(G), K=K, V=V,
             fps=fps, size=frame.shape[:2])
    return T, len(V), time.time() - t0


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cache")
    a.add_argument("--set", default="manipulated", choices=["manipulated", "authentic"])
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("only", nargs="*")
    a = a.parse_args()
    rows = list(csv.DictReader(open("labels.csv", encoding="utf-8")))
    jobs = []
    for r in rows:
        v = r["video"][:-4]
        out = f"{a.cache}/{a.set}/{v}"
        if (not a.only or v in a.only) and not os.path.exists(out + "/f.npz"):
            jobs.append((int(r["total_frames"]) * int(r["width"]) * int(r["height"]), v,
                         f"{a.set}/" + r["fake_video" if a.set == "manipulated" else "video"], out))
    jobs.sort(reverse=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(extract, j[2], j[3]): j[1] for j in jobs}
        for f in as_completed(fut):
            T, nv, s = f.result()
            print(f"{fut[f]}: {T} frames, {nv} codec rows, {s:.0f} s", flush=True)


if __name__ == "__main__":
    main()
