# -*- coding: utf-8 -*-
"""
Project 11 - Frame-level detectors that work on the cached features (features.py).

Every detector returns (score[t], decision[t]). A higher score means "more likely forged".
All tunable numbers are in PARAMS. They were chosen on v01-v06 only.
"""
import numpy as np
from method1_noise import clean_runs, moving_average, otsu_threshold, separation

PARAMS = {
    # Repetition
    "rep_lag": (0.4, 2.5), "rep_center_s": 2.0, "rep_smooth_s": 0.5, "rep_cells": 0.05,
    "rep_thr": 0.6, "rep_long_s": 1.5,
    # Light and codec
    "jump_s": 0.3, "jump_cells": 0.2, "codec_smooth_s": 1.5,
    # Fusion: weights of the evidence groups, shortest interval, cells used
    "w": {"rep": 1.0, "grain": 1.0, "light": 1.0, "codec": 1.0, "jump": 1.0},
    "min_s": 3.0, "edge_s": 1.0, "fuse_hz": 10, "fuse_cells": 0.2, "jump_full": 10.0,
    "still_cells": 0.05, "still_eps": 0.3, "still_lo": 0.5, "still_hi": 1.5, "w_still": 3.0,
    "edge_near_s": 0.6, "edge_ctx_s": 0.3, "edge_cells": 0.2, "verdict": 3.0,
    # Baselines
    "hsu_k": 2.0, "hsu_frac": 0.1, "wf_n": 30, "wf_m": 0.96, "wf_t": 0.99, "wf_s": 0.99, "cheb_k": 3.0,
}


def odd(x):
    return max(1, int(round(x)) // 2 * 2 + 1)


def top_mean(a, frac):
    """Mean of the largest `frac` share of values in every row."""
    a = a.reshape(len(a), -1)
    k = max(1, int(frac * a.shape[1]))
    return np.partition(a, -k, axis=1)[:, -k:].mean(1)


def two_group_decision(s, fps, k=3.0):
    """Otsu split, accepted only if the groups are more than k robust deviations apart."""
    thr = otsu_threshold(s)
    return clean_runs(s > thr, fps) if separation(s, thr) > k else np.zeros(len(s), bool)


# --------------------------------------------------------------------------- our methods
def grain(f):
    """Method 1: grain discontinuity (same formula as method1_noise.py)."""
    Ns = moving_average(f["N"], 15)
    A = np.abs(np.log((Ns + 0.05) / (np.median(Ns, axis=0) + 0.05)))
    s = np.sort(A.reshape(len(A), -1), axis=1)[:, -max(1, int(0.10 * A[0].size)):].mean(1)
    return s, two_group_decision(s, float(f["fps"]))


def repetition_curve(P, fps, p=PARAMS):
    """
    Does the noise of frame t come back after L frames? For every lag L the noise of the
    sampled pixels (frame minus moving average) is correlated with the noise L frames
    earlier and later. Real sensor noise never repeats, a loop repeats exactly.
    Returns score[t] and the best lag[t] in seconds.
    """
    T, n = len(P), 512
    cells = P.shape[1] // n
    lags = np.arange(int(p["rep_lag"][0] * fps), min(int(p["rep_lag"][1] * fps) + 1, T // 3))
    C = np.zeros((cells, len(lags), T), np.float32)
    for c in range(cells):
        x = P[:, c * n:(c + 1) * n].astype(np.float32) / 64
        x = np.clip(x - moving_average(x, odd(p["rep_center_s"] * fps)), -8, 8)
        x -= x.mean(1, keepdims=True)
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-3
        for j, L in enumerate(lags):
            C[c, j, L:] = np.einsum("ij,ij->i", x[L:], x[:-L])
    w = odd(p["rep_smooth_s"] * fps)
    k = max(1, int(p["rep_cells"] * cells))
    best, arg = np.full(T, -1.0, np.float32), np.zeros(T)
    for j, L in enumerate(lags):
        c = moving_average(C[:, j].T, w)
        back = np.partition(c, -k, axis=1)[:, -k:].mean(1)
        fwd = np.r_[back[L:], np.zeros(L, np.float32)]
        both = np.maximum(back, fwd)
        m = both > best
        best[m], arg[m] = both[m], L / fps
    return best, arg


def repetition(rep, fps, p=PARAMS):
    """Repetition as a detector of its own: long-term mean of the curve above a fixed level."""
    s = moving_average(rep[:, None], odd(p["rep_long_s"] * fps))[:, 0]
    return s, clean_runs(s > p["rep_thr"], fps)


def pool(a, n=4):
    """Average n x n neighbouring blocks: [t, by, bx] -> [t, cells]."""
    h, w = a.shape[1] // n, a.shape[2] // n
    return a[:, :h * n, :w * n].reshape(len(a), h, n, w, n).mean((2, 4)).reshape(len(a), -1)


def jump_curve(f, p=PARAMS):
    """Sudden brightness change: |mean of the next 0.3 s - mean of the last 0.3 s| per cell,
    relative to the cell's usual change; mean of the strongest 20 % of the cells."""
    m, fps = pool(f["M"]).astype(np.float64), float(f["fps"])
    T, w = len(m), max(2, int(p["jump_s"] * fps))
    cs = np.concatenate([np.zeros((1, m.shape[1])), np.cumsum(m, 0)])
    J = np.zeros_like(m)
    J[w:T - w] = np.abs(cs[2 * w:T] - 2 * cs[w:T - w] + cs[:T - 2 * w]) / w
    return top_mean(J / (np.median(J, 0) + 0.05), p["jump_cells"])


def light(f, p=PARAMS):
    """Method 3: the interval between the two strongest light jumps (at least 3 s apart)."""
    J, fps = jump_curve(f, p), float(f["fps"])
    order, gap = np.argsort(J)[::-1], p["min_s"] * fps
    a = order[0]
    b = order[np.flatnonzero(np.abs(order - a) >= gap)[0]]
    a, b = sorted((int(a), int(b)))
    s = np.zeros(len(J))
    s[a:b] = min(J[a], J[b])
    typical = np.median(J)
    pred = np.zeros(len(J), bool)
    pred[a:b] = min(J[a], J[b]) > 3 * typical
    return s + 1e-6 * J, pred


def codec_series(f):
    """H.264 signals, each relative to the median of the same picture type."""
    V = f["V"].astype(np.float64)
    out = []
    for x in (np.log(V[:, 0] + 50), np.log(V[:, 2] + 1), V[:, 4], np.log(V[:, 5] + 0.01)):
        x = x.copy()
        for k in (2, 3):
            m = V[:, 1] == k
            if m.any():
                x[m] -= np.median(x[m])
        x[V[:, 1] == 1] = 0
        out.append(x)
    return np.stack(out, 1)


def codec(f, p=PARAMS):
    """Method 2: how far frame size and motion vectors are from the video's normal level."""
    fps = float(f["fps"])
    x = moving_average(codec_series(f), odd(p["codec_smooth_s"] * fps))
    d = np.abs(x - np.median(x, 0))
    s = np.minimum(d / (np.median(d, 0) * 1.4826 + 1e-3), 10).mean(1)
    return s, two_group_decision(s, fps)


def fuse(f, rep, p=PARAMS, use=("rep", "grain", "light", "codec", "jump", "still")):
    """
    Our method: interval search over all evidence.
    A background-locked segment is one uninterrupted interval [a, b). For every signal we
    measure how much of its variance is explained by "inside [a, b)" versus "outside"
    (R^2 between 0 and 1). This needs no knowledge of the normal level and works in both
    directions (too noisy or too quiet). Repetition must be higher inside. Light jumps at
    a and b add evidence. A frozen scene cannot contain motion, so intervals in which
    the block brightness moves more than outside are penalised ("still"): this is what
    separates a forgery from a person simply walking through an authentic video.
    The interval with the largest weighted sum wins.
    Returns score[t] = best interval containing t minus best interval without t,
    decision[t], and the evidence of the winning interval.
    """
    fps = float(f["fps"])
    T = len(f["N"])
    step = max(1, int(round(fps / p["fuse_hz"])))
    dec = lambda x: moving_average(np.asarray(x, np.float64).reshape(T, -1), odd(fps))[::step]
    sig = {"rep": dec(rep), "grain": dec(np.log(pool(f["N"]) + 0.05)),
           "light": dec(pool(f["M"])), "codec": dec(codec_series(f))}
    n = len(sig["rep"])
    J = np.zeros(n)
    raw = jump_curve(f, p)
    for i in range(n):
        J[i] = raw[max(0, i * step - step):i * step + step].max()
    J = np.clip(np.log(J / (np.median(raw) + 1e-6) + 1e-6) / np.log(p["jump_full"]), 0, 1)

    e, m = int(p["edge_s"] * p["fuse_hz"]), int(p["min_s"] * p["fuse_hz"])
    a, b = np.triu_indices(n + 1, m)
    ok = (a >= e) & (b <= n - e)
    a, b = a[ok], b[ok]
    ln = (b - a).astype(np.float64)
    E = np.zeros(len(a))
    for k, x in sig.items():
        if k not in use:
            continue
        x = x - x.mean(0)
        total = (x ** 2).sum(0) + 1e-9
        cs = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
        q = max(1, int(np.ceil(p["fuse_cells"] * x.shape[1]))) if k != "codec" else x.shape[1]
        for i in range(0, len(a), 20000):
            j = slice(i, i + 20000)
            d = cs[b[j]] - cs[a[j]]                                  # sum inside, sum outside = -d
            r2 = d ** 2 * n / (ln[j] * (n - ln[j]))[:, None] / total
            if k == "rep":
                r2 = np.where(d > 0, r2, 0)
            E[j] += p["w"][k] * np.partition(r2, -q, axis=1)[:, -q:].mean(1)
    if "jump" in use:
        E += p["w"]["jump"] * 0.5 * (J[a] + J[np.minimum(b, n - 1)])
    if "still" in use:
        x = dec(pool(f["M"]))
        x = x - x.mean(0)
        c1 = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
        c2 = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x ** 2, 0)])
        ss = lambda i, j: (c2[j] - c2[i]) - (c1[j] - c1[i]) ** 2 / np.maximum(j - i, 1)[:, None]
        q = max(1, int(p["still_cells"] * x.shape[1]))
        g = sig["grain"] - sig["grain"].mean(0)
        gt = (g ** 2).sum(0) + 1e-9
        g1 = np.concatenate([np.zeros((1, g.shape[1])), np.cumsum(g, 0)])
        for i in range(0, len(a), 20000):
            j = slice(i, i + 20000)
            A, Z = a[j], b[j]
            sd_in = np.sqrt(np.maximum(ss(A, Z), 0) / ln[j][:, None])
            out = ss(np.zeros_like(A), A) + ss(Z, np.full_like(Z, n))
            sd_out = np.sqrt(np.maximum(out, 0) / (n - ln[j])[:, None])
            lr = np.log((sd_in + p["still_eps"]) / (sd_out + p["still_eps"]))
            pen = np.clip((lr - p["still_lo"]) / (p["still_hi"] - p["still_lo"]), 0, 1)
            # judged only in the cells whose grain changes most, i.e. the suspected region
            d = g1[Z] - g1[A]
            r2 = d ** 2 * n / (ln[j] * (n - ln[j]))[:, None] / gt
            top = np.argpartition(r2, -q, axis=1)[:, -q:]
            E[j] -= p["w_still"] * np.take_along_axis(pen, top, 1).mean(1)
    grid = np.full((n + 1, n + 1), -9.0)
    grid[a, b] = E
    # best interval containing frame t: a <= t < b
    left = np.maximum.accumulate(grid, axis=0)                       # max over a <= row
    best_in = np.array([left[t, t + 1:].max() for t in range(n)])
    right = np.maximum.accumulate(grid[::-1], axis=0)[::-1]          # max over a >= row
    best_out = np.array([max(left[t, :t + 1].max(), right[t + 1].max()) for t in range(n)])
    s = np.repeat(best_in - best_out, step)[:T]
    s = np.r_[s, np.full(T - len(s), s[-1])]
    i = int(np.argmax(E))
    pred = np.zeros(T, bool)
    pred[a[i] * step:b[i] * step] = True
    return s, pred, float(E[i])


def edge_sharpness(f, frame, p=PARAMS):
    """Brightness change of one frame step divided by the largest change in the 0.3 s around
    it, best value near `frame`. A pasted segment starts in a single frame (value > 1),
    a person enters gradually (value about 1)."""
    fps = float(f["fps"])
    m = pool(f["M"]).astype(np.float64)
    s = top_mean(np.abs(np.diff(m, axis=0, prepend=m[:1])), p["edge_cells"])
    w, k, best = int(p["edge_near_s"] * fps), int(p["edge_ctx_s"] * fps), 0.0
    for t in range(max(0, frame - w), min(len(s), frame + w + 1)):
        near = np.r_[s[max(0, t - k):max(0, t - 1)], s[t + 2:t + k + 1]]
        if len(near):
            best = max(best, s[t] / (near.max() + 0.05))
    return best


def fuse_verified(f, rep, p=PARAMS):
    """
    Final decision of our method. The interval found by fuse() is reported only if
    evidence + log2(sharpness of the weaker edge) exceeds a fixed level; otherwise the
    video is called authentic. Returns score[t], decision[t], verdict, unverified decision.
    """
    s, pred, E = fuse(f, rep, p)
    i = np.flatnonzero(pred)
    v = E + np.log2(max(min(edge_sharpness(f, i[0], p), edge_sharpness(f, i[-1] + 1, p)), 1e-3))
    return s, pred if v > p["verdict"] else np.zeros(len(pred), bool), float(v), pred


# --------------------------------------------------------------------------- baselines
def hsu2008(f, p=PARAMS):
    """
    Hsu, Hung, Lin, Hsu (MMSP 2008): correlation of the noise residue of each block with
    the previous frame, two-class Gaussian mixture (EM), Bayes threshold.
    Our additions: half resolution, and a frame is forged if enough blocks are forged.
    """
    r = f["R"].reshape(len(f["R"]), -1)
    x = r[:, ::3].ravel()[::5].astype(np.float64)
    m, s = x.mean(), x.std()
    odd_one = np.abs(x - m) >= p["hsu_k"] * s          # pre-classification, Eq. (7)
    if odd_one.sum() < 10:
        return np.zeros(len(r)), np.zeros(len(r), bool)
    mu = np.array([x[~odd_one].mean(), x[odd_one].mean()])
    sd = np.array([x[~odd_one].std(), x[odd_one].std()]) + 1e-4
    pi = np.array([1 - odd_one.mean(), odd_one.mean()])
    logp = lambda v: np.log(pi) - np.log(sd) - (v[..., None] - mu) ** 2 / (2 * sd ** 2)
    for _ in range(50):
        l = logp(x)
        g = np.exp(l - l.max(1, keepdims=True))
        g /= g.sum(1, keepdims=True)
        n = g.sum(0) + 1e-9
        mu, pi = (g * x[:, None]).sum(0) / n, n / len(x)
        sd = np.sqrt((g * (x[:, None] - mu) ** 2).sum(0) / n) + 1e-4
    l = logp(r)
    forged = l[..., 1] > l[..., 0] if pi[1] <= pi[0] else l[..., 0] > l[..., 1]   # forged = smaller class
    frac = forged.mean(1)
    return frac, frac > p["hsu_frac"]


def wf_candidates(f, B, n=30, top=3):
    """For every sub-sequence: min(T), its `top` most similar non-overlapping sub-sequences
    (temporal correlation matrices) and the spatial correlation of their frame pairs."""
    K = f["K"]
    S = len(K) - n + 1
    lo = [(a, b) for a in range(n) for b in range(a)]                    # frame a, earlier frame b
    V = np.stack([K[a:a + S, a - b] for a, b in lo], 1)
    U = V - V.mean(1, keepdims=True)
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
    idx, sim = np.zeros((S, top), int), np.zeros((S, top), np.float32)
    for i in range(0, S, 256):
        c = U[i:i + 256] @ U.T
        r = np.arange(i, min(i + 256, S))
        c[np.abs(r[:, None] - np.arange(S)) < n] = -1                    # no overlap
        idx[r] = np.argpartition(c, -top, axis=1)[:, -top:]
        sim[r] = np.take_along_axis(c, idx[r], 1)
    Bu = np.array(B, np.float32)
    Bu -= Bu.mean(1, keepdims=True)
    Bu /= np.linalg.norm(Bu, axis=1, keepdims=True) + 1e-6
    spa = np.zeros((S, top, n), np.float32)
    for a in range(S):
        for j in range(top):
            b = idx[a, j]
            spa[a, j] = np.einsum("ij,ij->i", Bu[a:a + n], Bu[b:b + n])
    return V.min(1), idx, sim, spa


def wang_farid2007(f, B, p=PARAMS, cand=None):
    """
    Wang & Farid (MM&Sec 2007), frame duplication: compare the temporal correlation
    matrices of all pairs of 30-frame sub-sequences, confirm with the spatial correlation
    matrices, skip static sub-sequences (min T > gamma_m).
    Our simplification: only the 3 most similar partners of a sub-sequence are confirmed.
    """
    n, T = p["wf_n"], len(f["K"])
    mn, idx, sim, spa = cand if cand is not None else wf_candidates(f, B, n)
    score, pred, k = np.zeros(T), np.zeros(T, bool), np.arange(n)
    for a in np.flatnonzero(mn <= p["wf_m"]):
        score[a:a + n] = np.maximum(score[a:a + n], sim[a].max())
        for j in np.flatnonzero(sim[a] > p["wf_t"]):
            hit = k[spa[a, j] > p["wf_s"]]
            pred[a + hit] = pred[idx[a, j] + hit] = True
    return score, pred


def huang2011(f, p=PARAMS):
    """
    Content continuity (Huang et al., J. Nanjing Univ. Nat. Sci. 2011), implemented from the
    description in Wang, Li, Zhang, Ma (JCC 2014, Section 2), not from the original paper:
    |difference of neighbouring inter-frame correlations|, outliers by applying the
    Chebyshev bound twice. Our addition: the segment between the two strongest separate
    outlier groups is reported as forged.
    """
    G, fps = f["G"], float(f["fps"])
    d = np.r_[0, 0, np.abs(np.diff(G[1:]))]
    keep = d <= d.mean() + p["cheb_k"] * d.std()                          # first pass
    out = np.flatnonzero(d > d[keep].mean() + p["cheb_k"] * d[keep].std())  # second pass
    peaks = []
    for i in out[np.argsort(d[out])[::-1]]:
        if all(abs(i - j) > fps for j in peaks):
            peaks.append(i)
        if len(peaks) == 2:
            break
    s = d / (d.max() + 1e-12) * 0.5
    pred = np.zeros(len(d), bool)
    if len(peaks) == 2:
        a, b = sorted(peaks)
        pred[a:b] = True
    return s + pred, pred
