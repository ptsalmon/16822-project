"""Shared code for the "One Lens, Many Views" experiments (16-822).

Data: AnyCalib's predicted rays on FAU fisheye frames (anycalib_fau_results/results/*.npz), ground truth from
lib/fisheye_rays.py (copied unchanged from the download, with calib_kb.json).

Lens model (proposal Sec. 3): r(theta) = f theta + a1 theta^3 + a2 theta^5 about a centre c, one focal for both axes.
Everything is fitted and scored in ORIGINAL-image pixel coordinates: the network-resolution pixel grid is mapped back
with u = (j + 0.5) / sx - 0.5 (real frames were resized anisotropically, 1150x1086 -> 336x308, so a single focal is
only valid in original coordinates).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
from fisheye_rays import angular_error, by_radius, load_real, synthetic  # noqa: E402

DATA = Path(os.environ.get("ANYCALIB_RESULTS", Path.home() / "Downloads/anycalib_fau_results/results"))
REAL = ["LibraryA", "LabRoomA", "ClutterA", "CarparkA"]
SYN = ["LivingroomA", "LivingroomC", "HallwayD", "PoolA", "PoolB"]
SEQS = REAL + SYN
CKPTS = ["anycalib_dist", "anycalib_gen"]
BANDS = (0, 15, 30, 45, 60, 75, 90, 105)


def lens_for(seq):
    return load_real() if seq in REAL else synthetic()


def image_centre(lens):
    return ((lens.W - 1) / 2.0, (lens.H - 1) / 2.0)


def load(seq, ckpt):
    """-> dict(pred (F, h, w, 3) float64 unit rays, uv (h, w, 2) original-image pixels, valid (h, w), lens, frames)"""
    z = np.load(DATA / f"{ckpt}_{seq}.npz")
    pred = z["pred"].astype(np.float64)
    pred /= np.linalg.norm(pred, axis=-1, keepdims=True)
    F, h, w, _ = pred.shape
    lens = lens_for(seq)
    sx, sy = w / lens.W, h / lens.H
    i, j = np.mgrid[0:h, 0:w].astype(np.float64)
    uv = np.stack([(j + 0.5) / sx - 0.5, (i + 0.5) / sy - 0.5], -1)
    return dict(pred=pred, gt=z["gt"].astype(np.float64), uv=uv, valid=z["valid"].astype(bool), lens=lens,
                frames=[str(f) for f in z["frames"]])


def sample_idx(uv, valid, centre, n=3000, bins=10, seed=0):
    """radius-balanced sample of valid pixels (flat indices): equal count per band of pixel radius, so the many
    central pixels do not dominate the fit (proposal Sec. 3)."""
    rng = np.random.default_rng(seed)
    flat = np.flatnonzero(valid.ravel())
    r = np.hypot(uv.reshape(-1, 2)[flat, 0] - centre[0], uv.reshape(-1, 2)[flat, 1] - centre[1])
    edges = np.linspace(0, r.max() + 1e-9, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = flat[(r >= lo) & (r < hi)]
        if len(b):
            out.append(rng.choice(b, min(len(b), n // bins), replace=False))
    return np.concatenate(out)


def _design(d):
    rho = np.hypot(d[:, 0], d[:, 1])
    th = np.arctan2(rho, d[:, 2])
    e = d[:, :2] / np.maximum(rho, 1e-15)[:, None]
    return th, e


def fit_lens(rays, uv, centre, refine_centre=False, loss="huber", f_scale=5.0, n_coef=3):
    """Robust fit of (f, a1, a2) [+ (cx, cy)] to rays (N, 3) seen at pixels uv (N, 2).
    Residual: u - pi(d; K) in original pixels; rho = Huber with scale f_scale px (proposal Sec. 3).
    n_coef=4 adds a3 theta^7 (the proposal's "one additional distortion coefficient").
    -> dict(f, a1, a2, cx, cy, seconds)"""
    t0 = time.perf_counter()
    th, e = _design(rays)
    T = np.stack([th ** (2 * i + 1) for i in range(n_coef)], -1)
    A = (T[:, None, :] * e[:, :, None]).reshape(-1, n_coef)
    b = (uv - np.asarray(centre)).reshape(-1)
    p0 = np.linalg.lstsq(A, b, rcond=None)[0]                       # linear initialisation
    if refine_centre:
        def res(p):
            r = T @ p[:n_coef]
            return (np.asarray(p[n_coef:]) + r[:, None] * e - uv).ravel()
        x0 = np.r_[p0, centre]
    else:
        def res(p):
            return A @ p - b
        x0 = p0
    if loss == "linear":
        p = x0 if not refine_centre else least_squares(res, x0, method="lm").x
    else:
        p = least_squares(res, x0, loss=loss, f_scale=f_scale, x_scale="jac").x
    cx, cy = (p[n_coef], p[n_coef + 1]) if refine_centre else centre
    K = dict(f=float(p[0]), a1=float(p[1]), a2=float(p[2]), cx=float(cx), cy=float(cy), seconds=time.perf_counter() - t0)
    if n_coef == 4:
        K["a3"] = float(p[3])
    return K


def r_of(K, th):
    return K["f"] * th + K["a1"] * th**3 + K["a2"] * th**5 + K.get("a3", 0.0) * th**7


def increasing_until(K, th_hi=np.radians(120)):
    """largest angle (rad) up to which r(theta) is positive and increasing (proposal's monotonicity check)"""
    th = np.linspace(0, th_hi, 24001)
    r = r_of(K, th)
    bad = (np.diff(r) <= 0) | (r[1:] <= 0)
    return th[int(np.argmax(bad))] if bad.any() else th_hi


class Evaluator:
    """Scores a fitted lens against the true rays on the original image (every `step`-th pixel, valid pixels only)."""

    def __init__(self, lens, step=4):
        self.lens = lens
        self.uv = lens.pixel_grid(step)
        gt, ok = lens.pixel_to_ray(self.uv)
        self.uv, self.gt = self.uv[ok], gt[ok]
        self.tdeg = np.degrees(np.arccos(np.clip(self.gt[:, 2], -1, 1)))

    def rays(self, K):
        """inverse of the fitted lens on its increasing branch; pixels beyond it get NaN ("no ray")"""
        th_hi = increasing_until(K)
        th = np.linspace(0, th_hi, 20001)
        r = r_of(K, th)
        x, y = self.uv[:, 0] - K["cx"], self.uv[:, 1] - K["cy"]
        rr = np.hypot(x, y)
        t = np.interp(rr, r, th)
        t = np.where(rr <= r[-1], t, np.nan)
        c, s = x / np.maximum(rr, 1e-15), y / np.maximum(rr, 1e-15)
        return np.stack([np.sin(t) * c, np.sin(t) * s, np.cos(t)], -1)

    def theta_err_signed(self, K):
        """fitted minus true angle (deg) per pixel: > 0 means the fitted lens is too wide (focal too small)"""
        d = self.rays(K)
        return np.degrees(np.arccos(np.clip(d[:, 2], -1, 1))) - self.tdeg

    def score(self, K):
        err = angular_error(self.rays(K), self.gt)
        ok = np.isfinite(err)
        return dict(median=float(np.median(err[ok])) if ok.any() else float("nan"),
                    p90=float(np.percentile(err[ok], 90)) if ok.any() else float("nan"),
                    no_ray=float(1 - ok.mean()),
                    bands={k: v[1] for k, v in by_radius(err, self.tdeg, BANDS).items()},
                    err=err)


def frame_samples(D, centre, n=3000, seed=0, bins=10):
    """per frame: (rays (N, 3), uv (N, 2)) on a radius-balanced sample of valid pixels (bins=1: uniform sample)"""
    out = []
    for k in range(D["pred"].shape[0]):
        idx = sample_idx(D["uv"], D["valid"], centre, n=n, bins=bins, seed=seed + k)
        out.append((D["pred"][k].reshape(-1, 3)[idx], D["uv"].reshape(-1, 2)[idx]))
    return out


def fit_frames(samples, frames, centre, **kw):
    rays = np.concatenate([samples[k][0] for k in frames])
    uv = np.concatenate([samples[k][1] for k in frames])
    return fit_lens(rays, uv, centre, **kw)
