"""Target calibration of the FAU fisheye lens (Fujinon FE185C057HA-1, 185 deg) from the data set's 39 checkerboard images.

Board: 8 x 5 squares of 115 mm (7 x 4 inner corners). The corners are hard to detect directly in the fisheye image, so:
  1. a rough equidistant model (r = f0 * theta) is set from the image circle: its centre and radius come from the
     vignetting (mean brightness over all images), with the circle's radius at 92.5 deg (185 deg field of view);
  2. each image is resampled into 9 perspective views (110 deg wide) through the rough model, and the full 7 x 4 board is
     detected (OpenCV findChessboardCornersSB) in every view; the detection closest to its view's centre is kept;
  3. its corners are mapped back through the same rough model and refined with cornerSubPix in the original image, so
     the rough model only finds the corners and does not bias where they end up.
Then OpenCV's fisheye model (Kannala-Brandt, r = f (theta + k1 theta^3 + k2 theta^5 + k3 theta^7 + k4 theta^9), centre
(cx, cy), fx, fy) is fitted by our own least squares (same equations, theta = atan2 so it holds past 90 deg), with a held-out check: images split into 5 folds, each fold scored by a calibration fitted
on the other 4 (board pose of a held-out image from its corners, then reprojection error).
Writes calib_kb.json (K, D, image size, RMS, per-image errors, angular coverage) and check images.
usage: python -I calibrate.py <image dir> <out dir>
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
files = sorted(src.glob("Calibration*.png"), key=lambda p: int(p.stem[11:]))
BOARD, SQ = (7, 4), 0.115
H, W = cv2.imread(str(files[0])).shape[:2]

# 1. image circle from the vignetting -> rough equidistant model
mean = np.mean([cv2.imread(str(f), cv2.IMREAD_GRAYSCALE).astype(np.float32) for f in files], 0)
inside = mean > 0.5 * np.percentile(mean, 50)
inside = cv2.morphologyEx(inside.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
n, lab, st, cen = cv2.connectedComponentsWithStats(inside)
k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
ys, xs = np.nonzero(lab == k)
cx0, cy0 = xs.mean(), ys.mean()
R0 = float(np.percentile(np.hypot(xs - cx0, ys - cy0), 99.5))
f0 = R0 / math.radians(92.5)
print(f"image {W}x{H}; image circle centre ({cx0:.1f}, {cy0:.1f}), radius {R0:.1f} px -> rough equidistant f0 {f0:.1f} px")


def ray_to_fish(d):
    th = np.arccos(np.clip(d[..., 2] / np.linalg.norm(d, axis=-1), -1, 1))
    ph = np.arctan2(d[..., 1], d[..., 0])
    return np.stack([cx0 + f0 * th * np.cos(ph), cy0 + f0 * th * np.sin(ph)], -1)


def fish_to_ray(p):
    x, y = p[..., 0] - cx0, p[..., 1] - cy0
    th, ph = np.hypot(x, y) / f0, np.arctan2(y, x)
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)


def rot(yaw, pitch):
    a, b = math.radians(yaw), math.radians(pitch)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return Ry @ Rx


S = 900
u, v = np.meshgrid(np.arange(S) + 0.5, np.arange(S) + 0.5)
VIEWS = []
# 9 views 110 deg wide, plus wider ones (150 deg centre, 140 deg tilted) for boards held close to the lens
for yaw, pitch, fov in [(y, p, 110.0) for y in (-55, 0, 55) for p in (-50, 0, 50)] + [(0, 0, 150.0)] + [
    (y, p, 140.0) for y, p in ((-35, 0), (35, 0), (0, -35), (0, 35))
]:
    fp = (S / 2) / math.tan(math.radians(fov / 2))
    d_view = np.stack([(u - S / 2) / fp, (v - S / 2) / fp, np.ones_like(u)], -1)
    Rv = rot(yaw, pitch)
    VIEWS.append((Rv, ray_to_fish(d_view @ Rv.T).astype(np.float32), fp))
FLAGS = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE


def detect(f):
    g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    best = None
    for Rv, m, fp in VIEWS:
        pv = cv2.remap(g, m[..., 0], m[..., 1], cv2.INTER_LINEAR)
        ok, c = cv2.findChessboardCornersSB(pv, BOARD, flags=FLAGS)
        if not ok:
            continue
        c = c.reshape(-1, 2)
        off = float(np.hypot(*(c.mean(0) - S / 2))) / fp
        if best is None or off < best[0]:
            dv = np.concatenate([(c - S / 2) / fp, np.ones((len(c), 1))], 1) @ Rv.T
            best = (off, ray_to_fish(dv))
    if best is None:
        return None
    c = best[1].astype(np.float32).reshape(-1, 1, 2)
    c = cv2.cornerSubPix(g, c, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01))
    return c.reshape(-1, 2)


from concurrent.futures import ProcessPoolExecutor  # noqa: E402

with ProcessPoolExecutor(16) as ex:
    det = list(ex.map(detect, files))
names = [f.name for f, d in zip(files, det) if d is not None]
img_pts = [d for d in det if d is not None]
print(f"full 7x4 board found in {len(names)} of {len(files)} images; missed {[f.name for f, d in zip(files, det) if d is None]}")
obj = np.zeros((BOARD[0] * BOARD[1], 3))
obj[:, :2] = np.mgrid[0 : BOARD[0], 0 : BOARD[1]].T.reshape(-1, 2) * SQ
theta_rough = [np.degrees(np.arccos(np.clip(fish_to_ray(p)[:, 2], -1, 1))) for p in img_pts]


# 2. Kannala-Brandt fit: the OpenCV fisheye model's equations, solved here by least squares over the intrinsics
# (fx, fy, cx, cy, k1..k4) and every image's board pose. theta = atan2(rho, z) (valid past 90 deg); poses start from
# PnP on the rough model's rays. (cv2.fisheye.calibrate failed in its own extrinsic initialisation on this data.)
from scipy.optimize import least_squares  # noqa: E402


def kb_project(Xc, k):
    fx, fy, cx, cy, k1, k2, k3, k4 = k
    rho = np.hypot(Xc[..., 0], Xc[..., 1])
    th = np.arctan2(rho, Xc[..., 2])
    t2 = th * th
    r = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    s_ = np.where(rho > 1e-12, r / np.maximum(rho, 1e-12), 1.0 / np.maximum(Xc[..., 2], 1e-12))
    return np.stack([fx * s_ * Xc[..., 0] + cx, fy * s_ * Xc[..., 1] + cy], -1)


def rodrigues(r):
    return cv2.Rodrigues(r)[0]


def init_pose(pts):
    d = fish_to_ray(pts)
    keep = d[:, 2] > 0.2
    ok, rv, tv = cv2.solvePnP(obj[keep], d[keep, :2] / d[keep, 2:], np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
    return np.concatenate([rv.ravel(), tv.ravel()])


def fit(idx):
    k0 = np.array([f0, f0, cx0, cy0, 0, 0, 0, 0.0])
    x0 = np.concatenate([k0] + [init_pose(img_pts[i]) for i in idx])

    def res(x):
        k = x[:8]
        out_ = []
        for j, i in enumerate(idx):
            p = x[8 + 6 * j : 14 + 6 * j]
            Xc = obj @ rodrigues(p[:3]).T + p[3:]
            out_.append((kb_project(Xc, k) - img_pts[i]).ravel())
        return np.concatenate(out_)

    sol = least_squares(res, x0, method="trf", loss="huber", f_scale=1.0, x_scale="jac", max_nfev=20000)
    r = sol.fun.reshape(-1, 2)
    rms = float(np.sqrt((r**2).sum(1).mean()))
    k = sol.x[:8]
    K = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1.0]])
    poses = [sol.x[8 + 6 * j : 14 + 6 * j] for j in range(len(idx))]
    return rms, K, k[4:].reshape(4, 1), [p[:3] for p in poses], [p[3:] for p in poses], k


def pose_error(k, pts):
    """board pose of a held-out image fitted with the intrinsics fixed -> per-corner reprojection error (px)"""
    x0 = init_pose(pts)
    sol = least_squares(lambda p: (kb_project(obj @ rodrigues(p[:3]).T + p[3:], k) - pts).ravel(), x0, method="lm")
    return np.linalg.norm(sol.fun.reshape(-1, 2), axis=1)


# robust fit: Huber loss (1 px) on every corner; images whose median corner error stays above 3 px are dropped (glare on
# the board, mis-refined corners) and the fit repeated
all_idx = list(range(len(img_pts)))
dropped = []
while True:
    rms, K, D, rv, tv, kall = fit(all_idx)
    med = [float(np.median(np.linalg.norm(kb_project(obj @ rodrigues(rv[j]).T + tv[j], kall) - img_pts[i], axis=1)))
           for j, i in enumerate(all_idx)]
    worst = int(np.argmax(med))
    if med[worst] <= 3.0:
        break
    dropped.append((names[all_idx[worst]], round(med[worst], 2)))
    all_idx = [i for k_, i in enumerate(all_idx) if k_ != worst]
print(f"dropped (median corner error > 3 px): {dropped}")
names_all, img_all = names, img_pts
names = [names[i] for i in all_idx]
img_pts = [img_pts[i] for i in all_idx]
theta_rough = [theta_rough[i] for i in all_idx]
all_idx = list(range(len(img_pts)))
per_img = []
for i in all_idx:
    pr = kb_project(obj @ rodrigues(rv[i]).T + tv[i], kall)
    per_img.append(float(np.sqrt((np.linalg.norm(pr - img_pts[i], axis=1) ** 2).mean())))
resid = np.concatenate([np.linalg.norm(kb_project(obj @ rodrigues(rv[i]).T + tv[i], kall) - img_pts[i], axis=1) for i in all_idx])
th_fit = np.concatenate([np.degrees(np.arctan2(np.hypot(*(obj @ rodrigues(rv[i]).T + tv[i])[:, :2].T), (obj @ rodrigues(rv[i]).T + tv[i])[:, 2])) for i in all_idx])
by_angle = {}
for lo in range(0, 100, 15):
    m_ = (th_fit >= lo) & (th_fit < lo + 15)
    if m_.any():
        by_angle[f"{lo}-{lo + 15}"] = (int(m_.sum()), round(float(np.median(resid[m_])), 3), round(float(np.percentile(resid[m_], 90)), 3))
print("corner error by angle from the axis (deg): {range: (corners, median px, p90 px)}", by_angle)
rng = np.random.default_rng(0)
perm = rng.permutation(all_idx)
held = []
for fold in range(5):
    test = perm[fold::5]
    kf = fit([i for i in all_idx if i not in set(test)])[5]
    for i in test:
        held.append(pose_error(kf, img_pts[i]))
held = np.concatenate(held)
th_all = np.concatenate(theta_rough)
print(f"Kannala-Brandt fit on {len(all_idx)} images: RMS {rms:.3f} px (all corners, Huber-weighted fit)")
print(f"  fx {K[0, 0]:.2f}  fy {K[1, 1]:.2f}  cx {K[0, 2]:.2f}  cy {K[1, 2]:.2f}  k1..k4 {[round(float(x), 5) for x in D.ravel()]}")
print(f"  per-image RMS: median {np.median(per_img):.3f}, max {max(per_img):.3f} px ({names[int(np.argmax(per_img))]})")
print(f"  held-out (5-fold) corner error: median {np.median(held):.3f}, p90 {np.percentile(held, 90):.3f}, max {held.max():.3f} px")
print(f"  corner coverage (angle from the axis, rough model): median {np.median(th_all):.0f} deg, p95 {np.percentile(th_all, 95):.0f}, "
      f"max {th_all.max():.0f} deg")
json.dump(
    dict(
        model="OpenCV fisheye (Kannala-Brandt): r = f * (theta + k1 theta^3 + k2 theta^5 + k3 theta^7 + k4 theta^9)",
        image_size=[W, H],
        K=K.tolist(),
        D=D.ravel().tolist(),
        rms_px=rms,
        heldout_median_px=float(np.median(held)),
        heldout_p90_px=float(np.percentile(held, 90)),
        per_image_rms_px=dict(zip(names, per_img)),
        corner_theta_deg_max=float(th_all.max()),
        corner_error_by_angle=by_angle,
        dropped_images=dropped,
        board=dict(inner_corners=list(BOARD), square_m=SQ),
        rough_model=dict(cx=cx0, cy=cy0, radius_px=R0, f0=f0),
        source="LMS FAU fisheye data set, Calibration sequence; corners: OpenCV 4.11 findChessboardCornersSB; fit: scipy least squares",
    ),
    open(out / "calib_kb.json", "w"),
    indent=1,
)

# 3. check images: detected corners + reprojection on a few images; a perspective rectification of one image
for i in (0, len(names) // 2, len(names) - 1):
    im = cv2.imread(str(src / names[i]))
    pr = kb_project(obj @ rodrigues(rv[i]).T + tv[i], kall)
    for p in img_pts[i]:
        cv2.circle(im, tuple(int(round(x)) for x in p), 6, (0, 255, 0), 2)
    for p in pr.reshape(-1, 2):
        cv2.circle(im, tuple(int(round(x)) for x in p), 2, (0, 0, 255), -1)
    cv2.imwrite(str(out / f"check_{Path(names[i]).stem}.jpg"), im)
print(f"wrote {out / 'calib_kb.json'} and check images", flush=True)
