"""Ground-truth camera rays for the FAU fisheye data (real lens: our checkerboard calibration; synthetic: exact equisolid).

Conventions
  pixels   (u, v) in pixel-index coordinates: pixel (i, j) has its centre at u = j, v = i (OpenCV's convention, the one
           the checkerboard corners were measured in). Images are W x H; u to the right, v down.
  rays     unit vectors in the camera frame: x right, y down, z along the optical axis (OpenCV). theta = angle from z.
  valid    a pixel / ray is valid when theta <= the model's theta_max and the pixel lies inside the image:
           real lens 90 deg (the calibration's well-measured range; corners beyond it were few and unreliable),
           synthetic 92.5 deg (the renders' 185 deg field of view).

Models
  KannalaBrandt  OpenCV fisheye: r = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8);
                 u = cx + fx r cos(phi), v = cy + fy r sin(phi). Loaded from calib_kb.json (calibrate.py).
  Equisolid      r = 2 f sin(theta / 2) (Blender "Fisheye Equisolid", as the synthetic sequences were rendered):
                 f = 1.8 mm x 1088 px / 5.2 mm = 376.62 px, centre (543.5, 543.5); checked on the renders' alpha:
                 the image circle is inscribed in the 1088 x 1088 frame, centred at (543.5, 543.5).

Resizing / cropping (what a network's input pipeline does): model.resized(sx, sy) and model.cropped(x0, y0, w, h)
return the model of the transformed image (scale about the pixel-index convention: u' = (u + 0.5) sx - 0.5).

Also: angular_error (deg) between ray sets, by_radius binning, and fit_reduced_kb, the proposal's reduced lens model
r = f theta + a1 theta^3 + a2 theta^5 with a fixed centre (linear least squares), to check how well it can represent
each true lens before interpreting network rays.

usage (self-test and ray maps):
  python -I fisheye_rays.py --selftest [--write-maps <dir>]
library:
  from fisheye_rays import load_real, synthetic, angular_error
  lens = load_real();  d, ok = lens.ray_map()            # (H, W, 3), (H, W)
  d = lens.pixel_to_ray(uv);  uv = lens.ray_to_pixel(d)
"""

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Lens:
    """Base: a radial fisheye r(theta) about (cx, cy) with per-axis focal lengths."""

    def __init__(self, W, H, fx, fy, cx, cy, theta_max_deg, name):
        self.W, self.H, self.fx, self.fy, self.cx, self.cy = W, H, fx, fy, cx, cy
        self.theta_max = math.radians(theta_max_deg)
        self.name = name

    # subclasses: rn(theta) -> normalised radius (r / f), and its inverse
    def rn(self, th):
        raise NotImplementedError

    def theta_of(self, rn):
        raise NotImplementedError

    def ray_to_pixel(self, d):
        """(..., 3) rays (any length) -> (..., 2) pixels, (...) valid"""
        d = np.asarray(d, np.float64)
        rho = np.hypot(d[..., 0], d[..., 1])
        th = np.arctan2(rho, d[..., 2])
        r = self.rn(th)
        c = np.where(rho > 1e-15, d[..., 0] / np.maximum(rho, 1e-15), 1.0)
        s = np.where(rho > 1e-15, d[..., 1] / np.maximum(rho, 1e-15), 0.0)
        uv = np.stack([self.cx + self.fx * r * c, self.cy + self.fy * r * s], -1)
        return uv, (th <= self.theta_max) & self.inside(uv)

    def pixel_to_ray(self, uv):
        """(..., 2) pixels -> (..., 3) unit rays, (...) valid"""
        uv = np.asarray(uv, np.float64)
        x, y = (uv[..., 0] - self.cx) / self.fx, (uv[..., 1] - self.cy) / self.fy
        rn = np.hypot(x, y)
        th = self.theta_of(rn)
        c = np.where(rn > 1e-15, x / np.maximum(rn, 1e-15), 1.0)
        s = np.where(rn > 1e-15, y / np.maximum(rn, 1e-15), 0.0)
        d = np.stack([np.sin(th) * c, np.sin(th) * s, np.cos(th)], -1)
        ok = np.isfinite(th) & self.inside(uv)
        ok[ok] = th[ok] <= self.theta_max
        return d, ok

    def inside(self, uv):
        return (uv[..., 0] >= -0.5) & (uv[..., 0] <= self.W - 0.5) & (uv[..., 1] >= -0.5) & (uv[..., 1] <= self.H - 0.5)

    def pixel_grid(self, step=1):
        v, u = np.mgrid[0 : self.H : step, 0 : self.W : step].astype(np.float64)
        return np.stack([u, v], -1)

    def ray_map(self, step=1):
        """rays of every step-th pixel: (H', W', 3) float32, (H', W') valid"""
        d, ok = self.pixel_to_ray(self.pixel_grid(step))
        return d.astype(np.float32), ok

    def theta_map(self, step=1):
        d, ok = self.ray_map(step)
        return np.degrees(np.arccos(np.clip(d[..., 2], -1, 1))), ok

    def _copy(self, **kw):
        o = object.__new__(type(self))
        o.__dict__.update(self.__dict__)
        o.__dict__.update(kw)
        return o

    def resized(self, sx, sy=None):
        """model of the image resized by (sx, sy) (new size round(W sx) x round(H sy))"""
        sy = sx if sy is None else sy
        return self._copy(
            W=round(self.W * sx), H=round(self.H * sy), fx=self.fx * sx, fy=self.fy * sy,
            cx=(self.cx + 0.5) * sx - 0.5, cy=(self.cy + 0.5) * sy - 0.5,
        )

    def cropped(self, x0, y0, w, h):
        """model of the crop [x0, x0 + w) x [y0, y0 + h)"""
        return self._copy(W=w, H=h, cx=self.cx - x0, cy=self.cy - y0)

    def __repr__(self):
        return (f"{self.name}: {self.W}x{self.H}, fx {self.fx:.3f} fy {self.fy:.3f} c ({self.cx:.2f}, {self.cy:.2f}), "
                f"theta_max {math.degrees(self.theta_max):.1f} deg")


class KannalaBrandt(Lens):
    def __init__(self, W, H, K, D, theta_max_deg=90.0, name="real (Kannala-Brandt, checkerboard calibration)"):
        super().__init__(W, H, K[0][0], K[1][1], K[0][2], K[1][2], theta_max_deg, name)
        self.k = np.asarray(D, np.float64).ravel()

    def rn(self, th):
        t2 = th * th
        k1, k2, k3, k4 = self.k
        return th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def _drn(self, th):
        t2 = th * th
        k1, k2, k3, k4 = self.k
        return 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))

    def theta_of(self, rn):
        """Newton on rn(theta) = rn, from the equidistant guess. The polynomial is only trusted (and increasing, see the
        self-test) up to theta_max + 15 deg; radii beyond rn(that) get NaN, so far-corner pixels are never given a
        wrong angle."""
        lim = self.theta_max + math.radians(15)
        rn = np.asarray(rn, np.float64)
        th = np.clip(rn, 0.0, lim)
        for _ in range(30):
            th = np.clip(th - (self.rn(th) - rn) / self._drn(th), 0.0, lim)
        return np.where(rn <= self.rn(lim), th, np.nan)


class Equisolid(Lens):
    def __init__(self, W=1088, H=1088, f=1.8 * 1088 / 5.2, cx=543.5, cy=543.5, theta_max_deg=92.5,
                 name="synthetic (equisolid, exact)"):
        super().__init__(W, H, f, f, cx, cy, theta_max_deg, name)

    def rn(self, th):
        return 2.0 * np.sin(th / 2.0)

    def theta_of(self, rn):
        return 2.0 * np.arcsin(np.clip(rn / 2.0, -1.0, 1.0)) + np.where(rn > 2.0, np.nan, 0.0)


def load_real(path=HERE / "calib_kb.json", theta_max_deg=90.0):
    c = json.load(open(path))
    W, H = c["image_size"]
    return KannalaBrandt(W, H, c["K"], c["D"], theta_max_deg)


def synthetic():
    return Equisolid()


def angular_error(d1, d2):
    """degrees between two ray sets (..., 3)"""
    d1 = d1 / np.linalg.norm(d1, axis=-1, keepdims=True)
    d2 = d2 / np.linalg.norm(d2, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((d1 * d2).sum(-1), -1.0, 1.0)))


def by_radius(err, theta_deg, edges=(0, 15, 30, 45, 60, 75, 90, 105)):
    """median / p90 of err per band of the true angle from the axis -> {band: (count, median, p90)}"""
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (theta_deg >= lo) & (theta_deg < hi) & np.isfinite(err)
        if m.any():
            out[f"{lo}-{hi}"] = (int(m.sum()), float(np.median(err[m])), float(np.percentile(err[m], 90)))
    return out


def fit_reduced_kb(d, uv, c, w=None):
    """The proposal's lens model, r = f theta + a1 theta^3 + a2 theta^5 about a fixed centre c (one focal for both
    axes), fitted by linear least squares to rays d (N, 3) observed at pixels uv (N, 2). Returns (f, a1, a2) and a
    function mapping rays to pixels with it."""
    rho = np.hypot(d[:, 0], d[:, 1])
    th = np.arctan2(rho, d[:, 2])
    e = np.stack([d[:, 0], d[:, 1]], -1) / np.maximum(rho, 1e-15)[:, None]
    A = np.concatenate([np.stack([th, th**3, th**5], -1)[:, None, :] * e[:, :, None]], 0).reshape(-1, 3)
    b = (uv - np.asarray(c)).reshape(-1)
    if w is not None:
        sw = np.repeat(np.sqrt(w), 2)
        A, b = A * sw[:, None], b * sw
    p = np.linalg.lstsq(A, b, rcond=None)[0]

    def project(dd):
        rh = np.hypot(dd[..., 0], dd[..., 1])
        t = np.arctan2(rh, dd[..., 2])
        r = p[0] * t + p[1] * t**3 + p[2] * t**5
        ee = np.stack([dd[..., 0], dd[..., 1]], -1) / np.maximum(rh, 1e-15)[..., None]
        return np.asarray(c) + r[..., None] * ee

    return p, project


def _selftest(write_maps=None):
    real, syn = load_real(), synthetic()
    print(real)
    print(syn)
    for lens in (real, syn):
        uv = lens.pixel_grid(4)
        d, ok = lens.pixel_to_ray(uv)
        uv2, ok2 = lens.ray_to_pixel(d)
        rt = np.linalg.norm(uv2 - uv, axis=-1)[ok]
        th = np.linspace(0, lens.theta_max + math.radians(15), 2000)
        mono = bool(np.all(np.diff(lens.rn(th)) > 0))
        tdeg = np.degrees(np.arccos(np.clip(d[..., 2], -1, 1)))
        print(f"\n[{lens.name}]  valid share of the image {ok.mean():.3f}; round trip pixel -> ray -> pixel: max {rt.max():.2e} px; "
              f"r(theta) increasing up to theta_max + 15 deg: {mono}")
        print(f"  theta at the image edge midpoints (right, bottom): "
              f"{np.degrees(np.arccos(lens.pixel_to_ray(np.array([[lens.W - 1, lens.cy], [lens.cx, lens.H - 1]]))[0][:, 2])).round(1)} deg")
        # the proposal's reduced model on the true rays: how well can it represent this lens? (centre fixed at the true one)
        sel = ok.ravel()
        p, proj = fit_reduced_kb(d.reshape(-1, 3)[sel], uv.reshape(-1, 2)[sel], (lens.cx, lens.cy))
        d_hat = None
        uv_hat = proj(d.reshape(-1, 3)[sel])
        px_err = np.linalg.norm(uv_hat - uv.reshape(-1, 2)[sel], axis=1)
        # angular error of the reduced model: invert it numerically along each pixel's radius
        rr = np.hypot(uv.reshape(-1, 2)[sel, 0] - lens.cx, uv.reshape(-1, 2)[sel, 1] - lens.cy)
        tt = np.linspace(0, math.pi * 0.6, 20001)
        rfit = p[0] * tt + p[1] * tt**3 + p[2] * tt**5
        th_hat = np.interp(rr, rfit, tt)
        ang = np.abs(np.degrees(th_hat) - tdeg.reshape(-1)[sel])
        del d_hat
        print(f"  reduced KB (f, a1, a2) = ({p[0]:.3f}, {p[1]:.4f}, {p[2]:.5f}); representational error over valid pixels: "
              f"pixel median {np.median(px_err):.3f} / max {px_err.max():.3f} px, angle median {np.median(ang):.4f} / max {ang.max():.4f} deg")
        print("  by true angle {band: (pixels, median px, p90 px)}:",
              {k: (v[0], round(v[1], 3), round(v[2], 3)) for k, v in by_radius(px_err, tdeg.reshape(-1)[sel]).items()})
        if write_maps:
            out = Path(write_maps)
            out.mkdir(parents=True, exist_ok=True)
            dm, okm = lens.ray_map()
            tag = "real" if lens is real else "synthetic"
            np.savez_compressed(out / f"rays_{tag}.npz", rays=dm, valid=okm, W=lens.W, H=lens.H,
                                note=f"{lens!r}; pixel-index convention, camera frame x right y down z forward")
            print(f"  wrote {out / f'rays_{tag}.npz'} ({dm.shape[1]}x{dm.shape[0]})")
    # resize consistency: rays at corresponding pixels of a half-size image must match
    half = real.resized(0.5)
    uvh = np.array([[100.0, 200.0], [287.0, 271.0], [400.0, 300.0]])  # inside the image circle
    dh, _ = half.pixel_to_ray(uvh)
    df, _ = real.pixel_to_ray((uvh + 0.5) * 2 - 0.5)
    print(f"\nresize check (half size vs full size at the same points): max {angular_error(dh, df).max():.2e} deg")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--write-maps", default="")
    a = ap.parse_args()
    if a.selftest:
        _selftest(a.write_maps or None)
