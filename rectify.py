"""Rectification demo (proposal Sec. 3.4): resample fisheye frames into perspective views with each lens, and compare
with the view made with the ground-truth lens.

Lenses (AnyCalib dist checkpoint, image-centre principal point, as in the proposal):
  true            ground truth (real: checkerboard KB calibration; synthetic: exact equisolid)
  per-frame       the fit to this frame alone (the frame shown is the sequence's WORST per-frame fit)
  shared (scene)  one fit to the sequence's 8 frames
  shared (lens)   one fit to every frame of every sequence with that lens (Exp 1b)
Metric: displacement of image content vs the true-lens view, in output pixels: the content an estimated view shows at
output pixel x actually lies at x' in the true-lens view; report median and p90 of |x' - x| (and the angle).

usage: python rectify.py --images <dir with LibraryA/, PoolA/, CheckercubeA/>
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from common import *

INK, MUTED = "#1a1a19", "#6b6b66"
import os
PAPER = os.environ.get("PAPER") == "1"   # PAPER=1: no in-figure title, figures to figs/paper/
VIEWS = {  # name: (yaw deg (+ right), pitch deg (+ down), horizontal FOV deg)
    "centre (FOV 90°)": (0, 0, 90),
    "periphery (yaw 55°, FOV 60°)": (55, 0, 60),
}
OUT_W, OUT_H = 560, 420


def view_rays(yaw, pitch, hfov, W=OUT_W, H=OUT_H):
    f = (W / 2) / np.tan(np.radians(hfov) / 2)
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    d = np.stack([(x - (W - 1) / 2) / f, (y - (H - 1) / 2) / f, np.ones_like(x)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    a, b = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    R = Ry @ Rx
    return d @ R.T, R, f


def to_view(dcam, R, f, W=OUT_W, H=OUT_H):
    """camera-frame rays -> output pixel of the virtual view"""
    dv = dcam @ R
    return np.stack([dv[..., 0] / dv[..., 2] * f + (W - 1) / 2, dv[..., 1] / dv[..., 2] * f + (H - 1) / 2], -1), dv[..., 2] > 0


def project_est(K, d):
    rho = np.hypot(d[..., 0], d[..., 1])
    th = np.arctan2(rho, d[..., 2])
    r = r_of(K, th)
    e = d[..., :2] / np.maximum(rho, 1e-15)[..., None]
    uv = np.array([K["cx"], K["cy"]]) + r[..., None] * e
    return uv, th <= increasing_until(K)


def sample(img, uv, ok):
    out = np.stack([map_coordinates(img[..., ch], [uv[..., 1], uv[..., 0]], order=1, cval=0.0) for ch in range(3)], -1)
    return np.where(ok[..., None], out, 0.0)


def load_img(path):
    im = np.asarray(Image.open(path).convert("RGBA"), np.float64) / 255.0
    return im[..., :3] * im[..., 3:4]          # synthetic renders have alpha outside the image circle


def rectify_all(img, lens, lenses):
    """-> {view: {lens name: (image, displacement px array or None)}}"""
    out = {}
    for vname, (yaw, pitch, hfov) in VIEWS.items():
        d, R, f = view_rays(yaw, pitch, hfov)
        uv_t, ok_t = lens.ray_to_pixel(d)
        out[vname] = {"true": (sample(img, uv_t, ok_t), None, ok_t)}
        for name, K in lenses.items():
            uv_e, ok_e = project_est(K, d)
            ok_e &= lens.inside(uv_e)
            d_true, ok_r = lens.pixel_to_ray(uv_e)             # what the estimated view really shows at each pixel
            x2, front = to_view(d_true, R, f)
            m = ok_e & ok_r & front & ok_t
            disp = np.linalg.norm(x2 - np.stack(np.meshgrid(np.arange(OUT_W), np.arange(OUT_H)), -1), axis=-1)
            ang = angular_error(d_true, d)
            out[vname][name] = (sample(img, uv_e, ok_e), dict(px=disp[m], deg=ang[m]), ok_e)
    return out


def figure(seq, frame, R, title, path):
    names = list(next(iter(R.values())).keys())
    fig, axes = plt.subplots(len(names), 2 * len(VIEWS), figsize=(4.2 * len(VIEWS) * 2, 2.55 * len(names)))
    for j, (vname, row) in enumerate(R.items()):
        true_img = row["true"][0]
        for i, name in enumerate(names):
            im, m, _ = row[name]
            ax = axes[i, 2 * j]
            ax.imshow(np.clip(im, 0, 1)); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            lab = name if m is None else f"{name}: median {np.median(m['px']):.0f} px / p90 {np.percentile(m['px'], 90):.0f} px"
            ax.set_title(lab, fontsize=8 if not PAPER else 13, color=INK, loc="left")
            if i == 0:
                ax.set_title(f"{vname}\ntrue lens", fontsize=8.5 if not PAPER else 13, color=INK, loc="left")
            # overlay: red = true-lens view, cyan = this lens (aligned content looks grey)
            ax = axes[i, 2 * j + 1]
            g_t, g_e = true_img.mean(-1), im.mean(-1)
            ax.imshow(np.clip(np.stack([g_t, g_e, g_e], -1) * 1.3, 0, 1)); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.set_title("overlay: red = true, cyan = this lens" if i == 0 else "", fontsize=8 if not PAPER else 12, color=MUTED, loc="left")
    if PAPER:
        path = path.parent / "paper" / path.name
        path.parent.mkdir(exist_ok=True)
    else:
        fig.suptitle(title, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=110 if not PAPER else 200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    a = ap.parse_args()
    root = Path(a.images)
    E = json.load(open(HERE / "results" / "experiments.json"))
    X = json.load(open(HERE / "results" / "cross_scene.json"))
    ck = "anycalib_dist"
    stats = {}
    for seq, group in (("LibraryA", "real"), ("PoolA", "synthetic")):
        m = E[ck][seq]["modes"]["image"]
        k = int(np.argmax([f["median"] for f in m["indep"]]))         # worst per-frame fit
        frame = load(seq, ck)["frames"][k]
        lens = lens_for(seq)
        lenses = {f"per-frame (frame {k})": m["indep"][k]["K"], "shared (scene, 8 frames)": m["shared"]["K"],
                  f"shared (lens, {X[ck][group]['n_frames']} frames)": X[ck][group]["K"]}
        R = rectify_all(load_img(root / seq / frame), lens, lenses)
        figure(seq, frame, R, f"Rectification - {seq} {frame} ({group} lens), AnyCalib dist, principal point at image centre",
               HERE / "figs" / f"rectify_{seq}.png")
        stats[seq] = {v: {n: dict(px_median=float(np.median(r[1]["px"])), px_p90=float(np.percentile(r[1]["px"], 90)),
                                  deg_median=float(np.median(r[1]["deg"])))
                          for n, r in row.items() if r[1] is not None} for v, row in R.items()}
        tags = dict(zip(["true", *lenses], ["true", "perframe", "shared_scene", "shared_lens"]))
        for vname, rr in R.items():
            for n, r in rr.items():
                Image.fromarray((np.clip(r[0], 0, 1) * 255).astype(np.uint8)).save(
                    HERE / "figs" / "rectified" / f"{seq}_{vname.split(' ')[0]}_{tags[n]}.png")
    # transfer: a sequence never used for fitting (CheckercubeA, synthetic lens), rectified with the lens from the OTHER scenes
    lens = synthetic()
    ck_img = load_img(root / "CheckercubeA" / "CheckercubeA_0001.png")
    lenses = {"shared (PoolA, 8 frames)": E[ck]["PoolA"]["modes"]["image"]["shared"]["K"],
              "shared (HallwayD, 8 frames)": E[ck]["HallwayD"]["modes"]["image"]["shared"]["K"],
              f"shared (lens, {X[ck]['synthetic']['n_frames']} frames)": X[ck]["synthetic"]["K"]}
    R = rectify_all(ck_img, lens, lenses)
    figure("CheckercubeA", "CheckercubeA_0001.png", R,
           "Rectification transfer - CheckercubeA (never used for fitting; synthetic lens), AnyCalib dist",
           HERE / "figs" / "rectify_CheckercubeA.png")
    stats["CheckercubeA"] = {v: {n: dict(px_median=float(np.median(r[1]["px"])), px_p90=float(np.percentile(r[1]["px"], 90)),
                                         deg_median=float(np.median(r[1]["deg"])))
                                 for n, r in row.items() if r[1] is not None} for v, row in R.items()}
    json.dump(stats, open(HERE / "results" / "rectify.json", "w"), indent=1)
    for s, vv in stats.items():
        for v, nn in vv.items():
            for n, x in nn.items():
                print(f"{s:12s} {v:30s} {n:28s} displacement median {x['px_median']:5.1f} px, p90 {x['px_p90']:5.1f} px "
                      f"({x['deg_median']:.2f} deg)")


if __name__ == "__main__":
    (HERE / "figs" / "rectified").mkdir(exist_ok=True)
    main()
