"""Score AnyCalib's per-frame Kannala-Brandt fits (anycalib/summary.json, intrinsics already scaled to the original image)
against the ground-truth rays at the original resolution (every 2nd pixel).

A fitted polynomial r(theta) = theta + k1 theta^3 + ... need not keep increasing out to large angles, so each fitted lens
is inverted by table over its increasing branch only: theta from 0 up to where dr/dtheta first drops to 0 (or 180 deg);
pixels whose radius lies beyond that branch get no ray (counted as "no ray", not as an error).
usage: python -I anycalib_fit_eval.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fisheye_rays import angular_error, by_radius, load_real, synthetic  # noqa: E402

S = json.load(open(HERE / "anycalib" / "summary.json"))
REAL = {"LibraryA", "LabRoomA", "ClutterA", "CarparkA"}


def kb_rays(it, uv):
    k1, k2, k3, k4 = it["k"]
    th = np.linspace(0, np.pi, 200001)
    t2 = th * th
    r = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    dr = np.diff(r)
    stop = int(np.argmax(dr <= 0)) if (dr <= 0).any() else len(dr)
    th, r = th[: stop + 1], r[: stop + 1]
    x, y = (uv[..., 0] - it["cx"]) / it["fx"], (uv[..., 1] - it["cy"]) / it["fy"]
    rn = np.hypot(x, y)
    t = np.interp(rn, r, th)
    t = np.where(rn <= r[-1], t, np.nan)
    c, s = x / np.maximum(rn, 1e-15), y / np.maximum(rn, 1e-15)
    return np.stack([np.sin(t) * c, np.sin(t) * s, np.cos(t)], -1), np.degrees(th[-1])


out = {}
for seq, per_model in S.items():
    lens = load_real() if seq in REAL else synthetic()
    uv = lens.pixel_grid(2)
    gt, ok = lens.pixel_to_ray(uv)
    tdeg = np.degrees(np.arccos(np.clip(gt[..., 2], -1, 1)))[ok]
    for mid, s in per_model.items():
        errs, reach = [], []
        for it in s["fit_intrinsics_original_px"]:
            d, rmax = kb_rays(it, uv)
            errs.append(angular_error(d, gt)[ok])
            reach.append(rmax)
        E = np.stack(errs)
        fx = np.array([it["fx"] for it in s["fit_intrinsics_original_px"]])
        res = dict(
            median_deg=float(np.nanmedian(E)),
            p90_deg=float(np.nanpercentile(E, 90)),
            no_ray_share=float(np.isnan(E).mean()),
            per_frame_median_deg=[float(np.nanmedian(e)) for e in E],
            by_true_angle=by_radius(E.ravel(), np.broadcast_to(tdeg, E.shape).ravel()),
            increasing_up_to_deg=[float(x) for x in reach],
            fx_mean=float(fx.mean()),
            fx_spread_pct=float(100 * (fx.max() - fx.min()) / lens.fx),
            fx_true=float(lens.fx),
        )
        out.setdefault(seq, {})[mid] = res
        print(f"{mid:13s} {seq:11s} fitted-lens ray error median {res['median_deg']:5.2f} deg, p90 {res['p90_deg']:5.2f}, no ray "
              f"{res['no_ray_share']:.3f}; per frame {[round(x, 1) for x in res['per_frame_median_deg']]}; fx {fx.min():.0f}-{fx.max():.0f} "
              f"(true {lens.fx:.0f}, spread {res['fx_spread_pct']:.0f} %); curve increasing to {min(reach):.0f}-{max(reach):.0f} deg")
json.dump(out, open(HERE / "anycalib" / "fit_eval.json", "w"), indent=1)
