"""AnyCalib (single-view calibration) on the same FAU frames as mapany_rays.py, against the ground-truth rays.

For each AnyCalib checkpoint (anycalib_dist: trained on distorted and strongly distorted images; anycalib_gen: perspective
plus distorted) and each frame (the 8 per sequence that mapany/summary.json lists):
  - the frame is resized here to AnyCalib's own target size (model.compute_target_size: ~102k pixels, sides divisible
    by 14, aspect kept), so its internal resize / crop is skipped (it returns early when the size already matches);
  - raw rays: AnyCalib's per-pixel "rays" (camera frame, x right, y down, z forward; its pixel (i, j) sits at continuous
    coordinates (j + 0.5, i + 0.5), i.e. our pixel-index grid) against the true rays of the resized lens;
  - fitted lens: its Kannala-Brandt fit (cam_id "kb:4": fx, fy, cx, cy, k1..k4, same polynomial as OpenCV; principal
    point in continuous coordinates, so -0.5 for our convention), turned into rays on the same grid and scored the same
    way: this is the proposal's per-image calibration baseline (iii).
Errors are over pixels valid in the ground truth (real <= 90 deg, synthetic <= 92.5 deg from the axis).
Writes <out>/summary.json (per sequence and checkpoint: errors, by-angle bands, per-frame fitted intrinsics scaled to the
original image) and <out>/<checkpoint>_<sequence>.npz (raw rays, ground truth, valid mask).
usage: python anycalib_rays.py <out dir> [sequence ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anycalib import AnyCalib  # noqa: E402
from fisheye_rays import KannalaBrandt, angular_error, by_radius, load_real, synthetic  # noqa: E402

DATA = Path("/data/user_storage/riu/datasets/fau_fisheye")
HERE = Path(__file__).resolve().parent
frames = {k: v["frames"] for k, v in json.load(open(HERE / "mapany" / "summary.json")).items()}
REAL = {"LibraryA", "LabRoomA", "ClutterA", "CarparkA"}
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
seqs = sys.argv[2:] or list(frames)
dev = "cuda"
summary = {}
for mid in ("anycalib_dist", "anycalib_gen"):
    model = AnyCalib(model_id=mid).to(dev).eval()
    for seq in seqs:
        lens0 = load_real() if seq in REAL else synthetic()
        ht, wt = model.compute_target_size(model.RESOLUTION, lens0.H / lens0.W)
        ims = [np.asarray(Image.open(DATA / seq / seq / f).convert("RGB").resize((wt, ht), Image.LANCZOS), np.float32) / 255
               for f in frames[seq]]
        x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).to(dev)
        with torch.no_grad():
            pred = model.predict(x, cam_id="kb:4")
        assert tuple(pred["pred_size"]) == (ht, wt), (pred["pred_size"], (ht, wt))
        rays = pred["rays"].float().cpu().numpy().reshape(len(ims), ht, wt, 3)
        lens = lens0.resized(wt / lens0.W, ht / lens0.H)
        gt, ok = lens.ray_map()
        th, _ = lens.theta_map()
        e_raw = angular_error(rays, gt[None])[:, ok]
        e_fit, intr = [], []
        for p in pred["intrinsics"]:
            p = p.float().cpu().numpy()
            fx, fy, cx, cy = p[:4]
            fl = KannalaBrandt(wt, ht, [[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]], p[4:8], theta_max_deg=180, name="anycalib fit")
            d_fit, ok_fit = fl.pixel_to_ray(lens.pixel_grid())
            e = angular_error(d_fit, gt)
            e_fit.append(np.where(ok_fit, e, np.nan)[ok])  # nan where the fitted model has no ray (beyond its range)
            sx, sy = lens0.W / wt, lens0.H / ht
            intr.append(dict(fx=float(fx * sx), fy=float(fy * sy), cx=float((cx) * sx - 0.5), cy=float((cy) * sy - 0.5),
                             k=[float(v) for v in p[4:8]]))
        e_fit = np.stack(e_fit)
        th_pred = np.degrees(np.arccos(np.clip(rays[..., 2] / np.linalg.norm(rays, axis=-1), -1, 1)))[:, ok]
        thb = np.broadcast_to(th[ok], e_raw.shape)
        s = dict(
            input_size=[wt, ht],
            raw_median_deg=float(np.median(e_raw)),
            raw_p90_deg=float(np.percentile(e_raw, 90)),
            raw_per_frame_median_deg=[float(np.median(e)) for e in e_raw],
            raw_by_true_angle=by_radius(e_raw.ravel(), thb.ravel()),
            fit_median_deg=float(np.nanmedian(e_fit)),
            fit_p90_deg=float(np.nanpercentile(e_fit, 90)),
            fit_no_ray_share=float(np.isnan(e_fit).mean()),
            fit_per_frame_median_deg=[float(np.nanmedian(e)) for e in e_fit],
            fit_by_true_angle=by_radius(e_fit.ravel(), thb.ravel()),
            fit_intrinsics_original_px=intr,
            pred_max_angle_deg=float(np.percentile(th_pred, 99.9)),
            true_max_angle_deg=float(th[ok].max()),
        )
        summary.setdefault(seq, {})[mid] = s
        np.savez_compressed(out / f"{mid}_{seq}.npz", pred=rays.astype(np.float16), gt=gt, valid=ok, frames=np.array(frames[seq]))
        fxs = [i["fx"] for i in intr]
        print(f"{mid} {seq} ({wt}x{ht}): raw rays median {s['raw_median_deg']:.2f} deg (p90 {s['raw_p90_deg']:.2f}); "
              f"KB fit median {s['fit_median_deg']:.2f} deg (p90 {s['fit_p90_deg']:.2f}, no ray {s['fit_no_ray_share']:.3f}); "
              f"widest raw ray {s['pred_max_angle_deg']:.0f} (true {s['true_max_angle_deg']:.0f}); fitted fx over frames "
              f"{min(fxs):.0f}-{max(fxs):.0f} px (true {lens0.fx:.0f})", flush=True)
        print("   raw by true angle:", {k: round(v[1], 2) for k, v in s["raw_by_true_angle"].items()},
              " fit by true angle:", {k: round(v[1], 2) for k, v in s["fit_by_true_angle"].items()}, flush=True)
    del model
    torch.cuda.empty_cache()
json.dump(summary, open(out / "summary.json", "w"), indent=1)
print(f"=== done -> {out}/summary.json", flush=True)
