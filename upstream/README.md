# AnyCalib on the FAU fisheye data set: results

AnyCalib's predicted camera rays on fisheye frames, scored against ground-truth rays, for the 16-822 project
"One Lens, Many Views" (multi-view fisheye calibration from predicted rays).

## Data used

[LMS FAU fisheye data set](https://www.lms.tf.fau.eu/fisheye-data-set/) (Eichenseer & Kaup, ICASSP 2016; arXiv 2211.17030).
Free for research use only; see its license. The images are not included here; download the sequences from that page.

- **Real:** LibraryA, LabRoomA, ClutterA, CarparkA. One camera and one lens throughout: Basler acA2000 with a Fujinon
  FE185C057HA-1, 185°, 1150×1086 px.
- **Synthetic** (Blender, exact equisolid lens, 185°, 1088×1088 px): LivingroomA, LivingroomC, HallwayD, PoolA, PoolB.
  These have a moving camera, a static scene and no zoom.
- **8 frames per sequence**, evenly spaced. The exact file names are listed in each `.npz` (`frames`) and in `summary.json`.

## Ground truth

- **Synthetic:** the exact equisolid projection r = 2f·sin(θ/2), with f = 376.62 px and centre (543.5, 543.5).
  The image circle is inscribed in the frame, which we checked from the PNG alpha channel.
- **Real:** the data set ships its checkerboard images but no calibration result, so **we calibrated the lens
  ourselves** (`calibrate.py`, result in `calib_kb.json`).
  - Board: 8×5 squares, 115 mm, 7×4 inner corners. The full board was found in 31 of 39 images.
  - Model: Kannala–Brandt with 4 coefficients (OpenCV fisheye form), fx 322.41, fy 322.39, centre (570.36, 547.55).
  - Held-out corner error: 0.16 px median.
  - Corner error by angle from the axis: 0.13 px up to 60°, 0.20 px at 60–90°.
  - Use it within 90° of the axis only. Beyond that there are few corners and some are unreliable.
- `fisheye_rays.py` turns either lens into a ray per pixel (`load_real()`, `synthetic()`, `.ray_map()`,
  `.resized()`). It also has `angular_error`, `by_radius`, and `fit_reduced_kb` (the proposal's θ, θ³, θ⁵ model).
  Run `python fisheye_rays.py --selftest` to check it.
  - The proposal's reduced model represents both lenses almost exactly: real max 0.42 px, synthetic 0.001 px.
  - So errors measured on network rays come from the network, not from the lens model being too simple.

## Conventions

- **Pixels:** pixel (i, j) has its centre at u = j, v = i (OpenCV's integer-centre convention).
- **Rays:** unit vectors in the camera frame: x right, y down, z forward.
- **Valid pixels:** real lens θ ≤ 90°; synthetic lens θ ≤ 92.5°.
- **AnyCalib's own convention:** it puts pixel centres at +0.5. Its principal point was converted (−0.5) before scoring.

## How AnyCalib was run (`anycalib_rays.py`)

- **Checkpoints:** `anycalib_dist` (trained on distorted and strongly distorted images) and `anycalib_gen` (perspective
  plus distorted). Code from github.com/javrtg/AnyCalib, unmodified.
- **Input size:** each frame was resized by us to AnyCalib's own target size, 336×308 (real) or 322×322 (synthetic).
  At that size AnyCalib skips its internal resize and crop, so the pixel mapping is exact.
- **Single-view:** every frame is predicted on its own, with `cam_id="kb:4"`.
- **Two scores:**
  - **raw rays:** its per-pixel rays against the ground truth at the network resolution;
  - **fitted lens:** its per-frame Kannala–Brandt fit, scored at the original resolution (`anycalib_fit_eval.py`).
    Each fitted lens curve is inverted only over the range where it still increases.

## Files

- `results/<checkpoint>_<sequence>.npz`:
  - `pred` (8, h, w, 3) float16: AnyCalib's raw rays per frame.
  - `gt` (h, w, 3): true rays at the network resolution.
  - `valid` (h, w): pixels within the valid angle.
  - `frames`: file names.
- `results/summary.json`: per sequence and checkpoint:
  - raw-ray error: median, p90, per frame, and by true angle;
  - widest predicted ray;
  - per-frame fitted intrinsics, scaled to the original image (fx, fy, cx, cy in our pixel convention, plus k1–k4).
  - Its `fit_*` fields are from the first run and are **superseded by `fit_eval.json`**. The first run gave "no ray"
    wherever a fitted lens curve stopped increasing.
- `results/fit_eval.json`: fitted-lens error per sequence and checkpoint: median, p90, per frame, by angle, focal spread.

## Headline numbers (median angular error over valid pixels, 8 frames)

| sequence | anycalib_dist raw | anycalib_gen raw | dist fitted lens | gen fitted lens | fitted fx over frames (dist; true) |
|---|---|---|---|---|---|
| LibraryA (real) | 4.1° | 3.9° | 4.1° | 3.8° | 295–346 (322) |
| LabRoomA (real) | 3.6° | 4.7° | 3.6° | 4.7° | 318–329 (322) |
| ClutterA (real) | 5.9° | 5.7° | 5.9° | 5.7° | 343–371 (322) |
| CarparkA (real) | 6.0° | 4.9° | 5.9° | 4.8° | 348–366 (322) |
| LivingroomA (syn) | 2.2° | 1.9° | 2.2° | 1.8° | 295–367 (377) |
| LivingroomC (syn) | 2.0° | 2.4° | 2.0° | 2.4° | 329–339 (377) |
| HallwayD (syn) | 3.9° | 2.7° | 3.9° | 2.6° | 397–433 (377) |
| PoolA (syn) | 1.1° | 1.6° | 1.1° | 1.5° | 351–397 (377) |
| PoolB (syn) | 1.8° | 1.6° | 1.8° | 1.6° | 395–417 (377) |

- **Error grows toward the rim.** Real lens: about 1° near the centre, 6–8° at 75–90°.
- **Per-frame fits disagree within a sequence:** focal length spreads 3–19 % across a sequence's frames.
- **There is also a shared bias:** every frame's focal length is too high on ClutterA and CarparkA, and too low on the
  living rooms. Pooling frames could average out the first effect, but not the second.
- **For comparison, MapAnything on the same frames:** 21–36° median. It predicts a pinhole camera of about 100° field
  of view, with the same error on every frame.

## Reusing the scripts

The scripts contain absolute paths from our server: the data folder `/data/user_storage/...`, and the location of
`mapany/summary.json` used to pick frames. Change them to your own. Dependencies:
- `fisheye_rays.py`: numpy only.
- `calibrate.py`: also opencv-python and scipy.
- `anycalib_rays.py`: also PyTorch and the AnyCalib package.
