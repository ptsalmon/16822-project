# One Lens, Many Views: progress against the proposal (2026-11-28)

Data: AnyCalib rays on the FAU fisheye set (`~/Downloads/anycalib_fau_results`): 9 sequences (4 real, 5 synthetic) × 8 frames × 2 checkpoints.
Lens model, loss and sampling as in proposal Sec. 3: r = fθ + a1θ³ + a2θ⁵, Huber loss (5 px), radius-balanced samples of 3000 px per frame, uniform weights (AnyCalib gives no confidence values).
Fitting and scoring are done in original-image pixels.

## How to run
```
python3 -m venv .venv && .venv/bin/pip install numpy scipy matplotlib
.venv/bin/python sanity.py           # mapping + ground-truth-ray floor
.venv/bin/python run_experiments.py  # Exp 1, 2, 4 -> results/experiments.json (~2 min)
.venv/bin/python cross_scene.py      # Exp 1b -> results/cross_scene.json
.venv/bin/python perturb.py          # Exp 5 perturbation test -> results/perturb.json (~1 min)
.venv/bin/python ablations.py        # Exp 6 ablations -> results/ablations.json (~20 s)
.venv/bin/pip install pillow && .venv/bin/python rectify.py --images data   # rectification -> figs/rectify_*.png, results/rectify.json
.venv/bin/python summarize.py        # -> results/summary.md
.venv/bin/python make_figures.py     # -> figs/
PAPER=1 .venv/bin/python make_figures.py && PAPER=1 .venv/bin/python rectify.py --images data   # title-free figures -> figs/paper/
cd report && tectonic report.tex     # IEEE two-column report -> report/report.pdf (brew install tectonic)
```
`ANYCALIB_RESULTS` overrides the data path. `data/` holds the 17 FAU frames used by the demo: the 8 evaluated frames each of LibraryA and PoolA (fetched from the FAU site with `fetch_frames.py`, which uses range requests: 32 MB instead of 1.7 GB of zips), plus CheckercubeA_0001 from your local CheckercubeA.zip. FAU data is for research use only. `lib/fisheye_rays.py` and `lib/calib_kb.json` are copied unchanged from the download.

## Status by proposal item
| Proposal | Status |
|---|---|
| 3.1 Camera-local rays | Done (in the download). Mapping checked: reproduces the stored ground-truth rays to 3e-6°. |
| 3.2 Compact lens fit + positive/increasing check | Done. Every shared fit is increasing up to 120°, and no pixel lacks a ray. |
| 3.3 Independent vs shared fit | Done: Exp 1, plus the cross-scene pooling in Exp 1b. |
| 3.4 Rectification demo | Done (`figs/rectify_{LibraryA,PoolA,CheckercubeA}.png`, single views in `figs/rectified/`). |
| 5 Error overall and by radius | Done (`exp4_by_angle_*`). |
| 5 Disagreement among independent fits | Done (`exp3_signed_radial_*`, focal ranges in the summary). |
| 5 Error vs number of views | Done, but only up to N = 8 (`exp2_view_count_image`). The proposal said 5–20 views. |
| 5 Runtime | Done: 2 ms median, 18 ms max per fit. |
| 6 Model mismatch (fit on true rays) | Done. Fixing the centre at the image centre costs **1.08°** on the real lens; with the true centre the floor is 0.02°. |
| 6 Correlated errors | Confirmed. This is the main finding. |
| 6 Perturbation test | Done (Exp 5, `exp5_perturbation.png`). Reported separately from the AnyCalib results, as the proposal says. |
| Robustness ablations | Done (Exp 6). Every variant is within 0.1° of the baseline. |
| Stretch: bundle adjustment | Not possible with AnyCalib (no poses). |

## Answers to the proposal's questions
1. **Do independent estimates disagree?** Yes. Within a sequence, the per-frame focal length spans 3–19%, and per-frame median error ranges, for example, from 2.0° to 6.1° on LibraryA (dist).
2. **Does the shared fit improve ray accuracy?**
   - **Not on average within a scene:** −0.04° mean change; better by more than 0.1° in 3 of 18 cases, worse in 1.
   - **It does remove the risk of a bad frame:** the shared fit beats the worst frame in 18 of 18 cases, by 1.12° on average.
   - The reason is visible in Exp 3: each scene's per-frame curves cluster around a common, scene-specific bias, and pooling lands in the middle of that cluster.
   - **Across scenes that share the lens (Exp 1b):**
     - synthetic, dist: 0.40° (0.72–1.11° with any one scene held out), versus 1.98° within a scene;
     - synthetic, gen: 1.54° versus 2.00°;
     - real: no gain (5.01° and 4.76° versus 4.90° and 4.74°), because all four real scenes are biased the same way (focal too high, lens too narrow at the rim).
3. **How does error change with the number of views?** The mean is flat on 7 of 9 sequences; PoolA (dist) is the exception (1.1° → 0.45°). The spread over subsets falls about 2–3× from N = 1 to N = 4. Error is largest at the rim: about 7° at 75–90° on the real lens, and AnyCalib's rays are too narrow there on every sequence.

## Exp 5: perturbation test (true rays, controlled errors)
Each frame's true rays are perturbed by θ' = θ(1 + ε_k), plus 2° of i.i.d. per-pixel noise. ε_k is either independent per frame (5% sd), a shared bias (7%), or both. Each condition is 30 trials, centred at the true centre. Mean median error at N = 1 → 8:

| condition | real lens | synthetic lens | N=1 / N=8 |
|---|---|---|---|
| pixel noise only | 0.08 → 0.07 | 0.07 → 0.07 | ~1× |
| independent per-frame | 2.54 → 0.97 | 2.29 → 0.88 | 2.6× (√8 = 2.8) |
| shared bias | 4.39 → 4.39 | 4.28 → 4.30 | 1.00× |
| shared bias + independent | 5.69 → 4.43 | 4.84 → 3.76 | 1.3× |

- The procedure behaves as intended: pooling averages out independent per-frame errors and cannot touch a shared one.
- Per-pixel noise is negligible after fitting (0.07°). So AnyCalib's 2–6° is lens-level error, not pixel noise.
- AnyCalib's flat view-count curves (Exp 2) match the "shared bias" regime.
- Minor: on the synthetic lens, "bias + independent" ends slightly *below* "bias only" (3.76 vs 4.30, about 2.5 standard errors over 30 trials). It is probably because angular error doesn't scale linearly with ε. I haven't investigated it; don't over-interpret it.

## Exp 6: ablations of the fitting procedure (AnyCalib rays, image centre)
Mean over sequences and both checkpoints (deg):

| variant | real: per-frame / shared / rim 75–90° | synthetic: per-frame / shared / rim |
|---|---|---|
| baseline (Huber 5 px, balanced, 3000 px, 3 coef) | 4.78 / 4.82 / 7.44 | 2.10 / 1.99 / 3.14 |
| plain least squares | 4.86 / 4.87 / 7.49 | 2.10 / 2.03 / 3.11 |
| Huber 1 px | 4.76 / 4.80 / 7.42 | 2.09 / 1.96 / 3.15 |
| Huber 20 px | 4.86 / 4.87 / 7.49 | 2.10 / 2.02 / 3.11 |
| uniform sampling | 4.79 / 4.85 / 7.42 | 2.09 / 1.97 / 3.16 |
| 1000 px / frame | 4.76 / 4.81 / 7.46 | 2.10 / 1.99 / 3.15 |
| 10000 px / frame | 4.77 / 4.82 / 7.42 | 2.10 / 1.99 / 3.14 |
| 4 coefficients (+ a3 θ⁷) | 4.79 / 4.83 / 7.43 | 2.08 / 1.98 / 3.19 |

- Everything is within 0.1°, so the conclusions don't depend on these choices.
- Huber helps slightly (about 0.05°) over plain least squares. AnyCalib's rays are smooth and have no outliers, so robustness has little to do here.
- A 4th coefficient doesn't help. The reduced model is not the limit, which matches the fits on true rays.
- Every variant stays increasing over the range that matters (4-coef: up to 103°; others: 120°), and no pixel lacks a ray.
- Uniform sampling doesn't let the centre dominate in practice, because the errors are radial and smooth. Keep radius-balanced sampling anyway, as the proposal argues.

## Rectification demo (proposal Sec. 3.4)
Perspective views are rendered from the fisheye frame with each lens: a centre view (90° FOV) and a periphery view (looking 55° to the right, 60° FOV).
- **Lenses compared:** the true lens, the worst per-frame fit, the shared fit for the scene, and the shared fit across scenes with the same lens. All use the dist checkpoint and the image-centre principal point.
- **Metric:** how far image content is displaced from the true-lens view, in output pixels. It depends only on the lens geometry, not on the image.
- **Figures:** each has red/cyan overlays against the true-lens view; content that lines up looks grey.

Median displacement, with p90 in brackets (px):

| sequence | view | worst per-frame | shared (scene) | shared (lens) |
|---|---|---|---|---|
| LibraryA (real) | centre | 26 (52) | 12 (28) | 22 (43) |
| LibraryA (real) | periphery | 55 (101) | 36 (82) | 47 (83) |
| PoolA (synthetic) | centre | 10 (16) | 2 (4) | 1 (1) |
| PoolA (synthetic) | periphery | 17 (55) | 4 (17) | 2 (28) |
| CheckercubeA (synthetic, not used in fitting) | centre / periphery | — | HallwayD lens: 27 / 36; PoolA lens: 2 / 4 | 1 / 2 |

- **The true-lens views are straight**, as they should be (shelf edges, checkerboard lines), which confirms the warp.
- **Synthetic lens:** the shared fit is close to the truth (1–4 px median). The cross-scene lens is best at the centre but worse at the far rim (p90 28 px vs 17 px).
- **Real lens:** every estimate is visibly misregistered, by 12–55 px median, worst at the periphery. That's the bias toward too-narrow at the rim. Here the scene's own shared lens beats the cross-scene one, consistent with Exp 1b.
- **CheckercubeA:** a lens from one scene transfers to another sequence with the same lens. A biased scene (HallwayD) visibly bends the checkerboard rows near the corners.

## Caveats
- **Fit pixels are chosen with the ground-truth valid mask** (θ ≤ 90° real, ≤ 92.5° synthetic). In practice you'd use the image circle from the black border instead. The leak is small but should be stated, or replaced with a border-detected mask once you have the images.
- **The principal point is 6.5 px off the image centre on the real lens.**
  - Fixing it at the image centre (as the proposal says) costs 1.08° even with perfect rays.
  - Refining it doesn't help with AnyCalib's rays, because AnyCalib's own centre also sits at the image centre (cx 572.8–575.7 vs a true 570.4).
  - The true centre only helps at 0–30°. Report the floor next to every real-lens number.
- **The real-lens ground truth is the teammates' own checkerboard calibration**, not one shipped with the dataset. It is only valid to 90°, so the 90–92.5° rim isn't scored on the real lens. That calibration also included a few bad images (RMS 3–27 px), though its Huber loss limits their effect.
- **Few scenes.** The cross-scene result rests on 5 synthetic scenes whose biases happen to cancel; the held-out-scene check helps but isn't proof. With 4 real scenes, all biased the same way, nothing cancels.
- **Comparison definition:** "per-frame" means the average over frames of each frame's median error. The shared-fit error is one median.
- **Scope changes to report:** FAU instead of ScanNet++; AnyCalib (single-image calibration) instead of a feed-forward reconstruction model; MapAnything as the rejected front-end (21–36°).
- **Rectification frames were chosen on purpose:** each figure shows its sequence's *worst* per-frame fit. PoolA is the best synthetic scene, LibraryA a mid-range real one, and HallwayD on CheckercubeA a bad case. Say so on the slide. The displacement numbers for a given lens are the same for any frame.
- **The periphery views reach about 85–88° from the axis,** near the real lens's 90° limit. Pixels outside the valid area are left out of the displacement statistics.
- The perturbation model is deliberately simple: a scale error plus i.i.d. noise. AnyCalib's real error also changes shape (too narrow at the rim, Exp 3). The test shows how pooling works; it doesn't simulate AnyCalib.
- The `90-105°` band on the synthetic lens only covers 90–92.5°.

## Files
- `results/summary.md` — main table.
- `results/experiments.json`, `results/cross_scene.json` — all raw numbers.
- `figs/exp1_indep_vs_shared_{image,true}.png`
- `figs/exp2_view_count_image.png`
- `figs/exp3_signed_radial_anycalib_{dist,gen}.png` — the clearest figure for the shared-bias story.
- `figs/exp4_by_angle_anycalib_{dist,gen}.png`
- `figs/exp5_perturbation.png`
- `results/ablations.json`, `results/perturb.json`
- `figs/rectify_*.png`, `figs/rectified/*.png`, `results/rectify.json`
- `figs/sanity_maps_*.png`
