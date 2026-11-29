# One Lens, Many Views: Multi-View Fisheye Calibration from Predicted Rays

16-822 Geometry-based Methods in Vision, Fall 2026: Riu Cherdchusakulchai (rcherdch), Peter Salmon (psalmon).

We fit one explicit fisheye lens model, r(θ) = fθ + a1θ³ + a2θ⁵, to camera rays predicted by AnyCalib, either per image or shared across images of the same lens. Each fit is scored against ground-truth rays on the FAU fisheye data set.

**Report:** [`report/report.pdf`](report/report.pdf) (IEEE two-column). Detailed notes and caveats are in [`PROGRESS.md`](PROGRESS.md).

## Main findings
- **Per-frame fits disagree:** the focal length spreads 3–19% across one sequence's frames.
- **Within a scene, a shared fit doesn't improve average accuracy (−0.04°),** but it always beats the worst frame, by 1.1° on average.
  - The cause is a bias shared by every frame of a scene, and pooling can't remove it.
  - A controlled perturbation test reproduces this.
- **Pooling across scenes that share the lens helps only when their biases differ:**
  - synthetic lens: 1.98° → 0.40°;
  - real lens: no gain.
- **The fitting choices don't matter:** every ablation is within 0.1°.

## Layout
| Path | What it is |
|---|---|
| `common.py` | Loading, the coordinate mapping, the lens fit (Huber, radius-balanced sampling) and evaluation. |
| `sanity.py` | Checks the pixel mapping and the floor of fitting true rays. |
| `run_experiments.py` | Exp 1, 2, 4: independent vs shared fits, number of views, principal point. |
| `cross_scene.py` | Exp 1b: pooling across scenes that share a lens, with a leave-one-scene-out check. |
| `perturb.py` | Exp 5: controlled perturbation test. |
| `ablations.py` | Exp 6: fitting-procedure ablations. |
| `summarize.py` | Writes `results/summary.md`. |
| `make_figures.py` | Writes `figs/`; with `PAPER=1`, title-free versions go to `figs/paper/`. |
| `rectify.py` | Rectification demo; needs the FAU images. |
| `fetch_frames.py` | Downloads only the needed frames from the FAU zips, using HTTP range requests. |
| `lib/` | `fisheye_rays.py` and `calib_kb.json`: ground-truth lens models and the real-lens calibration, unchanged from the AnyCalib results bundle. |
| `upstream/` | Scripts that produced the inputs: the checkerboard calibration and the AnyCalib runs. They contain server paths; see `upstream/README.md`. |
| `results/` | All numbers in JSON, plus the summary table. |
| `figs/`, `report/` | Figures and the LaTeX report. |

## Reproducing
Setup:
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

**Inputs.** Two things aren't in the repo:
- **AnyCalib's predicted rays** (`anycalib_<ckpt>_<seq>.npz`, about 90 MB), from the AnyCalib results bundle. Point to them with `ANYCALIB_RESULTS`; the default is `~/Downloads/anycalib_fau_results/results`.
- **The FAU images**, which only the rectification demo needs. They are free for research use only, so they're kept out of git (`data/` is ignored).

Fetch the 8 evaluated frames of each sequence (about 16 MB per sequence instead of the full ~1 GB zips):
```bash
U=https://data.fau.de/public/71/04/341740471
.venv/bin/python fetch_frames.py $U/LibraryA.zip data/LibraryA LibraryA_0001.png LibraryA_0072.png LibraryA_0144.png LibraryA_0215.png LibraryA_0286.png LibraryA_0357.png LibraryA_0429.png LibraryA_0500.png
.venv/bin/python fetch_frames.py $U/PoolA.zip data/PoolA PoolA_0001.png PoolA_0108.png PoolA_0216.png PoolA_0323.png PoolA_0430.png PoolA_0537.png PoolA_0645.png PoolA_0752.png
.venv/bin/python fetch_frames.py $U/CheckercubeA.zip data/CheckercubeA CheckercubeA_0001.png
```

Run:
```bash
.venv/bin/python sanity.py
.venv/bin/python run_experiments.py      # about 2 min
.venv/bin/python cross_scene.py
.venv/bin/python perturb.py              # about 1 min
.venv/bin/python ablations.py
.venv/bin/python summarize.py
.venv/bin/python make_figures.py
.venv/bin/python rectify.py --images data
PAPER=1 .venv/bin/python make_figures.py && PAPER=1 .venv/bin/python rectify.py --images data
cd report && tectonic report.tex         # brew install tectonic
```

## Data and credits
- LMS FAU fisheye data set: A. Eichenseer and A. Kaup, ICASSP 2016. Free for research use only: https://www.lms.tf.fau.eu/fisheye-data-set/
- AnyCalib: https://github.com/javrtg/AnyCalib
