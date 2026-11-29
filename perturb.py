"""Controlled perturbation test (proposal Sec. 6): does pooling remove independent per-frame errors but not a shared bias?

Rays = TRUE rays at the network pixel grid, perturbed per frame k:
    theta' = theta (1 + eps_k),   eps_k = bias + N(0, spread)         (a per-frame lens-scale error)
    then i.i.d. per-pixel noise: each ray component + N(0, sigma), renormalised
Then the same pipeline (sampling, Huber fit, evaluator) as on AnyCalib's rays. Magnitudes match AnyCalib roughly:
per-frame focal spread a few %, shared focal bias ~7 %, raw-ray noise ~ degrees. Reported SEPARATELY from AnyCalib
results (it tests the fitting procedure, not the network). Centre fixed at the TRUE centre so the floor is ~0.
-> results/perturb.json
"""
import json

import numpy as np

from common import *

TRIALS, F = 30, 8
CONDS = {  # name: (bias, spread, pixel sigma in deg)
    "pixel noise only": (0.0, 0.0, 2.0),
    "independent per-frame": (0.0, 0.05, 2.0),
    "shared bias": (0.07, 0.0, 2.0),
    "shared bias + independent": (0.07, 0.05, 2.0),
}


def perturbed_frames(D, centre, bias, spread, sigma_deg, rng, seed):
    gt, v = D["gt"], D["valid"]
    th = np.arccos(np.clip(gt[..., 2], -1, 1))
    az = np.arctan2(gt[..., 1], gt[..., 0])
    S, eps = [], []
    for k in range(F):
        e = bias + spread * rng.standard_normal()
        t = th * (1 + e)
        d = np.stack([np.sin(t) * np.cos(az), np.sin(t) * np.sin(az), np.cos(t)], -1)
        d = d + np.radians(sigma_deg) / np.sqrt(2) * rng.standard_normal(d.shape)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        idx = sample_idx(D["uv"], v, centre, n=3000, seed=seed + k)
        S.append((d.reshape(-1, 3)[idx], D["uv"].reshape(-1, 2)[idx]))
        eps.append(e)
    return S, eps


def main():
    out = {}
    for lensname, seq in (("real", "LibraryA"), ("synthetic", "PoolA")):
        D = load(seq, "anycalib_dist")         # only its pixel grid, true rays and valid mask are used
        lens = D["lens"]; c = (lens.cx, lens.cy); ev = Evaluator(lens)
        for cname, (b, s, sg) in CONDS.items():
            rng = np.random.default_rng(1)
            err = np.zeros((TRIALS, F))
            for t in range(TRIALS):
                S, _ = perturbed_frames(D, c, b, s, sg, rng, seed=100 * t)
                order = rng.permutation(F)
                for n in range(1, F + 1):       # nested random subsets: first n frames of a random order
                    err[t, n - 1] = ev.score(fit_frames(S, order[:n], c))["median"]
            out.setdefault(lensname, {})[cname] = dict(bias=b, spread=s, sigma_deg=sg,
                                                       mean=err.mean(0).tolist(), std=err.std(0).tolist())
            print(f"{lensname:9s} {cname:26s} N=1 {err[:, 0].mean():.2f}±{err[:, 0].std():.2f}  N=4 {err[:, 3].mean():.2f}±{err[:, 3].std():.2f}  "
                  f"N=8 {err[:, 7].mean():.2f}±{err[:, 7].std():.2f}  (N=1/N=8 {err[:, 0].mean() / err[:, 7].mean():.2f}x)", flush=True)
    json.dump(out, open(HERE / "results" / "perturb.json", "w"), indent=1)


if __name__ == "__main__":
    main()
