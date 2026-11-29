"""Experiments 1, 2 and 4 of the proposal on AnyCalib rays (FAU data). Writes results/experiments.json.

Exp 1  independent per-frame fits vs one shared fit over all 8 frames (+ naive baseline: average of per-frame params)
Exp 2  view count: shared fit on random subsets of N = 1..8 frames (all subsets if <= MAX_SUBSETS, else a random draw)
Exp 4  principal point: fixed at the image centre (proposal), fixed at the true centre (oracle), refined (nonlinear)
Also:  the floor of each centre mode (same fit on TRUE rays), AnyCalib's raw per-pixel ray error, fit runtime.
usage: python run_experiments.py [--seqs LibraryA,PoolA] [--ckpts anycalib_dist]
"""
import argparse
import itertools
import json

import numpy as np

from common import *

MAX_SUBSETS = 20
MODES = ["image", "true", "refined"]


def centre_for(mode, lens):
    return image_centre(lens) if mode in ("image", "refined") else (lens.cx, lens.cy)


def slim(s):
    return {k: v for k, v in s.items() if k != "err"}


def run(seq, ckpt, rng):
    D = load(seq, ckpt)
    lens, F = D["lens"], D["pred"].shape[0]
    ev = Evaluator(lens)
    raw = angular_error(D["pred"][:, D["valid"]], D["gt"][D["valid"]][None])
    out = dict(raw_median=float(np.median(raw)), raw_per_frame=[float(np.median(e)) for e in raw], modes={})
    for mode in MODES:
        c = centre_for(mode, lens)
        kw = dict(refine_centre=(mode == "refined"))
        S = frame_samples(D, c)
        # floor: the same fit on the TRUE rays at the same pixels
        idx = sample_idx(D["uv"], D["valid"], c, n=3000 * F)
        floor = ev.score(fit_lens(D["gt"].reshape(-1, 3)[idx], D["uv"].reshape(-1, 2)[idx], c, **kw))
        indep = [fit_frames(S, [k], c, **kw) for k in range(F)]
        indep_s = [ev.score(K) for K in indep]
        shared = fit_frames(S, range(F), c, **kw)
        shared_s = ev.score(shared)
        avgK = {k: float(np.mean([K[k] for K in indep])) for k in ("f", "a1", "a2", "cx", "cy")}
        avg_s = ev.score(avgK)
        pooled_indep_err = np.concatenate([s["err"] for s in indep_s])
        vc = {}
        for n in range(1, F + 1):
            combos = list(itertools.combinations(range(F), n))
            if len(combos) > MAX_SUBSETS:
                combos = [combos[i] for i in rng.choice(len(combos), MAX_SUBSETS, replace=False)]
            vc[n] = [ev.score(fit_frames(S, cmb, c, **kw))["median"] for cmb in combos]
        out["modes"][mode] = dict(
            centre=c,
            floor=slim(floor),
            indep=[dict(K=K, **slim(s)) for K, s in zip(indep, indep_s)],
            indep_mean_median=float(np.mean([s["median"] for s in indep_s])),
            indep_pooled_bands={k: v[1] for k, v in by_radius(pooled_indep_err, np.tile(ev.tdeg, F), BANDS).items()},
            shared=dict(K=shared, increasing_up_to_deg=float(np.degrees(increasing_until(shared))), **slim(shared_s)),
            param_avg=dict(K=avgK, **slim(avg_s)),
            view_count={n: dict(mean=float(np.mean(v)), std=float(np.std(v)), min=float(np.min(v)), max=float(np.max(v)),
                                n_subsets=len(v)) for n, v in vc.items()},
            f_true=float(lens.fx),
        )
        m = out["modes"][mode]
        fs = [K["f"] for K in indep]
        print(f"{ckpt:13s} {seq:11s} {mode:7s} floor {floor['median']:5.2f} | indep {m['indep_mean_median']:5.2f} "
              f"(frames {min(s['median'] for s in indep_s):.2f}-{max(s['median'] for s in indep_s):.2f}) | shared {shared_s['median']:5.2f} "
              f"| param-avg {avg_s['median']:5.2f} | f indep {min(fs):.0f}-{max(fs):.0f} shared {shared['f']:.0f} true {lens.fx:.0f}"
              + (f" | c ({shared['cx']:.1f},{shared['cy']:.1f}) true ({lens.cx:.1f},{lens.cy:.1f})" if mode == "refined" else ""),
              flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default=",".join(SEQS))
    ap.add_argument("--ckpts", default=",".join(CKPTS))
    ap.add_argument("--out", default=str(HERE / "results" / "experiments.json"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for ckpt in a.ckpts.split(","):
        for seq in a.seqs.split(","):
            res.setdefault(ckpt, {})[seq] = run(seq, ckpt, rng)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)
