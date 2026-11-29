"""Robustness ablations of the fitting procedure on AnyCalib's rays (image-centre principal point, as in the proposal).
Each config changes ONE thing from the baseline (Huber 5 px, radius-balanced sampling, 3000 px/frame, 3 coefficients).
For each: per-frame fits and the shared 8-frame fit on all 9 sequences x 2 checkpoints; also the same fit on TRUE rays
(floor). -> results/ablations.json
"""
import json

import numpy as np

from common import *

BASE = dict(loss="huber", f_scale=5.0, bins=10, n=3000, n_coef=3)
CONFIGS = {
    "baseline (Huber 5 px, balanced, 3000 px, 3 coef)": {},
    "plain least squares": dict(loss="linear"),
    "Huber 1 px": dict(f_scale=1.0),
    "Huber 20 px": dict(f_scale=20.0),
    "uniform sampling": dict(bins=1),
    "1000 px / frame": dict(n=1000),
    "10000 px / frame": dict(n=10000),
    "4 coefficients (+ a3 theta^7)": dict(n_coef=4),
}


def run():
    out = {}
    data = {(ck, s): load(s, ck) for ck in CKPTS for s in SEQS}
    evs = {s: Evaluator(lens_for(s)) for s in SEQS}
    for name, over in CONFIGS.items():
        cfg = {**BASE, **over}
        fkw = dict(loss=cfg["loss"], f_scale=cfg["f_scale"], n_coef=cfg["n_coef"])
        rows = {}
        for (ck, s), D in data.items():
            c = image_centre(D["lens"]); ev = evs[s]
            S = frame_samples(D, c, n=cfg["n"], bins=cfg["bins"])
            ind = [ev.score(fit_frames(S, [k], c, **fkw)) for k in range(len(S))]
            sh_K = fit_frames(S, range(len(S)), c, **fkw)
            sh = ev.score(sh_K)
            idx = sample_idx(D["uv"], D["valid"], c, n=cfg["n"] * len(S), bins=cfg["bins"])
            fl = ev.score(fit_lens(D["gt"].reshape(-1, 3)[idx], D["uv"].reshape(-1, 2)[idx], c, **fkw))
            rows[f"{ck}/{s}"] = dict(indep=float(np.mean([x["median"] for x in ind])),
                                     indep_worst=float(np.max([x["median"] for x in ind])),
                                     shared=sh["median"], shared_rim=sh["bands"].get("75-90", np.nan),
                                     floor=fl["median"], mono_deg=float(np.degrees(increasing_until(sh_K))),
                                     no_ray=max([sh["no_ray"]] + [x["no_ray"] for x in ind]), seconds=sh_K["seconds"])
        out[name] = rows
        agg = lambda key, grp: np.mean([r[key] for k, r in rows.items() if k.split("/")[1] in grp])
        print(f"{name:48s} real: indep {agg('indep', REAL):.2f} worst {agg('indep_worst', REAL):.2f} shared {agg('shared', REAL):.2f} "
              f"rim {agg('shared_rim', REAL):.2f} floor {agg('floor', REAL):.2f} | syn: indep {agg('indep', SYN):.2f} "
              f"worst {agg('indep_worst', SYN):.2f} shared {agg('shared', SYN):.2f} rim {agg('shared_rim', SYN):.2f} "
              f"floor {agg('floor', SYN):.3f} | min mono {min(r['mono_deg'] for r in rows.values()):.0f} deg, "
              f"no-ray {max(r['no_ray'] for r in rows.values()):.3f}, shared fit {1000 * np.median([r['seconds'] for r in rows.values()]):.0f} ms",
              flush=True)
    json.dump(out, open(HERE / "results" / "ablations.json", "w"), indent=1)


if __name__ == "__main__":
    run()
