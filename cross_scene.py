"""Exp 1b: pool frames ACROSS scenes that share the lens (4 real sequences = one physical lens; 5 synthetic = one lens).
Scene biases differ in sign/size (Exp 3), so cross-scene pooling might cancel what within-scene pooling cannot.
Scored on every sequence of that lens. Image-centre principal point (proposal). -> results/cross_scene.json"""
import json
import numpy as np
from common import *

R = json.load(open(HERE / "results" / "experiments.json"))
out = {}
for ck in CKPTS:
    for name, group in (("real", REAL), ("synthetic", SYN)):
        lens = lens_for(group[0]); c = image_centre(lens); ev = Evaluator(lens)
        S = {s: frame_samples(load(s, ck), c) for s in group}
        allS = [x for s in group for x in S[s]]
        K = fit_frames(allS, range(len(allS)), c)
        loo = {}
        for s in group:   # leave-one-scene-out: lens fitted on the OTHER scenes only
            rest = [x for t in group if t != s for x in S[t]]
            loo[s] = ev.score(fit_frames(rest, range(len(rest)), c))["median"]
        out.setdefault(ck, {})[name] = dict(K=K, median=ev.score(K)["median"], bands=ev.score(K)["bands"],
                                            n_frames=len(allS), f_true=lens.fx, leave_one_scene_out=loo,
                                            within_scene=[R[ck][s]["modes"]["image"]["shared"]["median"] for s in group],
                                            per_frame=[R[ck][s]["modes"]["image"]["indep_mean_median"] for s in group])
        o = out[ck][name]
        print(f"{ck:13s} {name:9s} cross-scene shared ({o['n_frames']} frames): {o['median']:.2f} deg, f {K['f']:.0f} (true {lens.fx:.0f}) | "
              f"within-scene shared {np.round(o['within_scene'], 2).tolist()} mean {np.mean(o['within_scene']):.2f} | "
              f"per-frame mean {np.mean(o['per_frame']):.2f} | leave-one-scene-out {np.round(list(loo.values()), 2).tolist()}")
json.dump(out, open(HERE / "results" / "cross_scene.json", "w"), indent=1)
