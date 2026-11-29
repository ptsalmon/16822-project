"""Sanity checks: (1) the network->original pixel mapping reproduces the stored GT rays; (2) the reduced model fitted to
TRUE rays (same sampling, same evaluator) recovers each lens -> floor of the pipeline, with image-centre and true centre."""
import numpy as np
from common import *

for seq in ["LibraryA", "PoolA"]:
    D = load(seq, "anycalib_dist")
    lens = D["lens"]
    g, ok = lens.pixel_to_ray(D["uv"])
    m = D["valid"] & ok
    print(f"{seq}: mapped-GT vs stored-GT max {angular_error(g[m], D['gt'][m]).max():.2e} deg; valid masks agree {np.mean(ok == D['valid']):.4f}")
    ev = Evaluator(lens)
    for name, c in [("image centre", image_centre(lens)), ("true centre", (lens.cx, lens.cy))]:
        idx = sample_idx(D["uv"], D["valid"], c, n=24000)
        K = fit_lens(D["gt"].reshape(-1, 3)[idx], D["uv"].reshape(-1, 2)[idx], c)
        s = ev.score(K)
        print(f"   GT-ray fit, {name:12s} c=({c[0]:.1f},{c[1]:.1f}) f={K['f']:.2f} a1={K['a1']:.3f} a2={K['a2']:.3f}: "
              f"median {s['median']:.3f} p90 {s['p90']:.3f} deg, no-ray {s['no_ray']:.4f}, bands {{{', '.join(f'{k}: {v:.2f}' for k, v in s['bands'].items())}}}")
