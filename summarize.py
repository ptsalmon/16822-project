"""Summary table + checks from results/experiments.json -> results/summary.md"""
import json
import numpy as np
from common import *

R = json.load(open(HERE / "results" / "experiments.json"))
L = ["| ckpt | sequence | raw rays | per-frame fit: mean (worst frame) | shared fit | param-avg | shared, true c | f per-frame range | f shared | f true | sd over subsets N=1 -> N=4 |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
wins, worst_gain, rel, mono, secs, noray = [], [], [], [], [], []
for ck in CKPTS:
    for s in SEQS:
        r = R[ck][s]; m = r["modes"]["image"]; t = r["modes"]["true"]
        pf = [f["median"] for f in m["indep"]]; fs = [f["K"]["f"] for f in m["indep"]]
        L.append(f"| {ck.split('_')[1]} | {s} | {r['raw_median']:.2f} | {np.mean(pf):.2f} ({max(pf):.2f}) | {m['shared']['median']:.2f} | "
                 f"{m['param_avg']['median']:.2f} | {t['shared']['median']:.2f} | {min(fs):.0f}-{max(fs):.0f} | {m['shared']['K']['f']:.0f} | "
                 f"{m['f_true']:.0f} | {m['view_count']['1']['std']:.2f} -> {m['view_count']['4']['std']:.2f} |")
        wins.append(np.mean(pf) - m["shared"]["median"]); worst_gain.append(max(pf) - m["shared"]["median"])
        rel.append(abs(m['shared']['K']['f'] - m['f_true']) / m['f_true'])
        mono.append(m["shared"]["increasing_up_to_deg"]); noray.append(max([m["shared"]["no_ray"]] + [f["no_ray"] for f in m["indep"]]))
        secs += [f["K"]["seconds"] for f in m["indep"]] + [m["shared"]["K"]["seconds"]]
wins, worst_gain = np.array(wins), np.array(worst_gain)
txt = "\n".join(L) + f"""

All errors: median angular error (deg) over valid pixels of the original image (every 4th pixel); principal point fixed
at the image centre unless stated. Floor (same fit on true rays): real lens {R[CKPTS[0]]['LibraryA']['modes']['image']['floor']['median']:.2f} deg with
the image centre, {R[CKPTS[0]]['LibraryA']['modes']['true']['floor']['median']:.2f} deg with the true centre; synthetic 0.00 deg.

- shared minus mean per-frame: {np.round(-wins, 2).tolist()}
  shared better by > 0.1 deg in {(wins > 0.1).sum()}/18, worse by > 0.1 deg in {(wins < -0.1).sum()}/18, mean change {-wins.mean():+.2f} deg
- shared vs WORST frame: better in {(worst_gain > 0).sum()}/18, by {worst_gain.mean():.2f} deg on average
- shared focal error vs truth: median {100*np.median(rel):.1f} %, max {100*np.max(rel):.1f} %
- shared r(theta) positive and increasing up to >= {min(mono):.1f} deg in every case (needs 90 real / 92.5 synthetic)
- largest no-ray share over all fits: {max(noray):.4f}
- fit runtime: median {1000*np.median(secs):.0f} ms, max {1000*np.max(secs):.0f} ms per fit (3000 px per frame, Huber, scipy)
"""
open(HERE / "results" / "summary.md", "w").write(txt)
print(txt)
