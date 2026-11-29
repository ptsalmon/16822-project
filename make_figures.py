"""Figures from results/experiments.json (+ a visual sanity check from the raw arrays). Writes figs/*.png."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import *

BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a85", "#1a1a19", "#6b6b66"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                     "grid.color": "#e6e6e1", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "savefig.dpi": 160, "savefig.bbox": "tight"})
R = json.load(open(HERE / "results" / "experiments.json"))
import os
PAPER = os.environ.get("PAPER") == "1"          # PAPER=1: no in-figure titles (captions carry them), write to figs/paper/
FIG = HERE / "figs" / "paper" if PAPER else HERE / "figs"
FIG.mkdir(parents=True, exist_ok=True)


def _sup(fig, *a, **k):
    if not PAPER:
        fig.suptitle(*a, **k)
SHORT = {s: s.replace("Livingroom", "Living").replace("Hallway", "Hall") for s in SEQS}


def fig1(mode="image"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, ck in zip(axes, CKPTS):
        for i, s in enumerate(SEQS):
            m = R[ck][s]["modes"][mode]
            pf = [f["median"] for f in m["indep"]]
            ax.scatter(np.full(len(pf), i - 0.12), pf, s=10, color=BLUE, alpha=0.45, lw=0, label="per-frame fit" if i == 0 else None)
            ax.plot([i - 0.24, i], [m["indep_mean_median"]] * 2, color=BLUE, lw=2, label="per-frame fits, mean" if i == 0 else None)
            ax.scatter(i + 0.14, m["shared"]["median"], marker="D", s=30, color=ORANGE, edgecolor="white", lw=1, zorder=3,
                       label="shared fit (8 frames)" if i == 0 else None)
            ax.plot([i - 0.3, i + 0.3], [m["floor"]["median"]] * 2, color=GRAY, lw=1, ls="--", label="floor: same fit on true rays" if i == 0 else None)
        ax.axvline(len(REAL) - 0.5, color=MUTED, lw=0.6)
        ax.text(1.5, 0.98, "real lens", transform=ax.get_xaxis_transform(), ha="center", va="top", color=MUTED)
        ax.text(6, 0.98, "synthetic lens", transform=ax.get_xaxis_transform(), ha="center", va="top", color=MUTED)
        ax.set_xticks(range(len(SEQS)), [SHORT[s] for s in SEQS], rotation=30, ha="right")
        ax.set_title(ck, color=INK, loc="left")
    axes[0].set_ylabel("median angular error (deg)")
    axes[0].set_ylim(0, None)
    axes[1].legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), fontsize=8)
    _sup(fig, f"Exp 1 - independent vs shared lens fit (principal point: {mode} centre)", x=0.07, ha="left", color=INK)
    fig.savefig(FIG / f"exp1_indep_vs_shared_{mode}.png")


def fig2(mode="image"):
    fig, axes = plt.subplots(3, 3, figsize=(10, 7.5), sharex=True)
    for ax, s in zip(axes.ravel(), SEQS):
        for ck, col in zip(CKPTS, (BLUE, ORANGE)):
            vc = R[ck][s]["modes"][mode]["view_count"]
            n = np.array([int(k) for k in vc])
            mu = np.array([vc[k]["mean"] for k in vc]); sd = np.array([vc[k]["std"] for k in vc])
            ax.fill_between(n, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
            ax.plot(n, mu, color=col, lw=2, marker="o", ms=3, label=ck)
        fl = R[CKPTS[0]][s]["modes"][mode]["floor"]["median"]
        ax.axhline(fl, color=GRAY, ls="--", lw=1)
        ax.set_title(f"{s} ({'real' if s in REAL else 'syn'})", loc="left", color=INK)
        ax.set_ylim(0, None)
    for ax in axes[-1]:
        ax.set_xlabel("frames in the shared fit (N)")
    for ax in axes[:, 0]:
        ax.set_ylabel("median error (deg)")
    axes[0, 0].legend(fontsize=8, loc="lower left")
    _sup(fig, "Exp 2 - error vs number of frames pooled (mean ± sd over subsets; dashed = floor on true rays)",
                 x=0.05, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / f"exp2_view_count_{mode}.png")


def binned(x, y, edges):
    c = 0.5 * (edges[1:] + edges[:-1])
    return c, np.array([np.nanmedian(y[(x >= a) & (x < b)]) if ((x >= a) & (x < b)).any() else np.nan
                        for a, b in zip(edges[:-1], edges[1:])])


def fig3(ck="anycalib_dist", mode="image"):
    fig, axes = plt.subplots(3, 3, figsize=(10, 7.5), sharex=True)
    edges = np.arange(0, 95, 5.0)
    for ax, s in zip(axes.ravel(), SEQS):
        ev = Evaluator(lens_for(s))
        m = R[ck][s]["modes"][mode]
        for j, f in enumerate(m["indep"]):
            c, y = binned(ev.tdeg, ev.theta_err_signed(f["K"]), edges)
            ax.plot(c, y, color=BLUE, lw=1, alpha=0.55, label="per-frame fit" if j == 0 else None)
        c, y = binned(ev.tdeg, ev.theta_err_signed(m["shared"]["K"]), edges)
        ax.plot(c, y, color=ORANGE, lw=2.2, label="shared fit")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(f"{s} ({'real' if s in REAL else 'syn'})", loc="left", color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("true angle from axis (deg)")
    for ax in axes[:, 0]:
        ax.set_ylabel("fitted - true angle (deg)")
    axes[0, 0].legend(fontsize=8, loc="lower left")
    _sup(fig, f"Exp 3 - signed radial error of each fitted lens ({ck}; > 0 = lens too wide / focal too small)",
                 x=0.05, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / f"exp3_signed_radial_{ck}.png")


def fig4(ck="anycalib_dist"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, group, name in zip(axes, (REAL, SYN), ("real lens (4 sequences)", "synthetic lens (5 sequences)")):
        def avg(get):
            bands = list(get(R[ck][group[0]]).keys())
            return bands, [np.mean([get(R[ck][s])[b] for s in group]) for b in bands]
        series = [
            ("per-frame fits", lambda r: r["modes"]["image"]["indep_pooled_bands"], BLUE, "-"),
            ("shared fit", lambda r: r["modes"]["image"]["shared"]["bands"], ORANGE, "-"),
            ("shared fit, true centre", lambda r: r["modes"]["true"]["shared"]["bands"], AQUA, "--"),
            ("floor (true rays, image centre)", lambda r: r["modes"]["image"]["floor"]["bands"], GRAY, ":"),
        ]
        for lab, get, col, ls in series:
            b, y = avg(get)
            ax.plot(range(len(b)), y, color=col, ls=ls, lw=2, marker="o", ms=3, label=lab)
        ax.set_xticks(range(len(b)), [f"{x}°" for x in b], rotation=0)
        ax.set_xlabel("true angle band")
        ax.set_title(name, loc="left", color=INK)
    axes[0].set_ylabel("median error (deg), mean over sequences")
    axes[0].set_ylim(0, None)
    axes[0].legend(fontsize=8, loc="upper left")
    _sup(fig, f"Exp 1/4 - error by angle from the axis ({ck})", x=0.06, ha="left", color=INK)
    fig.savefig(FIG / f"exp4_by_angle_{ck}.png")


def sanity_maps(seq="LibraryA", ck="anycalib_dist", k=0):
    """visual check: predicted vs true angle maps and error maps for one frame, at network resolution"""
    D = load(seq, ck)
    m = R[ck][seq]["modes"]["image"]
    th = lambda d: np.degrees(np.arccos(np.clip(d[..., 2], -1, 1)))
    v = D["valid"]
    lens = D["lens"]
    import types
    ev = types.SimpleNamespace()
    E = Evaluator.__new__(Evaluator)
    E.lens, E.uv, E.gt = lens, D["uv"][v], D["gt"][v]
    E.tdeg = th(E.gt)
    def emap(K):
        out = np.full(v.shape, np.nan); out[v] = angular_error(E.rays(K), E.gt); return out
    raw = np.where(v, angular_error(D["pred"][k], D["gt"]), np.nan)
    panels = [("true angle (deg)", np.where(v, th(D["gt"]), np.nan), "viridis", (0, 92)),
              (f"AnyCalib angle, frame {k}", np.where(v, th(D["pred"][k]), np.nan), "viridis", (0, 92)),
              ("raw-ray error (deg)", raw, "magma_r", (0, 10)),
              (f"per-frame fit error", emap(m["indep"][k]["K"]), "magma_r", (0, 10)),
              ("shared fit error", emap(m["shared"]["K"]), "magma_r", (0, 10))]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    for ax, (t, img, cm, lim) in zip(axes, panels):
        im = ax.imshow(img, cmap=cm, vmin=lim[0], vmax=lim[1])
        ax.set_title(t, fontsize=9, color=INK); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    _sup(fig, f"Sanity check - {seq}, {ck}, frame {k} ({D['frames'][k]}), network resolution, valid pixels only",
                 x=0.02, ha="left", color=INK)
    fig.savefig(FIG / f"sanity_maps_{seq}_{ck}.png")


if __name__ == "__main__":
    fig1("image"); fig1("true"); fig2("image"); fig3("anycalib_dist"); fig3("anycalib_gen"); fig4("anycalib_dist"); fig4("anycalib_gen")
    sanity_maps("LibraryA"); sanity_maps("PoolA")
    print("\n".join(sorted(p.name for p in FIG.glob("*.png"))))


def fig5():
    P = json.load(open(HERE / "results" / "perturb.json"))
    cols = {"pixel noise only": GRAY, "independent per-frame": BLUE, "shared bias": ORANGE, "shared bias + independent": AQUA}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (lensname, conds) in zip(axes, P.items()):
        for cname, r in conds.items():
            n = np.arange(1, len(r["mean"]) + 1); mu, sd = np.array(r["mean"]), np.array(r["std"])
            ax.fill_between(n, np.maximum(mu - sd, 0), mu + sd, color=cols[cname], alpha=0.13, lw=0)
            ax.plot(n, mu, color=cols[cname], lw=2, marker="o", ms=3, label=cname)
        ax.set_title(f"{lensname} lens geometry (true rays, perturbed)", loc="left", color=INK)
        ax.set_xlabel("frames in the shared fit (N)")
    axes[0].set_ylabel("median error (deg), mean ± sd over 30 trials")
    axes[0].set_ylim(0, None)
    axes[1].legend(fontsize=8, loc="upper right")
    _sup(fig, "Perturbation test - pooling removes independent per-frame error, not a shared bias "
                 "(spread 5 %, bias 7 %, pixel noise 2°)", x=0.06, ha="left", color=INK)
    if not PAPER:
        fig.subplots_adjust(top=0.83)
    fig.savefig(FIG / "exp5_perturbation.png")


if __name__ == "__main__":
    fig5()
