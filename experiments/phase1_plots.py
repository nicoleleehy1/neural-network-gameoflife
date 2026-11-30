"""Figures for phase 1, read from results/ and weights/, written to figures/.

    python experiments/phase1_plots.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import ROOT, WEIGHTS, load  # noqa: E402

from life import exhaustive as E  # noqa: E402
from life.core import LIFE  # noqa: E402

FIG = os.path.join(ROOT, "figures")
ALIVE, DEAD = "#2a7a4b", "#b5523b"


def scatter_groups(ax, v, c, n, want, title):
    """Every one of the 512 values, at x = count (centre 0 left, 1 right),
    with the min-max range of each (centre, count) group drawn as a bar."""
    rng = np.random.default_rng(0)
    x = n + np.where(c == 0, -0.18, 0.18) + rng.uniform(-0.06, 0.06, len(n))
    ax.scatter(x, v, s=6, c=np.where(want, ALIVE, DEAD), alpha=0.6, lw=0)
    for cc in (0, 1):
        for nn in range(9):
            sel = (c == cc) & (n == nn)
            xx = nn + (-0.18 if cc == 0 else 0.18)
            ax.plot([xx, xx], [v[sel].min(), v[sel].max()], color="k", lw=1)
            ax.plot([xx - 0.08, xx + 0.08], [v[sel].min()] * 2, color="k", lw=1)
            ax.plot([xx - 0.08, xx + 0.08], [v[sel].max()] * 2, color="k", lw=1)
    ax.axhline(0, color="0.6", lw=0.6, ls=":")
    ax.set_xticks(range(9))
    ax.set_title(title, fontsize=9)


def fig_m1():
    nets = [n for n in load("converged.json", folder=WEIGHTS) if n["m"] == 1]
    _, c, n = E.neighbourhoods()
    want = E.truth()
    fig, axes = plt.subplots(len(nets), 4, figsize=(15, 3.2 * len(nets)))
    for row, net in zip(axes, nets):
        p = [np.asarray(a, float) for a in net["weights"]]
        L = E.layers(p)
        roles = E.roles(p)
        for j in range(2):
            scatter_groups(row[j], L["z1"][:, j], c, n, want,
                           f"seed {net['seed']}, unit {j} ({roles[j]}): input to relu")
        g = L["h2"][:, 0]
        scatter_groups(row[2], g, c, n, want, f"seed {net['seed']}: bottleneck")
        gstar = -p[5][0] / p[4][0, 0]
        row[2].axhline(gstar, color="#3366aa", lw=1.2)
        row[2].text(8.4, gstar, " head boundary", color="#3366aa", fontsize=7, va="bottom", ha="right")
        # the head's boundary in the plane of the two first-layer units
        ax = row[3]
        ax.scatter(L["h1"][:, 0], L["h1"][:, 1], s=10, c=np.where(want, ALIVE, DEAD), lw=0)
        W2, b2 = p[2][:, 0], p[3][0]
        lim = max(L["h1"].max(), 1) * 1.05
        xs = np.linspace(0, lim, 50)
        if abs(W2[1]) > 1e-9:
            ax.plot(xs, (gstar - b2 - W2[0] * xs) / W2[1], color="#3366aa", lw=1.2)
        ax.set_xlim(-0.05 * lim, lim)
        ax.set_ylim(-0.05 * lim, lim)
        ax.set_xlabel("unit 0 after relu", fontsize=8)
        ax.set_ylabel("unit 1 after relu", fontsize=8)
        ax.set_title("all 512 cases in the first layer, head boundary in blue", fontsize=9)
    for ax in axes[-1, :3]:
        ax.set_xlabel("live neighbours (left: dead centre, right: live centre)", fontsize=8)
    fig.suptitle("The 25-weight networks on all 512 neighbourhoods "
                 "(green: alive next generation, red: dead; bars: min to max in each group)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "phase1_m1_all_512.png"), dpi=130)
    plt.close(fig)


def fig_spread():
    rows = load("phase1_exhaustive.json")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    rng = np.random.default_rng(1)
    for r in rows:
        live = [u["layout_spread"] for u in r["units"] if u["live"] and u["layout_spread"]]
        keep = [x for x in r["replacements"] if x["how"] == "count" and len(x["replaced"]) == 2][0]
        ok = keep["right_of_512"] == 512
        x = r["m"] + rng.uniform(-0.25, 0.25)
        ax[0].scatter([x] * len(live), live, s=8, color="0.4", lw=0)
        ax[1].scatter(x, keep["right_of_512"], s=22, color=ALIVE if ok else DEAD)
    ax[0].set_yscale("log")
    ax[0].axhline(0.05, color="#3366aa", lw=0.8, ls="--")
    ax[0].set_xlabel("width m")
    ax[0].set_ylabel("layout spread of each live unit")
    ax[0].set_title("how much a unit moves across layouts with the same count", fontsize=9)
    ax[1].set_xlabel("width m")
    ax[1].set_ylabel("cases right out of 512")
    ax[1].set_title("after replacing every unit with its best count-only fit", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "phase1_layout_spread.png"), dpi=130)
    plt.close(fig)


def fig_forming():
    runs = load("phase1_forming.json")["runs"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for r in runs:
        st = [t["step"] for t in r["track"]]
        hi = r["seed"] == 910
        kw = dict(lw=2.2 if hi else 0.9, color="#3366aa" if hi else ("0.3" if r["soup_ok"] else "0.75"),
                  label=f"seed {r['seed']}" if hi else None, zorder=3 if hi else 1)
        ax[0].plot(st, [t["right_of_512"] for t in r["track"]], **kw)
        ax[1].plot(st, [t["best_unit_spread"] or np.nan for t in r["track"]], **kw)
    ax[0].set_ylabel("cases right out of 512")
    ax[1].set_ylabel("most count-like unit: layout spread")
    ax[1].set_yscale("log")
    for a in ax:
        a.set_xlabel("training step")
        a.legend(fontsize=8)
    fig.suptitle("Twelve m = 3 runs (dark: learned Life, light: did not; blue: learned it without a clean counter)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "phase1_forming.png"), dpi=130)
    plt.close(fig)


def fig_highlife():
    arms = load("phase1_highlife.json")["arms"]
    names = list(arms)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    rng = np.random.default_rng(2)
    for i, name in enumerate(names):
        rows = arms[name]["detail"]
        x = i + rng.uniform(-0.15, 0.15, len(rows))
        ax[0].scatter(x, [r["dead_six_right_of_28"] for r in rows], s=22, color="#3366aa")
        ax[1].scatter(x, [r["other_484_right"] for r in rows], s=22, color="0.35")
    for a, t, top in ((ax[0], "dead cell, six neighbours: right out of 28 layouts", 28),
                      (ax[1], "every other case: right out of 484", 484)):
        a.set_xticks(range(len(names)))
        a.set_xticklabels([n.replace("_", " ") for n in names], rotation=20, fontsize=8, ha="right")
        a.axhline(top, color="0.7", lw=0.8, ls=":")
        a.set_title(t, fontsize=9)
    fig.suptitle("HighLife (B36/S23): the one case it adds to Life, scored on its own (8 runs per arm)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "phase1_highlife.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_m1()
    fig_spread()
    if os.path.exists(os.path.join(ROOT, "results", "phase1_forming.json")):
        fig_forming()
    if os.path.exists(os.path.join(ROOT, "results", "phase1_highlife.json")):
        fig_highlife()
    print("wrote", sorted(os.listdir(FIG)))
