"""Figure for phase 2, from results/phase2_fate_pairs.json.

    python experiments/phase2_plots.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import ROOT, load  # noqa: E402

if __name__ == "__main__":
    d = load("phase2_fate_pairs.json")
    names = list(d["models"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    for off, kind, col in ((-0.2, "test / one-cell move", "#3366aa"),
                           (0.2, "test / same count, different pattern", "#2a7a4b")):
        acc, err = [], []
        for n in names:
            r = d["models"][n][kind]
            k = r["right"] + r["wrong"]
            a = r["right"] / k
            acc.append(a)
            err.append(1.96 * np.sqrt(a * (1 - a) / k))
        ax[0].errorbar(np.arange(len(names)) + off, acc, yerr=err, fmt="o", color=col,
                       label=kind.split(" / ")[1], capsize=3)
    ax[0].axhline(0.5, color="0.6", lw=0.8, ls=":")
    ax[0].set_xticks(range(len(names)))
    ax[0].set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax[0].set_ylabel("held-out pairwise accuracy")
    ax[0].set_title("test pairs, same live-cell count (95% intervals)", fontsize=9)
    ax[0].legend(fontsize=8)
    st = [d["models"][n]["stress / r-pentomino, 8 orientations"]["accuracy"] for n in names]
    ax[1].bar(range(len(names)), st, color="0.45")
    ax[1].axhline(24 / 25, color="#b5523b", lw=1, ls="--")
    ax[1].text(len(names) - 0.5, 24 / 25, "always pick the r-pentomino", color="#b5523b",
               fontsize=7, ha="right", va="bottom")
    ax[1].set_xticks(range(len(names)))
    ax[1].set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax[1].set_ylim(0, 1)
    ax[1].set_title("r-pentomino vs its one-cell moves, never trained on", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "phase2_fate_pairs.png"), dpi=130)
    print("wrote figures/phase2_fate_pairs.png")
