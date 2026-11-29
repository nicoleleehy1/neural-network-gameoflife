"""Route 3: how many features does a wide network actually use?

The rule needs about three. If the effective rank of the hidden activations
stays flat as the width grows, the circuit stayed the size of the rule and the
rest of the width is slack.

    python experiments/route3_features.py
"""
import numpy as np

from common import run_all, save, strip_weights

from life.analyze import effective_rank, kernel_rows

WIDTHS = (1, 2, 4, 8, 16)
SEEDS = 4
STEPS = 20000

if __name__ == "__main__":
    jobs = [{"m": m, "seed": 500 + s, "steps": STEPS}
            for m in WIDTHS for s in range(SEEDS)]
    rs = run_all(jobs)

    rows = []
    for r in rs:
        if not r["ok"]:
            continue
        p = [np.array(a) for a in r["weights"]]
        er = effective_rank(p)
        ks = kernel_rows(p)
        rows.append({
            "m": r["m"], "seed": r["seed"],
            "layer1_width": er["layer1"]["width"],
            "layer1_effective_rank": er["layer1"]["effective_rank"],
            "layer1_dead_units": er["layer1"]["dead_units"],
            "bottleneck_width": er["bottleneck"]["width"],
            "bottleneck_effective_rank": er["bottleneck"]["effective_rank"],
            "clean_counters": sum(1 for k in ks if k["nb_spread"] is not None
                                  and k["nb_spread"] < 0.5),
        })

    for m in WIDTHS:
        g = [r for r in rows if r["m"] == m]
        if not g:
            print(f"m={m}: no converged runs")
            continue
        print(f"m={m}: width {g[0]['layer1_width']}, effective rank "
              f"{np.mean([r['layer1_effective_rank'] for r in g]):.2f}, "
              f"{np.mean([r['clean_counters'] for r in g]):.1f} clean counters, "
              f"{np.mean([r['layer1_dead_units'] for r in g]):.1f} dead units "
              f"({len(g)}/{SEEDS} converged)")

    save("route3_features.json", {"steps": STEPS, "seeds": SEEDS, "rows": rows,
                                  "runs": strip_weights(rs)})
