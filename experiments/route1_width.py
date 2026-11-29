"""Route 1a: how wide does the network have to be before it learns the rule?

L(1, m) for m = 1, 2, 3, 4, 6, sixteen seeds each. A run counts only if it gets
every cell of fifty unseen boards right.

    python experiments/route1_width.py
"""
import numpy as np

from common import RESULTS, WEIGHTS, run_all, save, strip_weights

WIDTHS = (1, 2, 3, 4, 6)
SEEDS = 16
STEPS = 20000

if __name__ == "__main__":
    jobs = [{"m": m, "seed": s, "steps": STEPS}
            for m in WIDTHS for s in range(SEEDS)]
    rs = run_all(jobs)

    summary = []
    for m in WIDTHS:
        g = [r for r in rs if r["m"] == m]
        row = {"m": m, "weights_in_net": 2 * m * m + 22 * m + 1,
               "runs": len(g), "perfect": sum(r["ok"] for r in g),
               "median_err": round(float(np.median([r["err"] for r in g])), 5)}
        summary.append(row)
        print(f"m={m}: {row['perfect']}/{row['runs']} perfect, "
              f"median cell error {row['median_err']}")

    save("route1_width.json", {"steps": STEPS, "seeds": SEEDS,
                               "summary": summary, "runs": strip_weights(rs)})
    # keep the converged networks: the figures and the llm tasks read these
    save("converged.json", [r for r in rs if r["ok"]], folder=WEIGHTS)
