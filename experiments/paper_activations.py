"""Replicating the 2026 polynomial-activation paper, at minimal width.

Ahmed & Davis (arXiv:2606.23587) report that the minimal 25-weight network
almost never learns Life with relu, and almost always learns it with a
learnable degree-2 polynomial in its place. Their numbers, 16 runs each:
polynomial 1.00, prelu 0.97, square 0.94, silu 0.94, root square 0.50,
leaky relu 0.25, celu 0.06, sigmoid 0.00, tanh 0.00, relu 0.00.

This runs the same comparison on this codebase. It is not a line-by-line
replication: the training loop here draws a fresh soup every step rather than
looping over a fixed set, which is why relu already reaches 3 of 16 in route 1
where they report 0 of 16. What the two should agree on is the ordering, and
the size of the gap between relu and the polynomial.

    python experiments/paper_activations.py
"""
import numpy as np

from common import run_all, save, strip_weights

from life.model import ACTS

SEEDS = 16
STEPS = 20000

if __name__ == "__main__":
    jobs = [{"m": 1, "seed": s, "steps": STEPS, "act": a}
            for a in ACTS for s in range(SEEDS)]
    rs = run_all(jobs)

    summary = []
    for a in ACTS:
        g = [r for r in rs if r["act"] == a]
        row = {"activation": a,
               "runs": len(g),
               "perfect": sum(r["ok"] for r in g),
               "rate": round(sum(r["ok"] for r in g) / len(g), 4),
               "median_err": round(float(np.median([r["err"] for r in g])), 5)}
        summary.append(row)

    for row in sorted(summary, key=lambda r: -r["rate"]):
        print(f"{row['activation']:>12}: {row['perfect']:>2}/{row['runs']} perfect "
              f"({row['rate']:.2f}), median cell error {row['median_err']}")

    save("paper_activations.json",
         {"steps": STEPS, "seeds": SEEDS, "width": 1,
          "paper_rates": {"poly2": 1.00, "prelu": 0.97, "square": 0.94,
                          "silu": 0.94, "root_square": 0.50, "leaky_relu": 0.25,
                          "celu": 0.06, "sigmoid": 0.00, "tanh": 0.00,
                          "relu": 0.00},
          "summary": summary, "runs": strip_weights(rs)})
