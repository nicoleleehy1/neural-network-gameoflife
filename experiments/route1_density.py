"""Route 1b: does the density of the training soups decide whether it learns?

Minimal width, fixed density instead of one drawn per board. The 2020 paper
reports a sweet spot near 0.38.

    python experiments/route1_density.py
"""
from common import run_all, save, strip_weights

DENSITIES = (0.2, 0.3, 0.38, 0.5, 0.7)
SEEDS = 16
STEPS = 20000

if __name__ == "__main__":
    jobs = [{"m": 1, "seed": s, "dens": d, "steps": STEPS}
            for d in DENSITIES for s in range(SEEDS)]
    rs = run_all(jobs)

    summary = []
    for d in DENSITIES:
        g = [r for r in rs if r["dens"] == d]
        row = {"density": d, "runs": len(g), "perfect": sum(r["ok"] for r in g)}
        summary.append(row)
        print(f"d={d}: {row['perfect']}/{row['runs']} perfect")

    save("route1_density.json", {"steps": STEPS, "seeds": SEEDS,
                                 "summary": summary, "runs": strip_weights(rs)})
