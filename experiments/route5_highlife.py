"""Route 5: is the neighbour counter a feature the rules share?

Take a network that learned Life, freeze its 3x3 filters, and retrain only the
1x1 layers on HighLife (B36/S23). If the counter transfers, this should beat
training HighLife from scratch at the same width.

    python experiments/route5_highlife.py
"""
import numpy as np

from common import WEIGHTS, load, run_all, save, strip_weights

STEPS = 20000
DONOR_M = 4      # a width where training from scratch sometimes works, so the
SEEDS = 8        # comparison has room to show a difference either way
HIGHLIFE = [[3, 6], [2, 3]]

if __name__ == "__main__":
    nets = load("converged.json", folder=WEIGHTS)
    donors = [n for n in nets if n["m"] == DONOR_M][:SEEDS]
    assert donors, f"no converged networks at m={DONOR_M}"
    print(f"{len(donors)} donor networks at m={DONOR_M}")

    # Three arms. The random-freeze arm is the control: without it, any
    # advantage from freezing could just be "fewer parameters to fit".
    arms = {
        "life_counter_frozen": [
            {"m": DONOR_M, "seed": 700 + i, "steps": STEPS, "rule": HIGHLIFE,
             "freeze_first": [n["weights"][0], n["weights"][1]]}
            for i, n in enumerate(donors)],
        "random_frozen": [
            {"m": DONOR_M, "seed": 750 + i, "steps": STEPS, "rule": HIGHLIFE,
             "freeze_first": [np.random.default_rng(750 + i).normal(0, 1, (9, 2 * DONOR_M)).tolist(),
                              np.zeros(2 * DONOR_M).tolist()]}
            for i in range(len(donors))],
        "from_scratch": [
            {"m": DONOR_M, "seed": 800 + i, "steps": STEPS, "rule": HIGHLIFE}
            for i in range(len(donors))],
    }

    out = {"steps": STEPS, "donor_m": DONOR_M, "arms": {}}
    for name, jobs in arms.items():
        rs = run_all(jobs)
        ok = sum(r["ok"] for r in rs)
        med = float(np.median([r["err"] for r in rs]))
        print(f"{name:>22}: {ok}/{len(rs)} perfect, median cell error {med:.5f}")
        out["arms"][name] = {"perfect": ok, "runs": len(rs), "median_err": med,
                             "detail": strip_weights(rs)}

    save("route5_highlife.json", out)
