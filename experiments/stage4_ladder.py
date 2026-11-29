"""Stage 4, the size ladder: the same rule zoo at growing width.

The small zoo is readable by running the network by hand. The weight-space
programming post reads a 17,253-weight policy, which no one can run by hand.
This trains the six rules at widths from 305 to about 17,400 weights so the
models can be walked up the ladder until reading breaks.

    python experiments/stage4_ladder.py       # ~30 min on 4 cores
"""
import numpy as np

from common import WEIGHTS, run_all, save, strip_weights
from stage4_zoo import RULES

WIDTHS = (8, 16, 32, 64, 88)     # 2m^2 + 22m + 1 weights: 305 ... 17,425
SEEDS = 2
# Wide networks converge fast (3,000 steps is enough for life at m = 88), but
# at m = 8, 4,000 steps left half the rules unconverged, so it gets 20,000.
STEPS = 4000


def steps(m):
    return 20000 if m <= 8 else STEPS


def n_weights(m):
    return 2 * m * m + 22 * m + 1


if __name__ == "__main__":
    jobs = [{"m": m, "seed": 1000 + 100 * i + 10 * k + s, "steps": steps(m), "rule": rule}
            for i, m in enumerate(WIDTHS) for k, rule in enumerate(RULES.values())
            for s in range(SEEDS if m < 64 else 1)]
    jobs.sort(key=lambda j: -j["m"])          # the slow ones first
    rs = run_all(jobs, workers=4)
    names = {str(r): n for n, r in RULES.items()}
    kept, summary = [], {}
    for job, r in zip(jobs, rs):
        r["rule"] = names[str(job["rule"])]
        key = f"m={r['m']} {r['rule']}"
        summary.setdefault(key, [0, 0])
        summary[key][1] += 1
        if r["ok"]:
            summary[key][0] += 1
            r["weights"] = [np.round(np.asarray(a), 4).tolist() for a in r["weights"]]
            kept.append(r)
    for key, (ok, n) in sorted(summary.items()):
        print(f"{key:>22}: {ok}/{n} perfect")
    save("ladder.json", kept, folder=WEIGHTS)
    save("stage4_ladder.json", {"widths": WIDTHS, "n_weights": [n_weights(m) for m in WIDTHS],
                                "steps": STEPS, "perfect": summary, "detail": strip_weights(rs)})
