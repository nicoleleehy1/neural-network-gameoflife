"""Route 6: when during training does the counter appear?

Checkpoints a handful of runs and tracks, at each one: the validation error, how
uniform the eight neighbour weights are, and how well a linear probe reads the
neighbour count out of the hidden layer. The question is whether the feature
shows up before or after the error falls.

    python experiments/route6_forming.py
"""
import numpy as np

from common import run_all, save

from life.analyze import kernel_rows, probe_count

CHECKPOINT = 250
STEPS = 20000
# m=3 converges about two thirds of the time, so a dozen runs gives both
# the runs that learn the rule and the runs that don't, to compare.
JOBS = [{"m": 3, "seed": 900 + i, "steps": STEPS, "checkpoint": CHECKPOINT}
        for i in range(12)]

if __name__ == "__main__":
    rs = run_all(JOBS)
    out = []
    for r in rs:
        track = []
        for c in r["history"]:
            p = [np.array(a) for a in c["weights"]]
            spreads = [k["nb_spread"] for k in kernel_rows(p)
                       if k["nb_spread"] is not None]
            track.append({
                "step": c["step"],
                "err": round(c["err"], 5),
                "best_nb_spread": round(min(spreads), 4) if spreads else None,
                "probe_r2": probe_count(p, n=8)["layer1"]["r2"],
            })
        first_good = next((t["step"] for t in track if t["err"] < 0.01), None)
        first_counter = next((t["step"] for t in track
                              if t["best_nb_spread"] is not None
                              and t["best_nb_spread"] < 0.2), None)
        print(f"m={r['m']} seed={r['seed']}: error under 1% at step {first_good}, "
              f"a counter formed at step {first_counter}, final ok={r['ok']}")
        out.append({"m": r["m"], "seed": r["seed"], "ok": r["ok"],
                    "first_err_under_1pct": first_good,
                    "first_counter_step": first_counter, "track": track})

    both = [o for o in out if o["first_counter_step"] and o["first_err_under_1pct"]]
    if both:
        lead = [o["first_err_under_1pct"] - o["first_counter_step"] for o in both]
        print(f"\nin {sum(1 for l in lead if l > 0)}/{len(both)} runs the counter "
              f"formed before the error fell, by a median of "
              f"{int(np.median(lead))} steps")
    print(f"a counter formed in {sum(1 for o in out if o['first_counter_step'])}"
          f"/{len(out)} runs; {sum(1 for o in out if o['ok'])} of those learned the rule")
    save("route6_forming.json", {"checkpoint_every": CHECKPOINT, "runs": out})
