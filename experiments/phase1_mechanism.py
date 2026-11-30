"""Phase 1: verify what the one-step networks learned, on all 512 inputs.

Three parts, each written to its own results file:

  exhaustive  every converged Life network on all 512 neighbourhoods: the
              decisions, how much each unit moves across layouts that share a
              (centre, count), and what happens when the learned checks are
              replaced by the proposed computation with the rest frozen.
  highlife    the same test on HighLife (B36/S23) networks, with the dead
              cells that have six neighbours -- the one case HighLife adds --
              scored on their own, and a true-count oracle arm whose first
              layer is fixed to an exact neighbour counter.
  forming     the route 6 runs again, checkpointed, recording at each
              checkpoint how many of the 512 cases are right and how much the
              units vary across layouts, including the run that learned Life
              without a clean counter.

    python experiments/phase1_mechanism.py            # all three, ~20 min
    python experiments/phase1_mechanism.py forming    # just one part
"""
import sys

import numpy as np

from common import WEIGHTS, load, run_all, save, strip_weights

from life.core import HIGHLIFE, LIFE
from life import exhaustive as E

ROLE_SETS = [{"crowding"}, {"company"}, {"crowding", "company"}]


def read_net(p, rule=LIFE):
    r = E.report(p, rule)
    r["roles"] = E.roles(p)
    r["replacements"] = [E.replace(p, w, "count", rule=rule) for w in ROLE_SETS]
    if np.asarray(p[0]).shape[1] == 2:      # the proposed checks only have
        r["replacements"] += [E.replace(p, w, "textbook", rule=rule)   # fixed
                              for w in ROLE_SETS]                       # thresholds at m=1
    return r


def exhaustive():
    nets = load("converged.json", folder=WEIGHTS)
    out = []
    for n in nets:
        r = read_net(n["weights"])
        r.update(m=n["m"], seed=n["seed"])
        out.append(r)
        live = [u["layout_spread"] for u in r["units"] if u["live"]]
        both = [x for x in r["replacements"] if len(x["replaced"]) == 2 and x["how"] == "count"][0]
        print(f"m={n['m']} seed={n['seed']}: {r['right_of_512']}/512, worst unit layout "
              f"spread {max(live):.4f}, count replacement keeps {both['right_of_512']}/512")
    save("phase1_exhaustive.json", out)


# ---------------------------------------------------------------- highlife

def oracle_first_layer(m):
    """A frozen first layer that is an exact counter: unit j is
    relu(n + c/2 - t_j), knots t_j half a step apart, so every one of the 18
    (centre, count) cases lands on its own value of n + c/2 and the 1x1 layers
    can carve out any rule from it, given the width."""
    k = 2 * m
    W1 = np.ones((9, k))
    W1[4, :] = 0.5
    knots = 0.25 + 0.5 * np.arange(k)
    return W1.tolist(), (-knots).tolist()


def highlife():
    donors = [n for n in load("converged.json", folder=WEIGHTS) if n["m"] == 4][:8]
    HL = [list(HIGHLIFE[0]), list(HIGHLIFE[1])]
    arms = {   # the first three are route 5's arms, same seeds, weights kept
        "life_counter_frozen_m4": [
            {"m": 4, "seed": 700 + i, "steps": 20000, "rule": HL,
             "freeze_first": [n["weights"][0], n["weights"][1]]} for i, n in enumerate(donors)],
        "random_frozen_m4": [
            {"m": 4, "seed": 750 + i, "steps": 20000, "rule": HL,
             "freeze_first": [np.random.default_rng(750 + i).normal(0, 1, (9, 8)).tolist(),
                              np.zeros(8).tolist()]} for i in range(len(donors))],
        "from_scratch_m4": [{"m": 4, "seed": 800 + i, "steps": 20000, "rule": HL}
                            for i in range(len(donors))],
        "true_count_frozen_m8": [{"m": 8, "seed": 850 + i, "steps": 20000, "rule": HL,
                                  "freeze_first": list(oracle_first_layer(8))} for i in range(8)],
        "from_scratch_m8": [{"m": 8, "seed": 870 + i, "steps": 20000, "rule": HL}
                            for i in range(8)],
    }
    _, c, n = E.neighbourhoods()
    six = (c == 0) & (n == 6)
    want = E.truth(HIGHLIFE)
    life = E.truth(LIFE)
    out = {"arms": {}}
    for name, jobs in arms.items():
        rs = run_all(jobs)
        rows = []
        for r in rs:
            L = E.layers(r["weights"])
            got = L["logit"] > 0
            rows.append({
                "seed": r["seed"], "m": r["m"], "soup_ok": r["ok"],
                "right_of_512": int((got == want).sum()),
                "dead_six_right_of_28": int((got[six] == want[six]).sum()),
                "other_484_right": int((got[~six] == want[~six]).sum()),
                "agrees_with_life_on_dead_six": int((got[six] == life[six]).sum()),
                # decision-level oracle: is every decision a function of
                # (centre, count) alone, whatever the layout?
                "groups_with_mixed_decisions": int(sum(
                    len(set(got[(c == cc) & (n == nn)])) > 1
                    for cc in (0, 1) for nn in range(9))),
                "count_replacement": E.replace(r["weights"], {"crowding", "company"},
                                               "count", rule=HIGHLIFE),
            })
        perfect = sum(x["right_of_512"] == 512 for x in rows)
        print(f"{name:>24}: {perfect}/{len(rows)} exact on 512, dead-six cases right "
              f"(median of 28): {int(np.median([x['dead_six_right_of_28'] for x in rows]))}")
        out["arms"][name] = {"exact_on_512": perfect, "runs": len(rows), "detail": rows}
        if name == "from_scratch_m4":
            out["exact_weights"] = [r for r in rs if E.report(r["weights"], HIGHLIFE)["right_of_512"] == 512]
    save("phase1_highlife.json", {k: v for k, v in out.items() if k != "exact_weights"})
    save("highlife.json", out.get("exact_weights", []), folder=WEIGHTS)


# ---------------------------------------------------------------- forming

def forming():
    jobs = [{"m": 3, "seed": 900 + i, "steps": 20000, "checkpoint": 250} for i in range(12)]
    rs = run_all(jobs)
    out = []
    for r in rs:
        track = []
        for ck in r["history"]:
            p = [np.array(a) for a in ck["weights"]]
            rep = E.report(p)
            live = [u["layout_spread"] for u in rep["units"]
                    if u["live"] and u["layout_spread"] is not None]
            track.append({"step": ck["step"], "right_of_512": rep["right_of_512"],
                          "soup_err": round(ck["err"], 5),
                          "best_unit_spread": round(min(live), 5) if live else None,
                          "worst_unit_spread": round(max(live), 5) if live else None,
                          "logit_spread": rep["logit_layout_spread"]})
        first = next((t["step"] for t in track if t["right_of_512"] == 512), None)
        final = E.report(r["weights"])
        out.append({"seed": r["seed"], "soup_ok": r["ok"], "first_all_512": first,
                    "final_right_of_512": final["right_of_512"],
                    "final_units": final["units"], "final_roles": E.roles(r["weights"]),
                    "track": track, "weights": r["weights"]})
        print(f"seed {r['seed']}: first all 512 right at step {first}, final "
              f"{final['right_of_512']}/512, final unit spreads "
              f"{[u['layout_spread'] for u in final['units'] if u['live']]}")
    save("phase1_forming.json", {"checkpoint_every": 250,
                                 "runs": [{k: v for k, v in o.items() if k != "weights"} for o in out]})
    save("forming_final.json", [{"seed": o["seed"], "m": 3, "weights": o["weights"]} for o in out],
         folder=WEIGHTS)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["exhaustive", "highlife", "forming"]
    for part in parts:
        globals()[part]()
