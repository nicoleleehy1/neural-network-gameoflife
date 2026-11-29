"""Stage 4, part 1: a small zoo of trained networks with known rules.

The weight-reading tasks need networks whose rule is not always Life, or
"which rule is this?" has only one answer. This trains the same architecture
at m = 2 (53 weights) on six birth/survival rules and keeps only the runs that
get every cell of fifty unseen boards right, so each kept network's rule is
known exactly.

    python experiments/stage4_zoo.py      # ~8 min on 4 cores
    python experiments/stage4_zoo.py 4    # the wider zoo for the hard round
"""
import sys

from common import WEIGHTS, run_all, save, strip_weights

M = int(sys.argv[1]) if len(sys.argv) > 1 else 2
SEEDS = 8
STEPS = 20000

# Six rules a two-filter network can represent. All are "one band" rules in
# n + w*c, like Life, so the zoo tests reading weights rather than capacity.
RULES = {
    "B3/S23": [[3], [2, 3]],             # life
    "B2/S": [[2], []],                   # seeds
    "B3/S012345678": [[3], [0, 1, 2, 3, 4, 5, 6, 7, 8]],  # life without death
    "B34/S34": [[3, 4], [3, 4]],
    "B3/S12345": [[3], [1, 2, 3, 4, 5]],  # maze
    "B23/S": [[2, 3], []],
}

if __name__ == "__main__":
    jobs = [{"m": M, "seed": 900 + 10 * k + s, "steps": STEPS, "rule": rule}
            for k, rule in enumerate(RULES.values()) for s in range(SEEDS)]
    rs = run_all(jobs)
    names = {str(r): n for n, r in RULES.items()}
    kept, summary = [], {}
    for job, r in zip(jobs, rs):
        name = names[str(job["rule"])]
        r["rule"] = name
        summary.setdefault(name, [0, 0])
        summary[name][1] += 1
        if r["ok"]:
            summary[name][0] += 1
            kept.append(r)
    for name, (ok, n) in summary.items():
        print(f"{name:>16}: {ok}/{n} perfect")
    tag = "" if M == 2 else f"_m{M}"
    save(f"zoo{tag}.json", kept, folder=WEIGHTS)
    save(f"stage4_zoo{tag}.json", {"m": M, "steps": STEPS, "rules": RULES,
                             "perfect": summary, "detail": strip_weights(rs)})
