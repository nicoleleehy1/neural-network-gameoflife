"""Route 2: is the neighbour count an explicit variable inside the network?

Takes the networks that converged in route 1 and, for each: reads its filters,
plots its bottleneck for all 18 inputs that matter, probes each layer linearly
for the neighbour count, and patches one case's bottleneck into another to show
the output follows.

    python experiments/route2_probe.py
"""
import numpy as np

from common import WEIGHTS, load, save

from life.analyze import patch_scan, report

# pairs that differ by one neighbour and sit across a boundary of the rule
PATCHES = [((0, 3), (0, 4)),   # born vs one neighbour too many
           ((0, 3), (0, 2)),   # born vs one too few
           ((1, 2), (1, 1)),   # survives vs one too few
           ((1, 3), (1, 4))]   # survives vs one too many

if __name__ == "__main__":
    nets = load("converged.json", folder=WEIGHTS)
    print(f"{len(nets)} converged networks to read")

    out = []
    for net in nets:
        p = [np.array(a) for a in net["weights"]]
        r = report(p)
        r["m"] = net["m"]
        r["seed"] = net["seed"]
        r["patches"] = patch_scan(p, PATCHES)
        out.append(r)

        counters = [k for k in r["kernels"]
                    if k["nb_spread"] is not None and k["nb_spread"] < 0.5]
        print(f"m={net['m']} seed={net['seed']}: {len(counters)}/{len(r['kernels'])} "
              f"filters are neighbour counters, "
              f"count probe r2 {r['probe_count']['bottleneck']['r2']:.3f} at the bottleneck, "
              f"filters that alone flip a boundary: "
              f"{sorted({u for pt in r['patches'] for u in pt['units_that_flip_it']})}")

    save("route2_probe.json", out)
