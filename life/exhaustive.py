"""The exhaustive test: a one-step network on all 512 neighbourhoods.

A one-step network sees only a cell's 3x3 neighbourhood, so these 512 inputs
are everything it can ever be asked. Grouping them by (centre, neighbour
count) gives 18 groups of between 1 and 70 layouts each. Within a group the
rule's answer is the same, so a network that computes the count should give
the same activations for every layout in the group. A network that computes
some other weighted score can still make every decision right while its
activations move around inside a group; the spread inside the groups is what
tells the two apart.
"""

import itertools

import numpy as np

from .core import CENTRE, LIFE, step
from .model import _act, sigmoid


def neighbourhoods():
    """(512, 3, 3) boards, plus the centre value and neighbour count of each."""
    x = np.array(list(itertools.product((0.0, 1.0), repeat=9)))
    c = x[:, CENTRE].astype(int)
    n = (x.sum(1) - x[:, CENTRE]).astype(int)
    return x.reshape(-1, 3, 3), c, n


def truth(rule=LIFE):
    b, _, _ = neighbourhoods()
    return step(b, rule)[:, 1, 1].astype(bool)


def layers(p, act="relu", x=None):
    """Every intermediate value for the centre cell of all 512 neighbourhoods.

    On a 3x3 torus the centre cell's neighbourhood is the whole board, so this
    is exactly what the network computes for that input anywhere on a grid.
    `x` can be the (512, 9) inputs directly.
    """
    W1, b1, W2, b2, W3, b3 = [np.asarray(a, float) for a in p[:6]]
    if x is None:
        x = neighbourhoods()[0].reshape(-1, 9)
    z1 = x @ W1 + b1
    h1, _ = _act(z1, p, 0, act)
    z2 = h1 @ W2 + b2
    h2, _ = _act(z2, p, 1, act)
    logit = (h2 @ W3 + b3)[:, 0]
    return {"z1": z1, "h1": h1, "z2": z2, "h2": h2, "logit": logit,
            "p": sigmoid(logit)}


def head(p, h1, act="relu"):
    """The rest of the network from the first hidden layer: (512, 2m) -> logit."""
    W2, b2, W3, b3 = [np.asarray(a, float) for a in p[2:6]]
    h2, _ = _act(h1 @ W2 + b2, p, 1, act)
    return (h2 @ W3 + b3)[:, 0]


def group_spread(v, c, n):
    """How much a quantity moves across layouts that share (centre, count).

    Returns (worst within-group range, range of the group means). Their ratio
    is the layout spread: 0 for a pure function of the count, and about 1 or
    more when the layout matters as much as the count does.
    """
    within, means = [], []
    for cc in (0, 1):
        for nn in range(9):
            sel = (c == cc) & (n == nn)
            within.append(v[sel].max() - v[sel].min())
            means.append(v[sel].mean())
    return float(max(within)), float(max(means) - min(means))


def report(p, rule=LIFE, act="relu"):
    """Decisions and layout spread for one network, as plain data."""
    _, c, n = neighbourhoods()
    L = layers(p, act)
    want = truth(rule)
    got = L["logit"] > 0
    units = []
    for j in range(L["z1"].shape[1]):
        w, r = group_spread(L["z1"][:, j], c, n)
        live = bool(L["h1"][:, j].max() > 0)
        units.append({"unit": j, "live": live, "within": round(w, 5),
                      "between": round(r, 4),
                      "layout_spread": round(w / r, 5) if r > 0 else None})
    w, r = group_spread(L["logit"], c, n)
    groups = []
    for cc in (0, 1):
        for nn in range(9):
            sel = (c == cc) & (n == nn)
            groups.append({"centre": cc, "n": nn, "layouts": int(sel.sum()),
                           "want": bool(want[sel][0]),
                           "right": int((got[sel] == want[sel]).sum()),
                           "logit_min": round(float(L["logit"][sel].min()), 4),
                           "logit_max": round(float(L["logit"][sel].max()), 4)})
    return {"right_of_512": int((got == want).sum()),
            "units": units,
            "logit_layout_spread": round(w / r, 5) if r > 0 else None,
            "min_margin": round(float(np.abs(L["logit"]).min()), 4),
            "groups": groups}


# ---------------------------------------------------------------- replacement

def count_fit(z, c, n):
    """Least-squares fit of a pre-activation to alpha*n + beta*c + gamma: the
    best a pure function of (count, centre) that is linear can do."""
    A = np.stack([n, c, np.ones_like(n)], 1).astype(float)
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    return coef, A @ coef


def roles(p, act="relu"):
    """Which first-layer units are the "not overcrowded" check and which the
    "enough company" check. A unit whose input rises with the count fires when
    there are too many neighbours; one whose input falls fires when there are
    too few. Units that never switch on are dead and get no role."""
    _, c, n = neighbourhoods()
    L = layers(p, act)
    out = []
    for j in range(L["z1"].shape[1]):
        if L["h1"][:, j].max() <= 0:
            out.append("dead")
            continue
        (alpha, beta, _), _ = count_fit(L["z1"][:, j], c, n)
        out.append("crowding" if alpha > 0 else "company")
    return out


def textbook(c, n, role):
    """The proposed computation for one unit, up to a gain.

    crowding: relu(n - 3), on when a cell has four or more neighbours, which
              kills it whether it is alive or dead.
    company:  relu(3 - n - c), on when a dead cell has two or fewer
              neighbours or a live one has one or fewer.
    """
    if role == "crowding":
        return np.maximum(n - 3.0, 0.0)
    return np.maximum(3.0 - n - c, 0.0)


def replace(p, which, how="count", act="relu", rule=LIFE):
    """Swap the chosen first-layer units for the proposed computation, keep
    everything else frozen, and report what changes.

    which: set of roles to replace, e.g. {"crowding"}, {"company"} or both.
    how:   "count"    - each unit's input becomes its best linear fit in
                        (count, centre), so layout can no longer matter;
           "textbook" - each unit's activation becomes gain * textbook(),
                        the gain fitted by least squares, thresholds fixed.
    """
    _, c, n = neighbourhoods()
    L = layers(p, act)
    rl = roles(p, act)
    h1 = L["h1"].copy()
    for j, r in enumerate(rl):
        if r not in which:
            continue
        if how == "count":
            _, fit = count_fit(L["z1"][:, j], c, n)
            h1[:, j], _ = _act(fit, p, 0, act)
        else:
            t = textbook(c, n, r)
            g = float(t @ L["h1"][:, j] / (t @ t)) if t @ t > 0 else 0.0
            h1[:, j] = g * t
    logit = head(p, h1, act)
    want = truth(rule)
    before = L["logit"] > 0
    dl = logit - L["logit"]
    dp = sigmoid(logit) - L["p"]
    return {"replaced": sorted(which), "how": how,
            "units": [j for j, r in enumerate(rl) if r in which],
            "right_of_512": int(((logit > 0) == want).sum()),
            "decisions_changed": int(((logit > 0) != before).sum()),
            "max_abs_dlogit": round(float(np.abs(dl).max()), 4),
            "mean_abs_dlogit": round(float(np.abs(dl).mean()), 4),
            "max_abs_dp": round(float(np.abs(dp).max()), 5)}
