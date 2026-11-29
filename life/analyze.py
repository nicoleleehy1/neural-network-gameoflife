"""Reading a trained network: what its filters became, what they are for, and
whether the neighbour count is explicitly present inside it.

Everything here takes the parameter list a `train` run returns.
"""

import numpy as np

from .core import CENTRE, LIFE, NAMED, named_board, nbhd, soups, step
from .model import forward, sigmoid, validate


def kernel_rows(p):
    """Per first-layer filter, scaled by the average size of its 8 neighbour
    weights. A filter that counts neighbours has nb_spread ~ 0: all eight
    neighbours matter equally and only the centre is treated differently."""
    W1, b1 = np.asarray(p[0]), np.asarray(p[1])
    rows = []
    for u in range(W1.shape[1]):
        w = W1[:, u]
        nb = np.delete(w, CENTRE)
        sc = np.abs(nb).mean() or 1.0
        mean = nb.mean()
        rows.append({
            "filter": u,
            "centre": round(float(w[CENTRE] / sc), 3),
            "nb_mean": round(float(mean / sc), 3),
            "nb_spread": round(float(nb.std() / abs(mean)) if mean else None, 3),
            "bias": round(float(b1[u] / sc), 3),
        })
    return rows


def ablate(p, which, rule=LIFE, act="relu", n=30, size=32, seed=7):
    """Zero one first-layer filter's outgoing weights; report the cell error."""
    q = [np.array(a) for a in p]
    q[2][which, :] = 0.0
    rng = np.random.default_rng(seed)
    x = soups(n, size, rng)
    y = step(x, rule)
    out, _ = forward(q, x, act)
    return float(np.mean((out > 0.5) != (y > 0.5)))


def error_split(p, rule=LIFE, act="relu", n=30, size=32, seed=7):
    """Mistakes split by the three kinds of cell: born, survived, stayed dead."""
    rng = np.random.default_rng(seed)
    x = soups(n, size, rng)
    y = step(x, rule)
    out, _ = forward(p, x, act)
    wrong = (out > 0.5) != (y > 0.5)
    kinds = {"born": (x == 0) & (y == 1), "survived": (x == 1) & (y == 1),
             "dead": y == 0}
    return {k: (round(float(wrong[sel].mean()), 5) if sel.any() else None)
            for k, sel in kinds.items()}


def generalisation(p, rule=LIFE, act="relu", gens=8, size=32):
    """Cell errors on named patterns the network never saw, over `gens` steps."""
    out = {}
    for name, cells in NAMED.items():
        b = named_board(cells, size)
        errs = 0
        for _ in range(gens):
            y = step(b, rule)
            o, _ = forward(p, b, act)
            errs += int(((o > 0.5) != (y > 0.5)).sum())
            b = y
        out[name] = errs
    return out


# ---------------------------------------------------------------- route 2
def _canonical(c, n, size=5):
    """A board whose centre cell has `n` live neighbours and centre value `c`."""
    b = np.zeros((1, size, size))
    b[0, 2, 2] = c
    spots = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2), (3, 3)]
    for r, col in spots[:n]:
        b[0, r, col] = 1.0
    return b


def bottleneck_curve(p, act="relu"):
    """The network's internal state for all 18 inputs that matter.

    Only (centre, neighbour count) decides the answer, so 2 x 9 = 18 cases cover
    the rule completely. For the minimal network the bottleneck is one number,
    and the whole learned rule is this curve plus a threshold.
    """
    W1, b1, W2, b2, W3, b3 = [np.asarray(a) for a in p[:6]]
    rows = []
    for c in (0, 1):
        for n in range(9):
            b = _canonical(c, n)
            out, (X, z1, h1, d1, z2, h2, d2) = forward(p, b, act)
            rows.append({
                "centre": c,
                "neighbours": n,
                "bottleneck": [round(float(v), 4) for v in h2[0, 2, 2]],
                "p_alive": round(float(out[0, 2, 2]), 4),
                "truth": int(step(b)[0, 2, 2]),
            })
    # the threshold on the bottleneck that the output layer implements
    rows_meta = {"W3": W3.ravel().tolist(), "b3": float(b3[0])}
    return rows, rows_meta


def patch_filter(p, unit, src, dst, act="relu"):
    """Which first-layer filter carries the difference between two cases?

    Runs case `dst`, overwrites one filter's activation with its value from case
    `src`, and finishes the forward pass. If the output flips, that filter alone
    carries the distinction. Cases are (centre, neighbours).

    Patching the bottleneck instead would prove nothing: the output is a
    function of the bottleneck by construction, so it always follows.
    """
    W2, b2, W3, b3 = [np.asarray(a) for a in p[2:6]]

    def layer1(case):
        _, (X, z1, h1, d1, z2, h2, d2) = forward(p, _canonical(*case), act)
        return h1[0, 2, 2].copy()

    h_src, h_dst = layer1(src), layer1(dst)
    out = lambda h: float(sigmoid(np.maximum(h @ W2 + b2, 0.0) @ W3 + b3)[0])
    before = out(h_dst)
    h = h_dst.copy()
    h[unit] = h_src[unit]
    after = out(h)
    return {"unit": unit, "src": src, "dst": dst,
            "before": round(before, 4), "after": round(after, 4),
            "flipped": (after > 0.5) != (before > 0.5)}


def patch_scan(p, pairs, act="relu"):
    """patch_filter over every filter and every pair of cases."""
    n_units = np.asarray(p[0]).shape[1]
    out = []
    for src, dst in pairs:
        hits = [patch_filter(p, u, src, dst, act) for u in range(n_units)]
        out.append({"src": list(src), "dst": list(dst),
                    "units_that_flip_it": [h["unit"] for h in hits if h["flipped"]],
                    "detail": hits})
    return out


def probe_count(p, act="relu", n=40, size=32, seed=11):
    """Linear probe for the neighbour count, layer by layer.

    Reports R^2 and the accuracy of the rounded prediction. The input layer is
    the trivial upper bound (the count is a sum of the 9 inputs), so what
    matters is how much survives each squeeze.
    """
    rng = np.random.default_rng(seed)
    x = soups(n, size, rng)
    X = nbhd(x)
    counts = (X.sum(-1) - x).ravel()
    _, (Xc, z1, h1, d1, z2, h2, d2) = forward(p, x, act)
    out = {}
    for name, h in (("input", X), ("layer1", h1), ("bottleneck", h2)):
        A = h.reshape(-1, h.shape[-1])
        A = np.concatenate([A, np.ones((A.shape[0], 1))], axis=1)
        coef, *_ = np.linalg.lstsq(A, counts, rcond=None)
        pred = A @ coef
        ss = ((counts - counts.mean()) ** 2).sum()
        out[name] = {
            "r2": round(float(1 - ((counts - pred) ** 2).sum() / ss), 4),
            "accuracy": round(float((np.round(pred) == counts).mean()), 4),
        }
    return out


# ---------------------------------------------------------------- route 3
def effective_rank(p, act="relu", n=40, size=32, seed=13):
    """Participation ratio of the singular values of the hidden activations.

    How many directions the network actually uses, which need not be its width.
    """
    rng = np.random.default_rng(seed)
    x = soups(n, size, rng)
    _, (X, z1, h1, d1, z2, h2, d2) = forward(p, x, act)
    out = {}
    for name, h in (("layer1", h1), ("bottleneck", h2)):
        A = h.reshape(-1, h.shape[-1])
        A = A - A.mean(0)
        s = np.linalg.svd(A, compute_uv=False)
        s2 = s ** 2
        out[name] = {
            "width": int(h.shape[-1]),
            "effective_rank": round(float(s2.sum() ** 2 / (s2 ** 2).sum()), 3),
            "dead_units": int((h.max((0, 1, 2)) == 0).sum()),
        }
    return out


def report(p, rule=LIFE, act="relu"):
    """Everything about one trained network, as plain data."""
    rows, meta = bottleneck_curve(p, act)
    return {
        "val_err": validate(p, rule=rule, act=act),
        "kernels": kernel_rows(p),
        "ablation": [round(ablate(p, u, rule, act), 4)
                     for u in range(np.asarray(p[0]).shape[1])],
        "error_split": error_split(p, rule, act),
        "named_patterns": generalisation(p, rule, act),
        "bottleneck": rows,
        "output_layer": meta,
        "probe_count": probe_count(p, act),
        "effective_rank": effective_rank(p, act),
    }
