"""The network, its gradients and its training loop, in numpy.

Architecture L(1, m), following Springer & Kenyon (arXiv:2009.01398):

    3x3 conv, 2m filters, relu      (periodic padding)
    1x1 conv,  m filters, relu
    1x1 conv,  1 filter,  sigmoid

m = 1 is their minimal network: 25 weights. Backpropagation is written out by
hand so the whole thing runs on numpy alone, with no framework to install.
"""

import numpy as np

from .core import LIFE, nbhd, soups, step

# The activations the 2026 polynomial paper compares at minimal width.
ACTS = ("relu", "leaky_relu", "prelu", "square", "root_square", "silu",
        "celu", "sigmoid", "tanh", "poly2")


def init(m, rng, kind="unit", act="relu"):
    """A fresh network. kind="unit" is the paper's unit-normal initialisation."""
    if kind == "unit":
        s1 = s2 = s3 = 1.0
    else:  # "he"
        s1, s2, s3 = np.sqrt(2 / 9), np.sqrt(2 / (2 * m)), np.sqrt(2 / m)
    p = [rng.normal(0, s1, (9, 2 * m)), np.zeros(2 * m),
         rng.normal(0, s2, (2 * m, m)), np.zeros(m),
         rng.normal(0, s3, (m, 1)), np.zeros(1)]
    if act == "prelu":
        p += [np.full(2 * m, 0.25), np.full(m, 0.25)]
    elif act == "poly2":
        # per-layer coefficients of c0 + c1 x + c2 x^2, started at the identity
        p += [np.array([0.0, 1.0, 0.1]), np.array([0.0, 1.0, 0.1])]
    return p


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def _act(z, p, layer, act):
    """Returns (activation, its derivative at z)."""
    if act == "relu":
        return np.maximum(z, 0.0), (z > 0).astype(np.float64)
    if act == "leaky_relu":
        return np.where(z > 0, z, 0.01 * z), np.where(z > 0, 1.0, 0.01)
    if act == "prelu":                      # leaky, with a learnable slope
        a = p[6 + layer]
        return np.where(z > 0, z, a * z), np.where(z > 0, 1.0, a)
    if act == "square":
        return z * z, 2 * z
    if act == "root_square":                # signed square root
        r = np.sqrt(np.abs(z) + 1e-12)
        return np.sign(z) * r, 0.5 / r
    if act == "silu":
        s = sigmoid(z)
        return z * s, s * (1 + z * (1 - s))
    if act == "celu":                       # alpha = 1
        e = np.exp(np.clip(np.minimum(z, 0.0), -60, 0))
        return np.where(z > 0, z, e - 1), np.where(z > 0, 1.0, e)
    if act == "sigmoid":
        s = sigmoid(z)
        return s, s * (1 - s)
    if act == "tanh":
        t = np.tanh(z)
        return t, 1 - t * t
    if act == "poly2":                      # learnable c0 + c1 z + c2 z^2
        c = p[6 + layer]
        return c[0] + c[1] * z + c[2] * z * z, c[1] + 2 * c[2] * z
    raise ValueError(act)


def forward(p, b, act="relu"):
    """Board(s) in, per-cell probability of being alive next generation out."""
    W1, b1, W2, b2, W3, b3 = p[:6]
    X = nbhd(b)
    z1 = X @ W1 + b1
    h1, d1 = _act(z1, p, 0, act)
    z2 = h1 @ W2 + b2
    h2, d2 = _act(z2, p, 1, act)
    out = sigmoid(h2 @ W3 + b3)[..., 0]
    return out, (X, z1, h1, d1, z2, h2, d2)


def grads(p, cache, y, out, act="relu"):
    """Gradient of the mean binary cross-entropy, by hand."""
    W1, b1, W2, b2, W3, b3 = p[:6]
    X, z1, h1, d1, z2, h2, d2 = cache
    g = [None] * len(p)
    e = ((out - y) / y.size)[..., None]           # through the sigmoid and BCE
    g[4] = np.tensordot(h2, e, axes=([0, 1, 2], [0, 1, 2]))
    g[5] = e.sum((0, 1, 2))
    dh2 = e @ W3.T
    dz2 = dh2 * d2
    g[2] = np.tensordot(h1, dz2, axes=([0, 1, 2], [0, 1, 2]))
    g[3] = dz2.sum((0, 1, 2))
    dh1 = dz2 @ W2.T
    dz1 = dh1 * d1
    g[0] = np.tensordot(X, dz1, axes=([0, 1, 2], [0, 1, 2]))
    g[1] = dz1.sum((0, 1, 2))
    if act == "prelu":
        g[6] = (dh1 * np.where(z1 > 0, 0.0, z1)).sum((0, 1, 2))
        g[7] = (dh2 * np.where(z2 > 0, 0.0, z2)).sum((0, 1, 2))
    elif act == "poly2":
        g[6] = np.array([dh1.sum(), (dh1 * z1).sum(), (dh1 * z1 * z1).sum()])
        g[7] = np.array([dh2.sum(), (dh2 * z2).sum(), (dh2 * z2 * z2).sum()])
    return g


def train(m=1, seed=0, dens=None, steps=20000, batch=8, size=32, lr=1e-3,
          rule=LIFE, act="relu", init_kind="unit", freeze_first=None,
          trace=0, checkpoint=0):
    """Train one network on fresh random soups and report whether it is exact.

    freeze_first: a (W1, b1) pair to hold fixed, for the transfer experiment.
    checkpoint:   if set, record the state every this many steps (route 6).
    Returns a dict; "ok" is True only if it gets every cell of 50 unseen boards
    right.
    """
    rng = np.random.default_rng(seed)
    p = init(m, rng, init_kind, act)
    if freeze_first is not None:
        p[0], p[1] = np.array(freeze_first[0]), np.array(freeze_first[1])
    frozen = freeze_first is not None

    mo = [np.zeros_like(a) for a in p]
    vo = [np.zeros_like(a) for a in p]
    b1_, b2_, eps = 0.9, 0.999, 1e-8
    history = []

    for t in range(1, steps + 1):
        x = soups(batch, size, rng, dens)
        y = step(x, rule)
        out, cache = forward(p, x, act)
        g = grads(p, cache, y, out, act)
        for i in range(len(p)):
            if frozen and i in (0, 1):
                continue
            mo[i] = b1_ * mo[i] + (1 - b1_) * g[i]
            vo[i] = b2_ * vo[i] + (1 - b2_) * g[i] ** 2
            p[i] -= lr * (mo[i] / (1 - b1_ ** t)) / (np.sqrt(vo[i] / (1 - b2_ ** t)) + eps)
        if checkpoint and (t % checkpoint == 0 or t == 1):
            history.append({"step": t, "weights": [a.tolist() for a in p],
                            "err": validate(p, seed, dens, rule, act)})
        if trace and t % trace == 0:
            print(f"  m={m} seed={seed} step {t:>6} err {validate(p, seed, dens, rule, act):.5f}",
                  flush=True)

    err = validate(p, seed, dens, rule, act)
    res = {"m": m, "seed": seed, "dens": dens, "act": act, "steps": steps,
           "err": err, "ok": err == 0.0,
           "weights": [np.asarray(a).tolist() for a in p]}
    if checkpoint:
        res["history"] = history
    return res


def validate(p, seed=0, dens=None, rule=LIFE, act="relu", n=50, size=32):
    """Fraction of cells predicted wrong on boards the network never trained on."""
    rng = np.random.default_rng(99_000 + seed)
    x = soups(n, size, rng, dens)
    y = step(x, rule)
    out, _ = forward(p, x, act)
    return float(np.mean((out > 0.5) != (y > 0.5)))
