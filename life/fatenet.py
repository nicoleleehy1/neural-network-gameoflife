"""A deeper board scorer for the matched-pair fate benchmark, in numpy.

L layers of 3x3 convolution (wrapping, relu), then two heads:

  score head   mean-pool the last layer, one linear unit: a number that should
               be larger for the board that stays active longer.
  future head  a 1x1 convolution from the last layer to K channels, each
               predicting the board K steps ahead, cell by cell (sigmoid).

The direct predictor trains only the score head. The intermediate predictor
trains both, so its layers are pushed to represent how the board evolves.
At test time both see only the starting board and only the score is used.

Training is on pairs: a logistic loss on the difference of the two scores,
plus a small regression of each board's score on log(1 + activity) so the
scale stays anchored. Backpropagation by hand, as everywhere else here.
"""

import numpy as np

from .core import OFF, step
from .model import sigmoid


def nbhd_c(h):
    return np.concatenate([np.roll(np.roll(h, i, -3), j, -2) for i, j in OFF], axis=-1)


def unroll(dH, k):
    """Backward of nbhd_c: (N,H,W,9k) -> (N,H,W,k)."""
    d = np.zeros(dH.shape[:-1] + (k,))
    for o, (i, j) in enumerate(OFF):
        d += np.roll(np.roll(dH[..., o * k:(o + 1) * k], -i, -3), -j, -2)
    return d


def init(layers=6, k=16, horizons=(1, 2, 4), seed=0):
    rng = np.random.default_rng(seed)
    p = {"W": [], "b": []}
    cin = 1
    for _ in range(layers):
        p["W"].append(rng.normal(0, np.sqrt(2 / (9 * cin)), (9 * cin, k)))
        p["b"].append(np.zeros(k))
        cin = k
    p["Ws"] = rng.normal(0, np.sqrt(1 / k), (k,))
    p["bs"] = np.zeros(1)
    p["Wf"] = rng.normal(0, np.sqrt(1 / k), (k, len(horizons)))
    p["bf"] = np.zeros(len(horizons))
    p["horizons"] = tuple(horizons)
    return p


def forward(p, x, keep=False, patch=None):
    """x: (N,H,W) boards. Returns the scores (N,), the future-board logits
    (N,H,W,K) and the cache. `patch` = (layer, fn) lets fn rewrite one layer's
    activations in place, for the intervention test."""
    h = x[..., None]
    cache = []
    for li, (W, b) in enumerate(zip(p["W"], p["b"])):
        H = nbhd_c(h)
        z = H @ W + b
        h = np.maximum(z, 0.0)
        if patch is not None and patch[0] == li:
            h = patch[1](h)
        cache.append((H, h))
    pooled = h.mean((1, 2))
    score = pooled @ p["Ws"] + p["bs"][0]
    fut = h @ p["Wf"] + p["bf"]
    return score, fut, (cache, pooled, h)


def futures(x, horizons):
    """The boards `horizons` steps ahead, stacked as channels."""
    out, cur, t = [], x.copy(), 0
    for hz in sorted(horizons):
        while t < hz:
            cur = step(cur)
            t += 1
        out.append(cur.copy())
    return np.stack(out, -1)


def loss_and_grads(p, xa, xb, ya, la, lb, fa, fb, w_future, w_reg=0.1):
    """xa, xb: the two boards of each pair; ya: 1 if A is longer; la, lb:
    log(1 + activity); fa, fb: future boards (or None)."""
    x = np.concatenate([xa, xb])
    n = len(xa)
    score, fut, (cache, pooled, hlast) = forward(p, x)
    d = score[:n] - score[n:]
    q = sigmoid(d)
    lab = np.concatenate([la, lb])
    loss = float(np.mean(np.logaddexp(0, -np.where(ya > 0, d, -d))))
    loss += w_reg * float(np.mean((score - lab) ** 2))
    dd = (q - ya) / n
    ds = np.concatenate([dd, -dd]) + w_reg * 2 * (score - lab) / len(score)
    g = {"Ws": pooled.T @ ds, "bs": np.array([ds.sum()])}
    N, H, W_, k = hlast.shape
    dh = (ds[:, None] * p["Ws"][None])[:, None, None, :] / (H * W_) * np.ones_like(hlast)
    if w_future > 0:
        tgt = np.concatenate([fa, fb])
        pf = sigmoid(fut)
        loss += w_future * float(np.mean(np.logaddexp(0, fut) - tgt * fut))
        dfut = w_future * (pf - tgt) / pf.size
        g["Wf"] = np.tensordot(hlast, dfut, axes=([0, 1, 2], [0, 1, 2]))
        g["bf"] = dfut.sum((0, 1, 2))
        dh = dh + dfut @ p["Wf"].T
    else:
        g["Wf"], g["bf"] = np.zeros_like(p["Wf"]), np.zeros_like(p["bf"])
    gW, gb = [None] * len(p["W"]), [None] * len(p["W"])
    for li in range(len(p["W"]) - 1, -1, -1):
        H, h = cache[li]
        dz = dh * (h > 0)
        gW[li] = np.tensordot(H, dz, axes=([0, 1, 2], [0, 1, 2]))
        gb[li] = dz.sum((0, 1, 2))
        if li > 0:
            dh = unroll(dz @ p["W"][li].T, p["W"][li - 1].shape[1])
    g["W"], g["b"] = gW, gb
    return loss, g


def train(pairs, boards, act, w_future=0.0, layers=6, k=16, horizons=(1, 2, 4),
          epochs=20, batch=32, lr=2e-3, seed=0, log=None):
    """pairs: (P,2) indices into boards with label column; act: activities
    (-1 = unresolved, scored as CAP)."""
    from .pairs import CAP
    rng = np.random.default_rng(seed)
    p = init(layers, k, horizons, seed)
    lab = np.log1p(np.where(act < 0, CAP, act)).astype(float)
    fut = futures(boards, horizons) if w_future > 0 else None
    keys = [("W", i) for i in range(layers)] + [("b", i) for i in range(layers)] + \
        [("Ws", None), ("bs", None), ("Wf", None), ("bf", None)]
    get = lambda d, kk: d[kk[0]][kk[1]] if kk[1] is not None else d[kk[0]]
    mo = {kk: np.zeros_like(get(p, kk)) for kk in keys}
    vo = {kk: np.zeros_like(get(p, kk)) for kk in keys}
    t = 0
    for ep in range(epochs):
        order = rng.permutation(len(pairs))
        tot = 0.0
        for s in range(0, len(order), batch):
            pr = pairs[order[s:s + batch]]
            a, b, y = pr[:, 0], pr[:, 1], pr[:, 2].astype(float)
            flip = rng.random(len(a)) < 0.5          # random order inside a pair
            a, b, y = np.where(flip, b, a), np.where(flip, a, b), np.where(flip, 1 - y, y)
            loss, g = loss_and_grads(p, boards[a], boards[b], y, lab[a], lab[b],
                                     None if fut is None else fut[a],
                                     None if fut is None else fut[b], w_future)
            tot += loss * len(a)
            t += 1
            for kk in keys:
                gg = get(g, kk)
                mo[kk] = 0.9 * mo[kk] + 0.1 * gg
                vo[kk] = 0.999 * vo[kk] + 0.001 * gg ** 2
                upd = lr * (mo[kk] / (1 - 0.9 ** t)) / (np.sqrt(vo[kk] / (1 - 0.999 ** t)) + 1e-8)
                if kk[1] is None:
                    p[kk[0]] = p[kk[0]] - upd
                else:
                    p[kk[0]][kk[1]] = p[kk[0]][kk[1]] - upd
        if log:
            log(ep, tot / len(pairs), p)
    return p


def scores(p, boards, chunk=512):
    return np.concatenate([forward(p, boards[s:s + chunk])[0] for s in range(0, len(boards), chunk)])
