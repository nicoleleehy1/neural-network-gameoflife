"""A small convolutional classifier over whole boards, for route 4.

The next-state network predicts one cell from its neighbourhood. This one has
to say something about the board as a whole — will it still be changing in
sixty generations — so it needs depth and a pooling step. Two 3x3 layers, mean
pooling, one output. Backpropagation by hand again.
"""

import numpy as np

from .core import OFF
from .model import sigmoid


def nbhd_c(h):
    """(N,H,W,C) -> (N,H,W,9C): the 3x3 neighbourhood of a multi-channel map."""
    return np.concatenate([np.roll(np.roll(h, i, -3), j, -2) for i, j in OFF],
                          axis=-1)


def init(k=8, rng=None):
    rng = rng or np.random.default_rng(0)
    return [rng.normal(0, np.sqrt(2 / 9), (9, k)), np.zeros(k),
            rng.normal(0, np.sqrt(2 / (9 * k)), (9 * k, k)), np.zeros(k),
            rng.normal(0, np.sqrt(2 / k), (k, 1)), np.zeros(1)]


def forward(p, x):
    """x: (N,H,W) boards -> (N,) probability of the positive class."""
    W1, b1, W2, b2, W3, b3 = p
    X = np.stack([np.roll(np.roll(x, i, -2), j, -1) for i, j in OFF], axis=-1)
    h1 = np.maximum(X @ W1 + b1, 0.0)
    H = nbhd_c(h1)
    h2 = np.maximum(H @ W2 + b2, 0.0)
    pooled = h2.mean((1, 2))
    out = sigmoid(pooled @ W3 + b3)[:, 0]
    return out, (X, h1, H, h2, pooled)


def grads(p, cache, y, out):
    W1, b1, W2, b2, W3, b3 = p
    X, h1, H, h2, pooled = cache
    n, h, w, k = h2.shape
    d = ((out - y) / len(y))[:, None]
    gW3 = pooled.T @ d
    gb3 = d.sum(0)
    dpool = d @ W3.T                                  # (N,k)
    dh2 = np.broadcast_to(dpool[:, None, None, :], h2.shape) / (h * w)
    dz2 = dh2 * (h2 > 0)
    gW2 = np.tensordot(H, dz2, axes=([0, 1, 2], [0, 1, 2]))
    gb2 = dz2.sum((0, 1, 2))
    dH = dz2 @ W2.T                                   # (N,H,W,9k)
    dh1 = np.zeros_like(h1)
    for o, (i, j) in enumerate(OFF):
        dh1 += np.roll(np.roll(dH[..., o * k:(o + 1) * k], -i, -3), -j, -2)
    dz1 = dh1 * (h1 > 0)
    gW1 = np.tensordot(X, dz1, axes=([0, 1, 2], [0, 1, 2]))
    gb1 = dz1.sum((0, 1, 2))
    return [gW1, gb1, gW2, gb2, gW3, gb3]


def train(x, y, k=8, seed=0, epochs=60, batch=64, lr=3e-3):
    rng = np.random.default_rng(seed)
    p = init(k, rng)
    mo = [np.zeros_like(a) for a in p]
    vo = [np.zeros_like(a) for a in p]
    b1_, b2_, eps, t = 0.9, 0.999, 1e-8, 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for s in range(0, len(x), batch):
            idx = order[s:s + batch]
            out, cache = forward(p, x[idx])
            g = grads(p, cache, y[idx], out)
            t += 1
            for i in range(6):
                mo[i] = b1_ * mo[i] + (1 - b1_) * g[i]
                vo[i] = b2_ * vo[i] + (1 - b2_) * g[i] ** 2
                p[i] -= lr * (mo[i] / (1 - b1_ ** t)) / (np.sqrt(vo[i] / (1 - b2_ ** t)) + eps)
    return p


def accuracy(p, x, y):
    out, _ = forward(p, x)
    return float(((out > 0.5) == (y > 0.5)).mean())


def occlusion(p, board, patch=3):
    """How much each region matters: blank a patch and see the prediction move.

    Returns a map the size of the board. Positive means blanking that patch
    lowered the predicted probability, so the patch was evidence for the
    positive class.
    """
    base, _ = forward(p, board[None])
    base = float(base[0])
    h, w = board.shape
    out = np.zeros((h, w))
    half = patch // 2
    boards, spots = [], []
    for r in range(h):
        for c in range(w):
            b = board.copy()
            rs = [(r + d) % h for d in range(-half, half + 1)]
            cs = [(c + d) % w for d in range(-half, half + 1)]
            b[np.ix_(rs, cs)] = 0.0
            boards.append(b)
            spots.append((r, c))
    probs, _ = forward(p, np.stack(boards))
    for (r, c), q in zip(spots, probs):
        out[r, c] = base - float(q)
    return out, base
