"""A non-neural control for the fate experiment.

Route 4 asks whether a starting board's eventual behaviour is visible in the
starting state. If the convolutional classifier scores at chance there, that
alone does not say the question is unanswerable: the network might simply be
the wrong size, or badly trained. So every arm of that experiment is also run
through logistic regression on nineteen hand-chosen summary statistics, which
is what someone would try first by hand.

The features are the live density, and the fraction of cells in each of the
eighteen (state, neighbour count) classes -- that is, the exact input to the
Life rule, counted over the whole board. If the answer were a function of how
many cells are about to be born or to die, this would find it.
"""

import numpy as np

from .core import nbhd

N_FEATURES = 19


def features(x):
    """(N,H,W) boards -> (N,19) summary statistics."""
    n = nbhd(x).sum(-1) - x                 # live neighbours, centre removed
    flat = lambda a: a.reshape(len(x), -1).mean(1)
    f = [flat(x)]
    for c in range(9):
        f.append(flat((n == c) & (x == 1)))
        f.append(flat((n == c) & (x == 0)))
    return np.stack(f, 1)


def fit(x, y, steps=4000, lr=1.0):
    """Logistic regression by full-batch gradient descent.

    Returns (weights, bias, mean, scale); the normalisation is carried along so
    `predict` sees the same scaling the fit did.
    """
    A = features(x)
    mu, sd = A.mean(0), A.std(0) + 1e-9
    A = (A - mu) / sd
    w, b = np.zeros(A.shape[1]), 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ w + b, -60, 60)))
        g = (p - y) / len(A)
        w -= lr * (A.T @ g)
        b -= lr * g.sum()
    return w, b, mu, sd


def predict(model, x):
    w, b, mu, sd = model
    A = (features(x) - mu) / sd
    return 1.0 / (1.0 + np.exp(-np.clip(A @ w + b, -60, 60)))


def accuracy(model, x, y):
    return float(((predict(model, x) > 0.5) == (y > 0.5)).mean())
