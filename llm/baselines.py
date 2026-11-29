"""Non-model baselines for the weight-reading tasks: a floor and a ceiling.

Task 1 gets two trained baselines on the weight vectors themselves, both
scored leave-one-out over the zoo. Nearest neighbour shows how much the rule
can be read off the overall shape of the weights; softmax regression shows
whether it is linearly present. Each network can be written with its two
first-layer units in either order, so the nearest-neighbour distance takes the
smaller of the two.

Tasks 2 and 3 get the naive answers a model could give without reading
anything, the most useful being "assume it is Conway's Life", which is what a
model that recognises the setting and stops looking would do.
"""

import numpy as np

from life.core import LIFE, step


def flat(p):
    return np.concatenate([np.ravel(a) for a in p[:6]])


def swapped(p):
    """The same network with its first-layer units listed in the other order."""
    W1, b1, W2, b2, W3, b3 = p[:6]
    perm = np.arange(W1.shape[1])[::-1]
    return [W1[:, perm], b1[perm], W2[perm], b2, W3, b3]


def nearest_neighbour(nets, labels):
    """Leave-one-out accuracy of 1-NN in weight space."""
    hits = 0
    for i, p in enumerate(nets):
        best, lab = np.inf, None
        for j, q in enumerate(nets):
            if i == j:
                continue
            d = min(np.linalg.norm(flat(p) - flat(q)),
                    np.linalg.norm(flat(swapped(p)) - flat(q)))
            if d < best:
                best, lab = d, labels[j]
        hits += lab == labels[i]
    return hits / len(nets)


def softmax_regression(nets, labels, steps=3000, lr=0.5, l2=1e-2):
    """Leave-one-out accuracy of multinomial logistic regression on the raw
    weights, with each network added in both unit orders."""
    classes = sorted(set(labels))
    X = np.array([flat(p) for p in nets])
    Xs = np.array([flat(swapped(p)) for p in nets])
    y = np.array([classes.index(l) for l in labels])
    hits = 0
    for i in range(len(nets)):
        keep = np.arange(len(nets)) != i
        A = np.concatenate([X[keep], Xs[keep]])
        t = np.concatenate([y[keep], y[keep]])
        mu, sd = A.mean(0), A.std(0) + 1e-9
        A = (A - mu) / sd
        W = np.zeros((A.shape[1], len(classes)))
        b = np.zeros(len(classes))
        Y = np.eye(len(classes))[t]
        for _ in range(steps):
            z = A @ W + b
            z -= z.max(1, keepdims=True)
            P = np.exp(z)
            P /= P.sum(1, keepdims=True)
            W -= lr * (A.T @ (P - Y) / len(A) + l2 * W)
            b -= lr * (P - Y).mean(0)
        pred = int(np.argmax(((X[i] - mu) / sd) @ W + b))
        hits += pred == y[i]
    return hits / len(nets)


def board_baselines(items):
    """Per-cell accuracy of three answers that read nothing."""
    out = {"all dead": [], "copy the board": [], "assume life": []}
    for it in items:
        b, a = np.array(it["board"]), np.array(it["answer"])
        out["all dead"].append(float((a == 0).mean()))
        out["copy the board"].append(float((a == b).mean()))
        out["assume life"].append(float((a == step(b, LIFE)).mean()))
    return {k: float(np.mean(v)) for k, v in out.items()}


def fate_baselines(items):
    ans = [it["answer"] for it in items]
    common = max(set(ans), key=ans.count)
    return {"always '" + common + "'": float(np.mean([a == common for a in ans])),
            "assume life": float(np.mean([it["life_answer"] == it["answer"] for it in items])),
            "chance": 0.25}
