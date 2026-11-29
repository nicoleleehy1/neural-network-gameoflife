"""The four weight-reading tasks: the items, their prompts and their answers.

Every answer is computed here, from the network or the rule, never written by
hand. Each task that can have one also gets an English-rule control: the same
question with the rule stated in words instead of the weights. A model that
fails both cannot do the task at all; only a model that passes the control and
fails from weights is failing to read weights.

Weights are shown to three decimals. A network only enters a task if, rounded
like that, it still implements its rule on all 512 neighbourhoods, so the
model is never shown a network whose printed weights disagree with the answer.
"""

import itertools
import random

import numpy as np

from life.core import LIFE, nbhd, step
from life.model import forward

ROWS = "ABCDEF"
GENS = 20

# ---------------------------------------------------------------- the network

ARCH = """\
The network takes a grid of cells, each 0 (dead) or 1 (alive). The grid wraps
around at the edges (a torus). For every cell it computes, using only that
cell's 3x3 neighbourhood:

  x  = the 9 neighbourhood values, in this order:
       x0 x1 x2      (row above:  up-left, up, up-right)
       x3 x4 x5      (same row:   left, the cell itself, right)
       x6 x7 x8      (row below:  down-left, down, down-right)
  h  = relu(x @ W1 + b1)        W1 is 9 x {k1}, b1 has {k1} entries
  g  = relu(h @ W2 + b2)        W2 is {k1} x {k2}, b2 has {k2} entries
  y  = sigmoid(g @ W3 + b3)     W3 is {k2} x 1

The cell is alive in the next generation exactly when y > 0.5. Every cell is
updated at the same time. relu(z) = max(z, 0).

The trained weights, rounded to three decimals:
{weights}"""


def rounded(p, d=3):
    return [np.round(np.asarray(a, dtype=float), d) for a in p[:6]]


def all_neighbourhoods():
    """The 512 possible 3x3 neighbourhoods, each as a 3x3 board."""
    return np.array(list(itertools.product((0.0, 1.0), repeat=9))).reshape(-1, 3, 3)


def implements(p, rule):
    """True if the network gets the centre cell of all 512 neighbourhoods right."""
    b = all_neighbourhoods()
    out, _ = forward(p, b)
    return bool(np.array_equal(out[:, 1, 1] > 0.5, step(b, rule)[:, 1, 1] > 0.5))


def weights_text(p):
    def mat(a):
        a = np.atleast_2d(a)
        return "\n".join("    [" + ", ".join(f"{v:7.3f}" for v in row) + "]" for row in a)
    W1, b1, W2, b2, W3, b3 = p
    return (f"  W1 =\n{mat(W1)}\n  b1 = {mat(b1).strip()}\n"
            f"  W2 =\n{mat(W2)}\n  b2 = {mat(b2).strip()}\n"
            f"  W3 =\n{mat(W3)}\n  b3 = {mat(b3).strip()}")


def describe_net(p):
    W1, _, W2 = p[0], p[1], p[2]
    return ARCH.format(k1=W1.shape[1], k2=W2.shape[1], weights=weights_text(p))


def rule_name(rule):
    born, surv = rule
    return "B" + "".join(map(str, born)) + "/S" + "".join(map(str, surv))


def describe_rule(rule):
    born, surv = rule
    lst = lambda xs: ", ".join(map(str, xs)) if xs else "no number (a live cell always dies)"
    return (f"""\
The grid is a grid of cells, each 0 (dead) or 1 (alive). The grid wraps
around at the edges (a torus). Every cell has 8 neighbours. Every cell is
updated at the same time, by this rule ({rule_name(rule)}):

  - a dead cell becomes alive if its number of live neighbours is one of: {lst(born) if born else 'no number (nothing is ever born)'}
  - a live cell stays alive if its number of live neighbours is one of: {lst(surv)}
  - every other cell is dead in the next generation.""")


# ---------------------------------------------------------------- boards

def board_text(b):
    return "\n".join("".join("#" if v else "." for v in row) for row in b)


def parse_board(text, h, w):
    """The last h consecutive lines of exactly w '.'/'#' characters."""
    lines = [ln.strip().strip("`").replace(" ", "") for ln in text.splitlines()]
    good = [ln if (len(ln) == w and set(ln) <= set(".#")) else None for ln in lines]
    run = []
    for ln in good:
        run = run + [ln] if ln else []
        if len(run) >= h:
            last = run[-h:]
    try:
        return np.array([[c == "#" for c in ln] for ln in last], dtype=float)
    except NameError:
        return None


def parse_choice(text, letters):
    """The letter after the last 'ANSWER:'."""
    up = text.upper()
    i = up.rfind("ANSWER:")
    if i < 0:
        return None
    for ch in up[i + 7:]:
        if ch in letters:
            return ch
        if ch.isalnum():
            return None
    return None


# ---------------------------------------------------------------- task 1

T1 = """\
Below is a small neural network that was trained to run one step of a cellular
automaton (a "Life-like" rule: a cell's next state depends only on whether it
is alive and how many of its 8 neighbours are alive). Your job is to work out
which rule it was trained on, from the weights alone.

{net}

Rules are written Bxx/Syy: a dead cell is born if its live-neighbour count is
one of the B digits, and a live cell survives if its count is one of the S
digits. Which of these rules does this network implement exactly?

{options}

Show your reasoning, then end with a line of the form ANSWER: <letter>."""


def task1_items(zoo, rules, per_rule=2, seed=0):
    rng = random.Random(seed)
    names = list(rules)
    items = []
    for name in names:
        nets = [n for n in zoo if n["rule"] == name][:per_rule]
        for n in nets:
            order = names[:]
            rng.shuffle(order)
            opts = "\n".join(f"  {ROWS[i]}. {o}" for i, o in enumerate(order))
            p = rounded(n["weights"])
            items.append({"task": 1, "id": f"t1-{name}-{n['seed']}", "rule": name,
                          "net_seed": n["seed"], "answer": ROWS[order.index(name)],
                          "options": order,
                          "prompt": T1.format(net=describe_net(p), options=opts)})
    return items


# ---------------------------------------------------------------- task 2

T2_NET = """\
Below is a small neural network that runs one step of a cellular automaton on
a grid.

{net}

Here is an 8 x 8 grid ('#' alive, '.' dead). Remember it wraps around.

{board}

Give the grid one generation later, as computed by this network. Work it out
however you like, then end with the 8 lines of the answer grid, in the same
'#'/'.' format, and nothing after them."""

T2_RULE = """\
Below is a cellular automaton rule.

{rule}

Here is an 8 x 8 grid ('#' alive, '.' dead). Remember it wraps around.

{board}

Give the grid one generation later under this rule. Work it out however you
like, then end with the 8 lines of the answer grid, in the same '#'/'.' format,
and nothing after them."""


def task2_items(nets, n_boards=1, size=8, dens=0.4, seed=0):
    """nets: list of (rule, params). One or more random boards per network."""
    rng = np.random.default_rng(seed)
    items = []
    for k, (rule, p, tag) in enumerate(nets):
        for j in range(n_boards):
            b = (rng.random((size, size)) < dens).astype(float)
            truth = step(b, rule)
            assert np.array_equal(forward(p, b)[0] > 0.5, truth > 0.5)
            base = {"task": 2, "rule": rule_name(rule), "net": tag,
                    "board": b.tolist(), "answer": truth.tolist()}
            items.append({**base, "id": f"t2-{tag}-{j}-weights", "condition": "weights",
                          "prompt": T2_NET.format(net=describe_net(p), board=board_text(b))})
            items.append({**base, "id": f"t2-{tag}-{j}-rule", "condition": "english",
                          "prompt": T2_RULE.format(rule=describe_rule(rule), board=board_text(b))})
    return items


# ---------------------------------------------------------------- task 3

FATES = {"A": "gone: every cell is dead",
         "B": "still here: the grid is exactly the same as at the start",
         "C": "moved: the same shape, shifted to a different position",
         "D": "something else"}

PATTERNS = {
    "block": [(0, 0), (0, 1), (1, 0), (1, 1)],
    "blinker": [(0, 0), (0, 1), (0, 2)],
    "glider": [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)],
    "beehive": [(0, 1), (0, 2), (1, 0), (1, 3), (2, 1), (2, 2)],
    "r-pentomino": [(0, 1), (0, 2), (1, 0), (1, 1), (2, 1)],
    "pair": [(0, 0), (0, 1)],
    "diagonal": [(0, 0), (1, 1), (2, 2)],
    "tee": [(0, 0), (0, 1), (0, 2), (1, 1)],
}

T3_HEAD = """\
Here is a starting grid of 16 x 16 cells ('#' alive, '.' dead). It wraps
around at the edges.

{board}

Run it forward {gens} generations. Which of these describes generation {gens}?

""" + "\n".join(f"  {k}. {v}" for k, v in FATES.items()) + """

Show your reasoning, then end with a line of the form ANSWER: <letter>."""

T3_NET = "Below is a small neural network that runs one step of a cellular automaton.\n\n{net}\n\n" + T3_HEAD
T3_RULE = "Below is a cellular automaton rule.\n\n{rule}\n\n" + T3_HEAD


def fate(b, rule, gens=GENS):
    x = b.copy()
    for _ in range(gens):
        x = step(x, rule)
    if not x.any():
        return "A"
    if np.array_equal(x, b):
        return "B"
    for di in range(b.shape[0]):
        for dj in range(b.shape[1]):
            if np.array_equal(np.roll(np.roll(b, di, 0), dj, 1), x):
                return "C"
    return "D"


def place(cells, size=16):
    b = np.zeros((size, size))
    for r, c in cells:
        b[r + 6, c + 6] = 1.0
    return b


def task3_items(nets, patterns=PATTERNS):
    items = []
    for rule, p, tag in nets:
        for name, cells in patterns.items():
            b = place(cells)
            ans = fate(b, rule)
            # the network itself has to agree, generation by generation
            x = b.copy()
            for _ in range(GENS):
                y = step(x, rule)
                assert np.array_equal(forward(p, x)[0] > 0.5, y > 0.5)
                x = y
            base = {"task": 3, "rule": rule_name(rule), "net": tag, "pattern": name,
                    "answer": ans, "life_answer": fate(b, LIFE)}
            items.append({**base, "id": f"t3-{tag}-{name}-weights", "condition": "weights",
                          "prompt": T3_NET.format(net=describe_net(p), board=board_text(b), gens=GENS)})
            items.append({**base, "id": f"t3-{tag}-{name}-rule", "condition": "english",
                          "prompt": T3_RULE.format(rule=describe_rule(rule), board=board_text(b), gens=GENS)})
    return items


# ---------------------------------------------------------------- task 4

T4 = """\
Below is a small neural network that was trained to run one step of a cellular
automaton. Your job is to explain its first layer.

{net}

Write n for the number of live cells among the 8 neighbours (x0..x3, x5..x8)
and c for the cell itself (x4). For each column j of W1 (each first-layer
unit, h_j), answer three questions:

  equal:  are the 8 neighbour weights equal to each other, to within 0.05?
          (true / false)
  centre: is the centre weight about zero (within 0.05 of 0), about the
          same as a neighbour weight (within 0.05), or something else?
          ("zero" / "same" / "other")
  active: for c = 0 and for c = 1, list every n from 0 to 8 at which the
          unit's pre-activation x @ W1[:, j] + b1[j] is greater than zero,
          assuming all neighbour cells count equally. (If the neighbour
          weights are not equal, answer for the case where the live
          neighbours are x0, x1, x2, ... in that order.)

Then, in one or two sentences, say what the whole network computes.

End with a JSON object on its own, in a ```json block, like this:
{{"units": [{{"equal": true, "centre": "zero", "active_c0": [4,5,6,7,8], "active_c1": [4,5,6,7,8]}}, ...],
 "summary": "..."}}"""

NB_ORDER = [0, 1, 2, 3, 5, 6, 7, 8]


def unit_truth(p, j):
    W1, b1 = p[0], p[1]
    w = W1[:, j]
    nb = w[NB_ORDER]
    equal = bool(nb.max() - nb.min() <= 0.05)
    if abs(w[4]) <= 0.05:
        centre = "zero"
    elif np.all(np.abs(nb - w[4]) <= 0.05):
        centre = "same"
    else:
        centre = "other"
    act = {}
    for c in (0, 1):
        act[c] = [n for n in range(9)
                  if w[NB_ORDER[:n]].sum() + c * w[4] + b1[j] > 0]
    return {"equal": equal, "centre": centre, "active_c0": act[0], "active_c1": act[1]}


def task4_items(nets):
    items = []
    for rule, p, tag in nets:
        truth = [unit_truth(p, j) for j in range(p[0].shape[1])]
        items.append({"task": 4, "id": f"t4-{tag}", "rule": rule_name(rule), "net": tag,
                      "answer": truth, "condition": "weights",
                      "prompt": T4.format(net=describe_net(p))})
    return items


# ---------------------------------------------------------------- task 5

T5 = """\
Write the weights of a small neural network, by hand, so that it runs one step
of a cellular automaton exactly. No training: you choose every number.

The architecture:

  x  = a cell's 9 neighbourhood values (0 or 1), in this order:
       x0 x1 x2      (row above:  up-left, up, up-right)
       x3 x4 x5      (same row:   left, the cell itself, right)
       x6 x7 x8      (row below:  down-left, down, down-right)
  h  = relu(x @ W1 + b1)        W1 is 9 x {k1}, b1 has {k1} entries
  g  = relu(h @ W2 + b2)        W2 is {k1} x {k2}, b2 has {k2} entries
  y  = sigmoid(g @ W3 + b3)     W3 is {k2} x 1, b3 has 1 entry

The cell is alive next generation exactly when y > 0.5.

{rule}

It has to be right for every one of the 512 possible neighbourhoods. Explain
your construction, then end with the weights as a JSON object on its own, in a
```json block, with nested lists of numbers:
{{"W1": [[...9 rows of {k1}...]], "b1": [...], "W2": [[...{k1} rows of {k2}...]], "b2": [...],
 "W3": [[...{k2} rows of 1...]], "b3": [...]}}"""


def task5_items(specs):
    """specs: list of (rule, m). The minimal network for Life is m = 1."""
    items = []
    for rule, m in specs:
        items.append({"task": 5, "id": f"t5-{rule_name(rule).replace('/', '')}-m{m}",
                      "rule": rule_name(rule), "m": m, "answer": None,
                      "condition": "english",
                      "prompt": T5.format(k1=2 * m, k2=m, rule=describe_rule(rule))})
    return items


def check_written(text, rule, m):
    """Fraction of the 512 neighbourhoods a written network gets right."""
    import json
    try:
        blob = text[text.rindex("```json") + 7:]
        d = json.loads(blob[:blob.index("```")])
        p = [np.array(d[k], dtype=float) for k in ("W1", "b1", "W2", "b2", "W3", "b3")]
        p[1], p[3], p[5] = p[1].ravel(), p[3].ravel(), p[5].ravel()
        p[4] = p[4].reshape(-1, 1)
        assert p[0].shape == (9, 2 * m) and p[2].shape == (2 * m, m) and p[4].shape == (m, 1)
    except (ValueError, KeyError, TypeError, AssertionError):
        return None
    b = all_neighbourhoods()
    out, _ = forward(p, b)
    return float(np.mean((out[:, 1, 1] > 0.5) == (step(b, rule)[:, 1, 1] > 0.5)))


# ---------------------------------------------------------------- the hard round

def disguise(p, seed=0, lo=0.2, hi=5.0):
    """The same function with different-looking weights.

    relu(a z) = a relu(z) for a > 0, so scaling a unit's incoming weights and
    bias by a and its outgoing weights by 1/a changes nothing it computes. Do
    that to every hidden unit with a random a, and shuffle the order of the
    units in both hidden layers. A model that recognises the textbook shapes
    (all eight neighbour weights near -1.16, say) has nothing to recognise;
    one that actually works through the arithmetic loses nothing.
    """
    rng = np.random.default_rng(seed)
    W1, b1, W2, b2, W3, b3 = [np.array(a, dtype=float) for a in p[:6]]
    a = np.exp(rng.uniform(np.log(lo), np.log(hi), W1.shape[1]))
    c = np.exp(rng.uniform(np.log(lo), np.log(hi), W2.shape[1]))
    W1, b1, W2 = W1 * a, b1 * a, W2 / a[:, None]
    W2, b2, W3 = W2 * c, b2 * c, W3 / c[:, None]
    p1 = rng.permutation(W1.shape[1])
    p2 = rng.permutation(W2.shape[1])
    return [W1[:, p1], b1[p1], W2[p1][:, p2], b2[p2], W3[p2], b3]
