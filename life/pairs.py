"""Matched pairs for the fate question: same live cells, different futures.

Route 4 showed that a classifier on whole boards reads the live density and
little else. This builds a benchmark where density cannot help: every pair has
exactly the same number of live cells, and many pairs differ by one cell moved
one square.

Definitions, fixed before any model is trained:

  board      16 x 16, wrapping at the edges, same as route 4.
  pattern    a random arrangement inside a 6 x 6 box in the middle of an
             otherwise empty board.
  activity   the number of generations before the board first repeats a
             state it has been in before, i.e. how long it takes to fall
             into a cycle (a still life, an oscillator, or on this wrapped
             board a glider that has come round again). Repeats are looked
             for at every lag up to PMAX generations.
  cutoff     CAP generations. A board with no repeat by then is unresolved:
             its activity is known only to be at least CAP.
  pair label board A stays active longer than board B if its activity is
             larger. Equal activities are a tie. A pair where both boards
             are unresolved is unresolved. Ties and unresolved pairs are
             reported separately and left out of pairwise accuracy.

Families: a family is one random pattern, its eight rotations and
reflections, and every one-cell move of it (a live cell moved to an empty
neighbouring square). Families whose patterns or moves coincide are merged, so
near-duplicates always land in the same split. The r-pentomino, its rotations
and reflections, and its one-cell moves form a family that is never trained
or validated on; it is the final stress test.
"""

import numpy as np

from .core import NAMED, step

SIZE = 16
BOX = 6
CAP = 1000
PMAX = 128
MOVES = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ---------------------------------------------------------------- activity

def _hash(b, R):
    """64-bit hash of each board, from the packed bits."""
    bits = np.packbits(b.reshape(len(b), -1).astype(np.uint8), axis=1)
    words = bits.view(np.uint64)                       # (N, 4) for 16 x 16
    return (words * R).sum(1)                          # wraps mod 2^64


def activity(boards, cap=CAP, pmax=PMAX, chunk=4000):
    """Generations until each board first repeats a state, or -1 if it has
    not within `cap`. Also returns the period of the cycle it fell into."""
    R = np.random.default_rng(12345).integers(1, 2**63, 4, dtype=np.uint64) | np.uint64(1)
    out_t, out_p = [], []
    for s in range(0, len(boards), chunk):
        cur = boards[s:s + chunk].astype(np.float64)
        n = len(cur)
        ring = np.zeros((pmax + 1, n), np.uint64)
        ring[0] = _hash(cur, R)
        entry = np.full(n, -1)
        period = np.zeros(n, int)
        for g in range(1, cap + pmax + 1):
            cur = step(cur)
            h = _hash(cur, R)
            lags = min(g, pmax)
            prev = ring[[(g - p) % (pmax + 1) for p in range(1, lags + 1)]]   # (lags, n)
            hit = prev == h[None]
            any_hit = hit.any(0) & (entry < 0)
            if any_hit.any():
                p = hit.argmax(0) + 1                  # smallest lag that repeats
                entry = np.where(any_hit, g - p, entry)
                period = np.where(any_hit, p, period)
            ring[g % (pmax + 1)] = h
            if (entry >= 0).all() or g >= cap + pmax:
                break
        entry = np.where(entry > cap, -1, entry)       # entered after the cutoff
        out_t.append(entry)
        out_p.append(np.where(entry >= 0, period, 0))
    return np.concatenate(out_t), np.concatenate(out_p)


def compare(a, b):
    """Pair label from two activities: 1 if A is longer, 0 if B, 'tie' or
    'unresolved'."""
    ua, ub = a < 0, b < 0
    if ua and ub:
        return "unresolved"
    if ua:
        return 1
    if ub:
        return 0
    if a == b:
        return "tie"
    return int(a > b)


# ---------------------------------------------------------------- patterns

def place(cells, size=SIZE):
    b = np.zeros((size, size))
    off = (size - BOX) // 2
    for r, c in cells:
        b[(r + off) % size, (c + off) % size] = 1.0
    return b


def normalise(cells):
    r0 = min(r for r, _ in cells)
    c0 = min(c for _, c in cells)
    return tuple(sorted((r - r0, c - c0) for r, c in cells))


def symmetries(cells):
    """The eight rotations and reflections, each shifted to the origin."""
    out = []
    pts = list(cells)
    for k in range(4):
        pts = [(c, -r) for r, c in pts]                # rotate 90 degrees
        out.append(normalise(pts))
        out.append(normalise([(r, -c) for r, c in pts]))
    return out


def canonical(cells):
    return min(symmetries(cells))


def one_cell_moves(cells, bound=BOX):
    """Every pattern made by moving one live cell to an empty neighbouring
    square, staying inside the box."""
    s = set(cells)
    out = set()
    for cell in cells:
        for dr, dc in MOVES:
            r, c = cell[0] + dr, cell[1] + dc
            if (r, c) in s or not (0 <= r < bound and 0 <= c < bound):
                continue
            out.add(tuple(sorted((s - {cell}) | {(r, c)})))
    return sorted(out)


def random_pattern(rng):
    d = rng.uniform(0.25, 0.6)
    m = rng.random((BOX, BOX)) < d
    return tuple(sorted((int(r), int(c)) for r, c in zip(*np.nonzero(m))))


def rpentomino_family():
    base = tuple(sorted((r + 1, c + 1) for r, c in NAMED["r-pentomino"]))
    return base, one_cell_moves(base)


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def families(n, seed=0, max_moves=6):
    """n random families, merged where they share a pattern up to symmetry,
    with anything touching the r-pentomino family removed.

    Returns a list of dicts: base pattern, its sampled one-cell moves, the
    canonical forms it covers, and its group id (merged families share one)."""
    rng = np.random.default_rng(seed)
    rbase, rmoves = rpentomino_family()
    reserved = {canonical(rbase)} | {canonical(m) for m in rmoves}
    fams, uf = [], _UF()
    seen = set()
    while len(fams) < n:
        base = random_pattern(rng)
        if len(base) < 3 or canonical(base) in seen:
            continue
        moves = one_cell_moves(base)
        if not moves:
            continue
        pick = [moves[i] for i in rng.choice(len(moves), min(max_moves, len(moves)), replace=False)]
        forms = {canonical(base)} | {canonical(m) for m in moves}
        if forms & reserved:
            continue
        seen.add(canonical(base))
        i = len(fams)
        for f in forms:
            uf.union(("form", f), ("fam", i))
        fams.append({"base": base, "moves": pick, "forms": forms})
    for i, f in enumerate(fams):
        f["group"] = uf.find(("fam", i))
    return fams


def split_groups(fams, seed=0, frac=(0.7, 0.15, 0.15)):
    """Assign whole groups to train / val / test."""
    groups = sorted({f["group"] for f in fams}, key=str)
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    a = int(frac[0] * len(groups))
    b = a + int(frac[1] * len(groups))
    which = {g: ("train" if k < a else "val" if k < b else "test") for k, g in enumerate(groups)}
    for f in fams:
        f["split"] = which[f["group"]]
    return fams
