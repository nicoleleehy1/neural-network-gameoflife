"""Conway's Life itself, plus the board generators the experiments train on.

A 3x3 convolution with periodic padding is the same thing as a dense layer over
the nine shifted copies of the board, so `nbhd` is the only primitive the models
need. Everything here works on a single (H, W) board or a batch (N, H, W).
"""

import numpy as np

# The nine offsets of a 3x3 neighbourhood. Index 4 is the centre cell.
OFF = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
CENTRE = 4


def step(b, rule=((3,), (2, 3))):
    """One generation. `rule` is (birth counts, survival counts); Life is B3/S23.

    Rolls on the last two axes, so a batch of boards steps independently. Getting
    this wrong on a batch is a silent killer: the targets come out as a function
    of unrelated boards and every network collapses to predicting all dead.
    """
    born, survive = rule
    n = sum(np.roll(np.roll(b, i, -2), j, -1) for i, j in OFF if (i, j) != (0, 0))
    alive = np.zeros(b.shape, dtype=bool)
    for c in born:
        alive |= (b == 0) & (n == c)
    for c in survive:
        alive |= (b == 1) & (n == c)
    return alive.astype(np.float64)


LIFE = ((3,), (2, 3))        # B3/S23
HIGHLIFE = ((3, 6), (2, 3))  # B36/S23


def nbhd(b):
    """(..., H, W) -> (..., H, W, 9): each cell's 3x3 neighbourhood, wrapping."""
    return np.stack([np.roll(np.roll(b, i, -2), j, -1) for i, j in OFF], axis=-1)


def soups(n, size, rng, dens=None):
    """n random boards. With dens=None each board gets its own density in [0,1)."""
    d = rng.random((n, 1, 1)) if dens is None else np.full((n, 1, 1), dens)
    return (rng.random((n, size, size)) < d).astype(np.float64)


# Named patterns, as (row, col) offsets, for checking a network against shapes
# it was never trained on.
NAMED = {
    "block": [(0, 0), (0, 1), (1, 0), (1, 1)],
    "blinker": [(0, 0), (0, 1), (0, 2)],
    "glider": [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)],
    "r-pentomino": [(0, 1), (0, 2), (1, 0), (1, 1), (2, 1)],
    "diehard": [(0, 6), (1, 0), (1, 1), (2, 1), (2, 5), (2, 6), (2, 7)],
}


def named_board(cells, size=32):
    """Drop a named pattern near the middle of an empty board."""
    b = np.zeros((1, size, size))
    for r, c in cells:
        b[0, r + size // 2 - 2, c + size // 2 - 3] = 1.0
    return b


# The rule, hand-built, as the 25 weights of the minimal network. Let
#     t = (number of live neighbours) + w * (centre cell)
# Then a cell is alive next generation exactly when t falls in one band. Any w
# strictly between 0 and 1 works; this uses w = 1/2, so the band is [2.25, 3.75].
# Verified against all 512 possible neighbourhoods in tests/test_life.py.
def hand_built(w=0.5):
    """The minimal network's 25 weights, written out rather than learned.

    The three alive cases sit at t = 2+w, 3 and 3+w; the nearest dead cases at
    t = 2 and t = 4. So the band runs from just above 2 to just below 4, and
    both edges are built from the same neighbour-counting kernel.
    """
    if not 0 < w < 1:
        raise ValueError("the centre weight has to be strictly between 0 and 1")
    k = np.ones(9)
    k[CENTRE] = w
    lo, hi = 2 + w / 2, 3.5 + w / 2    # the two edges of the band
    drop, margin = 60.0, w / 4         # bring the far side back below zero
    gain = 160.0 / w                   # sharpen what is left into a step
    return [
        np.stack([k, k], axis=1),      # two filters, the same counter twice
        np.array([-lo, -hi]),
        np.array([[1.0], [-drop]]),
        np.array([-margin]),
        np.array([[gain]]),
        np.array([-gain * w / 8]),
    ]
