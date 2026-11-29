"""What a starting board eventually becomes, rather than what it does next.

Running a soup until it stops changing is cheap; predicting that from the
starting board is the hard problem, and in general an undecidable one. This
module produces the labels; `experiments/route4_fate.py` trains on them.

Everything is batched: a whole dataset of boards steps together.
"""

import numpy as np

from .core import LIFE, step

LAGS = (1, 2, 3, 4)  # periods detected; almost all ash is period 1 or 2


def settle(boards, cap=300, rule=LIFE):
    """Run a batch of boards to settlement.

    A board has settled at generation g if its state there equals its state at
    g - p for some p in LAGS, which covers still lifes and short oscillators.
    Gliders never settle by this test, because they keep moving; that is the
    intended behaviour, since a board that has shipped a glider is still
    changing somewhere.

    Returns, per board: the generation it settled at (or None), the period it
    settled into, the generation it died at (or None), its peak population, and
    whether it ran out the cap.
    """
    n = len(boards)
    cur = boards.astype(np.float64).copy()
    history = [cur.copy()]
    settled = np.full(n, -1)
    period = np.zeros(n, int)
    died = np.full(n, -1)
    peak = cur.reshape(n, -1).sum(1).astype(int)

    for g in range(1, cap + 1):
        cur = step(cur, rule)
        pop = cur.reshape(n, -1).sum(1).astype(int)
        peak = np.maximum(peak, pop)
        died = np.where((died < 0) & (pop == 0), g, died)
        for p in LAGS:
            if g - p < 0:
                continue
            same = (cur == history[g - p]).reshape(n, -1).all(1)
            fresh = same & (settled < 0)
            period = np.where(fresh, p, period)
            settled = np.where(fresh, g - p, settled)
        history.append(cur.copy())
        if (settled >= 0).all():
            break

    return {
        "settled_at": [int(s) if s >= 0 else None for s in settled],
        "period": [int(p) if p else None for p in period],
        "died_at": [int(d) if d >= 0 else None for d in died],
        "peak_pop": [int(p) for p in peak],
        "capped": [bool(s < 0) for s in settled],
        "cap": cap,
    }


def lifespan(fate, cap=300):
    """One number per board: how long it kept changing. Capped runs get the cap,
    which is a floor on the true value, not the value."""
    return np.array([cap if s is None else s for s in fate["settled_at"]], float)


def labels(fate, threshold=60, cap=300):
    """The classification target: did this board keep going past `threshold`?

    A binary target keeps the interpretability simple, and the threshold is the
    one knob. Capped boards count as long-lived.
    """
    return (lifespan(fate, cap) > threshold).astype(np.float64)
