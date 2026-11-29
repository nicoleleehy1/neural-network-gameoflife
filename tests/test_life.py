"""Checks that would have caught every bug this code has had.

Run with: python -m pytest tests -q   (or python tests/test_life.py)
"""
import numpy as np

from life.core import LIFE, hand_built, named_board, soups, step
from life.model import ACTS, forward, grads, init


def test_step_matches_per_board():
    """A batch must step board-by-board. Rolling the batch axis is the bug that
    silently trains every network on nonsense."""
    rng = np.random.default_rng(0)
    x = soups(5, 16, rng)
    assert np.array_equal(np.stack([step(x[i]) for i in range(5)]), step(x))


def test_known_patterns():
    b = np.zeros((16, 16)); b[3, 3] = b[3, 4] = b[4, 3] = b[4, 4] = 1
    assert np.array_equal(step(b), b)                      # block is still

    bl = np.zeros((16, 16)); bl[5, 4] = bl[5, 5] = bl[5, 6] = 1
    assert np.array_equal(step(step(bl)), bl)              # blinker, period 2

    g = named_board([(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)], 16)[0]
    moved = g.copy()
    for _ in range(4):
        moved = step(moved)
    assert np.array_equal(moved, np.roll(np.roll(g, 1, 0), 1, 1))  # glider


def test_hand_built_is_exact():
    """25 weights, every one of the 512 possible neighbourhoods."""
    p = hand_built()
    assert sum(a.size for a in p) == 25
    pats = np.zeros((512, 5, 5))
    for i in range(512):
        pats[i, 1:4, 1:4] = np.array([int(c) for c in format(i, "09b")]).reshape(3, 3)
    out, _ = forward(p, pats)
    assert int(((out[:, 2, 2] > 0.5) != (step(pats)[:, 2, 2] > 0.5)).sum()) == 0


def test_any_centre_weight_between_zero_and_one_works():
    for w in (0.1, 0.25, 0.5, 0.63, 0.9):
        p = hand_built(w)
        x = soups(20, 24, np.random.default_rng(1))
        out, _ = forward(p, x)
        assert np.array_equal(out > 0.5, step(x) > 0.5), f"w={w}"


def _well_conditioned(act, m=2, size=8):
    """A point where finite differences are meaningful.

    Two things break the check without breaking the gradients: a pre-activation
    sitting on a relu kink, where the function is not differentiable at all, and
    a saturated sigmoid, where the forward pass hits its own clamp and goes
    flat. Both make the numeric estimate wrong, not the analytic one. So look
    for a point with neither.
    """
    for seed in range(200):
        rng = np.random.default_rng(seed)
        p = init(m, rng, kind="he", act=act)
        for a in p[:6]:
            a *= 0.6
        x = soups(2, size, rng)
        y = step(x)
        out, cache = forward(p, x, act)
        X, z1, h1, d1, z2, h2, d2 = cache
        if (np.abs(z1).min() > 1e-3 and np.abs(z2).min() > 1e-3
                and out.min() > 1e-5 and out.max() < 1 - 1e-5):
            return p, x, y
    raise AssertionError(f"no well-conditioned point found for {act}")


def test_gradients_match_finite_differences():
    """Every activation, against central differences."""
    for act in ACTS:
        p, x, y = _well_conditioned(act)
        out, cache = forward(p, x, act)
        g = grads(p, cache, y, out, act)

        def loss(p):
            o, _ = forward(p, x, act)
            o = np.clip(o, 1e-12, 1 - 1e-12)
            return -np.mean(y * np.log(o) + (1 - y) * np.log(1 - o))

        eps, worst = 1e-6, 0.0
        for i in range(len(p)):
            flat = p[i].reshape(-1)
            for j in range(min(4, flat.size)):
                old = flat[j]
                flat[j] = old + eps; lp = loss(p)
                flat[j] = old - eps; lm = loss(p)
                flat[j] = old
                num = (lp - lm) / (2 * eps)
                ana = g[i].reshape(-1)[j]
                worst = max(worst, abs(num - ana) / max(1e-9, abs(num) + abs(ana)))
        assert worst < 1e-5, f"{act}: worst relative error {worst:.2e}"


def test_settle_matches_known_patterns():
    """Fate labelling, against patterns with published behaviour."""
    from life.core import NAMED, named_board
    from life.fate import settle

    names = ("block", "blinker", "glider", "r-pentomino", "diehard")
    b = np.concatenate([named_board(NAMED[k], 32) for k in names])
    f = settle(b, cap=300)
    got = dict(zip(names, zip(f["settled_at"], f["period"], f["died_at"], f["capped"])))

    assert got["block"][:2] == (0, 1)              # still from the start
    assert got["blinker"][:2] == (0, 2)            # period 2 from the start
    assert got["glider"][3] is True                # keeps moving, never settles
    assert got["diehard"][2] == 130                # dies at generation 130
    assert got["r-pentomino"][3] is True           # still going at the cap


def test_classifier_gradients():
    """The board classifier, at a point with no relu kink nearby."""
    from life import classifier as C
    from life.core import OFF

    for seed in range(400):
        rng = np.random.default_rng(seed)
        p = C.init(3, rng)
        for a in p:
            a *= 0.7
        x = (rng.random((3, 6, 6)) < 0.4).astype(float)
        y = (rng.random(3) < 0.5).astype(float)
        X = np.stack([np.roll(np.roll(x, i, -2), j, -1) for i, j in OFF], -1)
        z1 = X @ p[0] + p[1]
        z2 = C.nbhd_c(np.maximum(z1, 0)) @ p[2] + p[3]
        if np.abs(z1).min() > 1e-3 and np.abs(z2).min() > 1e-3:
            break
    else:
        raise AssertionError("no well-conditioned point found")

    out, cache = C.forward(p, x)
    g = C.grads(p, cache, y, out)

    def loss(p):
        o, _ = C.forward(p, x)
        o = np.clip(o, 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(o) + (1 - y) * np.log(1 - o))

    eps, worst = 1e-6, 0.0
    for i in range(6):
        flat = p[i].reshape(-1)
        for j in range(min(5, flat.size)):
            old = flat[j]
            flat[j] = old + eps; lp = loss(p)
            flat[j] = old - eps; lm = loss(p)
            flat[j] = old
            num = (lp - lm) / (2 * eps)
            ana = g[i].reshape(-1)[j]
            worst = max(worst, abs(num - ana) / max(1e-9, abs(num) + abs(ana)))
    assert worst < 1e-5, worst


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_baseline_learns_a_feature_it_can_see():
    """The control must be able to fit something it has the features for.

    Density is feature 0, so "is this board more than half alive" should be
    nearly perfect. This guards the control itself: if it scored at chance on
    route 4 because of a bug here, that would look like evidence about Life.
    """
    from life import baseline
    rng = np.random.default_rng(3)
    x = soups(400, 16, rng)
    y = (x.reshape(len(x), -1).mean(1) > 0.5).astype(float)
    model = baseline.fit(x, y)
    assert baseline.accuracy(model, x, y) > 0.97

    # and it must not fit a target that is independent of the board
    noise = rng.integers(0, 2, len(x)).astype(float)
    assert baseline.accuracy(baseline.fit(x, noise), x, noise) < 0.75
