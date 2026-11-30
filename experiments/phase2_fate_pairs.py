"""Phase 2: can a model tell apart two boards with the same density?

Builds the matched-pair benchmark (life/pairs.py has the definitions, fixed
before anything is trained), scores the existing route 4 predictor and the
hand-feature baseline on it, then trains two scorers on the training pairs:

  direct        predicts only which board stays active longer;
  intermediate  the same network, also trained to predict the board 1, 2 and
                4 generations ahead.

Both see only the starting board at test time and are scored by held-out
pairwise accuracy. The r-pentomino family is never used until the final
stress test. If a new model beats the baselines, the intervention test swaps
its activations inside the region where the two boards' futures first
diverge and checks the prediction moves the expected way.

    python experiments/phase2_fate_pairs.py       # ~1.5 h on 4 cores
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save  # noqa: E402

from life import baseline as B  # noqa: E402
from life import classifier as C  # noqa: E402
from life import fatenet as F  # noqa: E402
from life import pairs as P  # noqa: E402
from life.core import step  # noqa: E402

N_FAMILIES = 3000
EPOCHS = 10
SEEDS = (0, 1)


def build():
    fams = P.split_groups(P.families(N_FAMILIES, seed=0), seed=0)
    boards, meta, pairs = [], [], []

    def add(cells, fam, kind):
        boards.append(P.place(cells))
        meta.append({"family": fam, "kind": kind, "count": len(cells)})
        return len(boards) - 1

    base_idx = {}
    for i, f in enumerate(fams):
        b = add(f["base"], i, "base")
        base_idx[i] = b
        for mv in f["moves"]:
            m = add(mv, i, "move")
            pairs.append((b, m, "one-cell move", f["split"]))
    # same live count, different families, same split
    rng = np.random.default_rng(1)
    by = {}
    for i, f in enumerate(fams):
        by.setdefault((f["split"], len(f["base"])), []).append(i)
    for (split, _), ids in by.items():
        ids = list(ids)
        rng.shuffle(ids)
        for a, b in zip(ids[::2], ids[1::2]):
            if fams[a]["group"] != fams[b]["group"]:
                pairs.append((base_idx[a], base_idx[b], "same count, different pattern", split))
    # the stress test: the r-pentomino against each of its one-cell moves,
    # in all eight orientations of the board
    rbase, rmoves = P.rpentomino_family()
    r0 = add(rbase, -1, "r-pentomino")
    stress = []
    for mv in rmoves:
        stress.append((r0, add(mv, -1, "r-pentomino move"), "r-pentomino", "stress"))
    boards = np.stack(boards)
    return fams, boards, meta, pairs + stress


def d4(x, k):
    """The k-th of the eight symmetries of a square board (batched)."""
    y = np.rot90(x, k % 4, axes=(-2, -1))
    return np.flip(y, -1) if k >= 4 else y


def label_pairs(pairs, act):
    rows = []
    for a, b, kind, split in pairs:
        rows.append({"a": a, "b": b, "kind": kind, "split": split,
                     "label": P.compare(act[a], act[b])})
    return rows


def pairwise(score_fn, rows, boards, orientations=(0,)):
    """Accuracy on decided pairs; ties in the model's scores counted apart."""
    right = wrong = mtie = 0
    for k in orientations:
        x = d4(boards, k)
        s = score_fn(x)
        for r in rows:
            if r["label"] not in (0, 1):
                continue
            d = s[r["a"]] - s[r["b"]]
            if abs(d) < 1e-9:
                mtie += 1
            elif (d > 0) == (r["label"] == 1):
                right += 1
            else:
                wrong += 1
    n = right + wrong
    return {"right": right, "wrong": wrong, "model_ties": mtie,
            "accuracy": round(right / n, 4) if n else None}


def summary(rows):
    out = {}
    for r in rows:
        key = f"{r['split']} / {r['kind']}"
        o = out.setdefault(key, {"pairs": 0, "A longer": 0, "B longer": 0, "tie": 0, "unresolved": 0})
        o["pairs"] += 1
        o["A longer" if r["label"] == 1 else "B longer" if r["label"] == 0 else r["label"]] += 1
    return out


def evaluate(name, score_fn, rows, boards):
    res = {}
    for split in ("val", "test"):
        for kind in ("one-cell move", "same count, different pattern"):
            sel = [r for r in rows if r["split"] == split and r["kind"] == kind]
            res[f"{split} / {kind}"] = pairwise(score_fn, sel, boards)
        sel = [r for r in rows if r["split"] == split]
        res[f"{split} / all"] = pairwise(score_fn, sel, boards)
    res["stress / r-pentomino, 8 orientations"] = pairwise(
        score_fn, [r for r in rows if r["split"] == "stress"], boards, range(8))
    print(f"  {name:<28} test {res['test / all']['accuracy']}  one-move "
          f"{res['test / one-cell move']['accuracy']}  r-pentomino "
          f"{res['stress / r-pentomino, 8 orientations']['accuracy']}", flush=True)
    return res


# ---------------------------------------------------------------- baselines

def existing_predictor():
    """Route 4's widest-rung classifier and its hand-feature control, trained
    exactly as route 4 trains them, used as they are."""
    import route4_fate as R4
    xtr, ltr, dtr = R4.dataset(R4.N_TRAIN, 0)
    xte, lte, dte = R4.dataset(R4.N_TEST, 1)
    name, lo, hi = R4.RUNGS[0]
    p, thresh, row, *_ = R4.rung(xtr, ltr, dtr, xte, lte, dte, lo, hi)
    ytr = (ltr > thresh).astype(float)
    hand = B.fit(xtr, ytr)
    return p, hand, row


def hand_pairwise(rows, boards):
    """Logistic regression on the difference of the nineteen hand features,
    trained on the training pairs: the fair baseline for the new models."""
    f = B.features(boards)
    tr = [r for r in rows if r["split"] == "train" and r["label"] in (0, 1)]
    X = np.array([f[r["a"]] - f[r["b"]] for r in tr])
    y = np.array([r["label"] for r in tr], float)
    sd = X.std(0) + 1e-9
    X = X / sd
    w = np.zeros(X.shape[1])
    for _ in range(3000):
        q = 1 / (1 + np.exp(-np.clip(X @ w, -60, 60)))
        w -= 0.5 * (X.T @ (q - y) / len(y) + 1e-3 * w)
    return lambda x: B.features(x) / sd @ w


# ---------------------------------------------------------------- training

def train_pairs(rows, split="train"):
    tr = [r for r in rows if r["split"] == split and r["label"] in (0, 1)]
    return np.array([[r["a"], r["b"], r["label"]] for r in tr])



def train_model(rows, boards, act, w_future, seed):
    pr = train_pairs(rows)
    t0 = time.time()

    def log(ep, loss, p):
        if ep % 5 == 4 or ep == EPOCHS - 1:
            print(f"    w_future={w_future} seed={seed} epoch {ep + 1}: loss {loss:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    # eight-fold augmentation by symmetry: the dynamics commute with the
    # board's rotations and reflections, so labels and futures carry over
    aug = np.concatenate([d4(boards, k) for k in range(8)])
    n = len(boards)
    pr8 = np.concatenate([pr + np.array([k * n, k * n, 0]) for k in range(8)])
    act8 = np.tile(act, 8)
    sub = np.random.default_rng(seed).permutation(len(pr8))[:len(pr)]
    return F.train(pr8[sub], aug, act8, w_future=w_future, epochs=EPOCHS, seed=seed, log=log)


# ---------------------------------------------------------------- intervention

def divergence_region(a, b, radius=2):
    """Cells within `radius` of where the two trajectories differ at the first
    generation after the start at which they differ at all beyond the moved
    cell, i.e. where the move first has consequences."""
    xa, xb = a.copy(), b.copy()
    for g in range(1, 6):
        xa, xb = step(xa), step(xb)
        diff = xa != xb
        if diff.any():
            break
    if not diff.any():
        diff = a != b
    mask = np.zeros_like(diff)
    for r, c in zip(*np.nonzero(diff)):
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                mask[(r + dr) % a.shape[0], (c + dc) % a.shape[1]] = True
    return mask


def intervene(p, rows, boards, layer, max_pairs=300, seed=0):
    """For held-out one-cell-move pairs the model gets right, put board A's
    activations into board B inside the divergence region (and the reverse)
    and see whether B's score moves towards A's. Control: the same-size region
    moved to a random place."""
    rng = np.random.default_rng(seed)
    sel = [r for r in rows if r["split"] == "test" and r["kind"] == "one-cell move"
           and r["label"] in (0, 1)]
    s = F.scores(p, boards)
    sel = [r for r in sel if (s[r["a"]] > s[r["b"]]) == (r["label"] == 1)]
    sel = [sel[i] for i in rng.permutation(len(sel))[:max_pairs]]
    out = {"pairs": len(sel), "layer": layer, "region": {"toward": 0, "flipped": 0, "moved": []},
           "control": {"toward": 0, "flipped": 0, "moved": []}}

    def acts(x):
        return F.forward(p, x[None], keep=True)[2][0][layer][1][0]

    for r in sel:
        a, b = boards[r["a"]], boards[r["b"]]
        ha = acts(a)
        mask = divergence_region(a, b)
        shift = (rng.integers(0, 16), rng.integers(0, 16))
        ctrl = np.roll(np.roll(mask, shift[0], 0), shift[1], 1)
        for key, m in (("region", mask), ("control", ctrl)):
            def fn(h, m=m):
                h = h.copy()
                h[0][m] = ha[m]
                return h
            sb = float(F.forward(p, b[None])[0][0])
            sb2 = float(F.forward(p, b[None], patch=(layer, fn))[0][0])
            sa = float(s[r["a"]])
            toward = (sb2 - sb) * np.sign(sa - sb) > 0
            out[key]["toward"] += int(toward)
            out[key]["flipped"] += int((sb2 > sa) != (sb > sa))
            out[key]["moved"].append(round(abs(sb2 - sb) / (abs(sa - sb) + 1e-9), 4))
    for key in ("region", "control"):
        mv = out[key].pop("moved")
        out[key]["median_fraction_of_gap_moved"] = float(np.median(mv)) if mv else None
    return out


if __name__ == "__main__":
    t0 = time.time()
    fams, boards, meta, pairs = build()
    print(f"{len(fams)} families in {len({f['group'] for f in fams})} groups, "
          f"{len(boards)} boards, {len(pairs)} pairs ({time.time() - t0:.0f}s)", flush=True)
    act, period = P.activity(boards)
    print(f"activity computed ({time.time() - t0:.0f}s); unresolved boards: "
          f"{int((act < 0).sum())}", flush=True)
    rows = label_pairs(pairs, act)
    summ = summary(rows)
    for k, v in sorted(summ.items()):
        print(f"  {k:<44} {v}")

    results = {"definitions": {"size": P.SIZE, "box": P.BOX, "cap": P.CAP, "pmax": P.PMAX,
                               "families": N_FAMILIES, "epochs": EPOCHS, "seeds": list(SEEDS)},
               "pair_counts": summ, "models": {}}

    print("baselines, before training anything:", flush=True)
    p4, hand4, row4 = existing_predictor()
    results["existing_route4_rung"] = row4
    results["models"]["route 4 predictor, as is"] = evaluate(
        "route 4 predictor, as is", lambda x: C.forward(p4, x)[0], rows, boards)
    results["models"]["route 4 hand features, as is"] = evaluate(
        "route 4 hand features, as is", lambda x: B.predict(hand4, x), rows, boards)
    hp = hand_pairwise(rows, boards)
    results["models"]["hand features, trained on pairs"] = evaluate(
        "hand features, trained on pairs", hp, rows, boards)

    trained = {}
    for name, wf in (("direct", 0.0), ("intermediate", 1.0)):
        for seed in SEEDS:
            p = train_model(rows, boards, act, wf, seed)
            key = f"{name}, seed {seed}"
            trained[key] = p
            results["models"][key] = evaluate(key, lambda x, p=p: F.scores(p, x), rows, boards)

    best_base = max(results["models"][k]["test / all"]["accuracy"] or 0
                    for k in ("route 4 predictor, as is", "route 4 hand features, as is",
                              "hand features, trained on pairs"))
    new = {k: results["models"][k]["test / all"]["accuracy"] for k in trained}
    best = max(new, key=new.get)
    results["best_new_model"] = best
    results["improved_over_baselines"] = bool(new[best] > best_base)
    if results["improved_over_baselines"]:
        results["intervention"] = [intervene(trained[best], rows, boards, layer)
                                   for layer in (2, 5)]
        for iv in results["intervention"]:
            print(f"  intervention at layer {iv['layer']}: region moved B toward A in "
                  f"{iv['region']['toward']}/{iv['pairs']}, control {iv['control']['toward']}/{iv['pairs']}")
    results["activity_quartiles"] = np.percentile(act[act >= 0], [25, 50, 75]).tolist()
    results["rpentomino"] = {"activity": int(act[[i for i, m in enumerate(meta) if m["kind"] == "r-pentomino"][0]]),
                             "moves": [int(act[i]) for i, m in enumerate(meta) if m["kind"] == "r-pentomino move"]}
    save("phase2_fate_pairs.json", results)
    print(f"done in {time.time() - t0:.0f}s")
