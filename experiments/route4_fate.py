"""Route 4: predict the fate, not the frame.

Instead of the next board, predict whether a starting board will still be
changing after a while. The labels come from running the simulation, so they
are exact; the question is how much of that is visible in the starting state.

It cannot be visible in general. Life is Turing complete, so whether an
arbitrary pattern ever settles is undecidable, and any finite classifier has to
fail somewhere. The point of the experiment is to find where.

    python experiments/route4_fate.py
"""
import numpy as np

from common import save

from life import classifier as C
from life.core import NAMED, named_board, soups
from life.fate import labels, lifespan, settle

SIZE = 16
CAP = 300
N_TRAIN, N_TEST = 3000, 600
K = 8
EPOCHS = 40


def dataset(n, seed):
    rng = np.random.default_rng(seed)
    x = soups(n, SIZE, rng)
    # keep the interesting middle: all-empty and all-full boards are trivial
    keep = (x.reshape(n, -1).mean(1) > 0.15) & (x.reshape(n, -1).mean(1) < 0.55)
    x = x[keep]
    f = settle(x, cap=CAP)
    return x, f


if __name__ == "__main__":
    xtr, ftr = dataset(N_TRAIN, 0)
    xte, fte = dataset(N_TEST, 1)
    ltr, lte = lifespan(ftr, CAP), lifespan(fte, CAP)

    # threshold at the training median, so the two classes are balanced and the
    # accuracy number means something
    thresh = float(np.median(ltr))
    ytr = (ltr > thresh).astype(float)
    yte = (lte > thresh).astype(float)
    print(f"{len(xtr)} train / {len(xte)} test boards, threshold {thresh:.0f} generations, "
          f"{ytr.mean():.2f} of training boards long-lived")

    p = C.train(xtr, ytr, k=K, epochs=EPOCHS)
    acc = C.accuracy(p, xte, yte)
    base = max(yte.mean(), 1 - yte.mean())
    print(f"test accuracy {acc:.3f} against a majority-class baseline of {base:.3f}")

    # where it fails: accuracy against how far the true lifespan is from the
    # threshold, and separately for boards that never settled
    out, _ = C.forward(p, xte)
    right = (out > 0.5) == (yte > 0.5)
    buckets = []
    edges = [0, 10, 25, 50, 100, 200, CAP + 1]
    for lo, hi in zip(edges, edges[1:]):
        sel = (lte >= lo) & (lte < hi)
        if sel.sum() < 5:
            continue
        buckets.append({"lifespan_from": lo, "lifespan_to": hi,
                        "boards": int(sel.sum()),
                        "accuracy": round(float(right[sel].mean()), 3)})
        print(f"  true lifespan {lo:>3}-{hi:<4} n={int(sel.sum()):>3}  "
              f"accuracy {right[sel].mean():.3f}")
    near = np.abs(lte - thresh) <= 15
    print(f"  within 15 generations of the threshold: n={int(near.sum())}, "
          f"accuracy {right[near].mean():.3f}")

    # the adversarial pair: five cells that run a long time, and the same five
    # cells with one moved, which do not
    rpent = NAMED["r-pentomino"]
    variants = {"r-pentomino": rpent}
    for i in range(len(rpent)):
        for d in ((0, 2), (2, 0), (-1, 2)):
            cells = list(rpent)
            cells[i] = (cells[i][0] + d[0], cells[i][1] + d[1])
            variants[f"one cell moved {d}, #{i}"] = cells
    boards = np.concatenate([named_board(c, SIZE) for c in variants.values()])
    vf = settle(boards, cap=CAP)
    vl = lifespan(vf, CAP)
    vprob, _ = C.forward(p, boards)
    pairs = []
    for (name, _), true_life, prob in zip(variants.items(), vl, vprob):
        pairs.append({"pattern": name, "true_lifespan": float(true_life),
                      "predicted_long_lived": round(float(prob), 3),
                      "actually_long_lived": bool(true_life > thresh),
                      "correct": bool((prob > 0.5) == (true_life > thresh))})
    shown = [pairs[0]] + sorted(pairs[1:], key=lambda r: r["true_lifespan"])[:3]
    print("\n  five cells, moved one at a time:")
    for r in shown:
        print(f"    {r['pattern']:<28} true lifespan {r['true_lifespan']:>5.0f}  "
              f"predicted long-lived {r['predicted_long_lived']:.2f}  "
              f"{'right' if r['correct'] else 'WRONG'}")

    # which parts of a board the prediction leans on
    occ, base_p = C.occlusion(p, xte[0])
    save("route4_fate.json", {
        "size": SIZE, "cap": CAP, "threshold": thresh, "k": K, "epochs": EPOCHS,
        "train_boards": len(xtr), "test_boards": len(xte),
        "test_accuracy": acc, "majority_baseline": base,
        "accuracy_by_true_lifespan": buckets,
        "accuracy_near_threshold": round(float(right[near].mean()), 3),
        "adversarial_variants": pairs,
        "occlusion_example": {"board": xte[0].tolist(),
                              "prediction": base_p,
                              "map": np.round(occ, 4).tolist()},
    })
