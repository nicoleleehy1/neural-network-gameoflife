"""Route 4: predict the fate, not the frame.

Instead of the next board, predict whether a starting board will still be
changing after a while. The labels come from running the simulation, so they
are exact; the question is how much of that is visible in the starting state.

It cannot be visible in general. Life is Turing complete, so whether an
arbitrary pattern ever settles is undecidable, and any finite classifier has to
fail somewhere. The point of the experiment is to find where, so it does not
ask the question once -- it asks it along a ladder of density windows.

The widest rung keeps every board, including the very sparse ones that die of
loneliness and the very dense ones that die of overcrowding. Each narrower rung
throws more of those away and keeps more of the chaotic middle. Walking in,
the question goes from easy to impossible, and the rung where it breaks is the
answer.

The network is the same size and gets the same training on every rung -- eight
channels, forty epochs -- so a rung's score says something about the rung and
not about the setup. A wider network trained three times as long scores the
same on the widest rung (0.917 against 0.920), so the ladder is not measuring
capacity.

Each rung is also given to logistic regression on nineteen hand-chosen summary
statistics (`life/baseline.py`). Without that control, a network at chance
would be ambiguous: too small, badly trained, or genuinely nothing to find.
With it, a rung where both score at chance is a statement about Life.

    python experiments/route4_fate.py
"""
import numpy as np

from common import save

from life import baseline as B
from life import classifier as C
from life.core import NAMED, named_board, soups
from life.fate import lifespan, settle

SIZE = 16
CAP = 300
N_TRAIN, N_TEST = 6000, 1200
K = 8
EPOCHS = 40
LR = 3e-3

# Nested density windows, widest first. Each rung drops more of the boards
# whose fate is obvious and keeps more of the chaotic middle.
RUNGS = [("all densities", 0.00, 1.00),
         ("0.05 - 0.70", 0.05, 0.70),
         ("0.10 - 0.60", 0.10, 0.60),
         ("0.15 - 0.55", 0.15, 0.55),
         ("0.25 - 0.45", 0.25, 0.45)]


def dataset(n, seed):
    """Draw boards once and run them to settlement once; the rungs are subsets
    of this single set, so they are directly comparable."""
    x = soups(n, SIZE, np.random.default_rng(seed))
    return x, lifespan(settle(x, cap=CAP), CAP), x.reshape(n, -1).mean(1)


def rung(xtr, ltr, dtr, xte, lte, dte, lo, hi):
    ktr, kte = (dtr >= lo) & (dtr < hi), (dte >= lo) & (dte < hi)
    xa, la, xb, lb = xtr[ktr], ltr[ktr], xte[kte], lte[kte]
    # threshold at the rung's own training median, so each rung is balanced and
    # its accuracy is comparable to a coin
    thresh = float(np.median(la))
    ya, yb = (la > thresh).astype(float), (lb > thresh).astype(float)
    p = C.train(xa, ya, k=K, epochs=EPOCHS, lr=LR)
    net = C.accuracy(p, xb, yb)
    hand = B.accuracy(B.fit(xa, ya), xb, yb)
    out, _ = C.forward(p, xb)
    return p, thresh, {
        "train_boards": int(len(xa)), "test_boards": int(len(xb)),
        "threshold": thresh,
        "net_accuracy": round(net, 3),
        "hand_feature_accuracy": round(hand, 3),
        "majority_baseline": round(float(max(yb.mean(), 1 - yb.mean())), 3),
        "net_prediction_spread": round(float(out.std()), 4),
    }, out, yb, lb


if __name__ == "__main__":
    xtr, ltr, dtr = dataset(N_TRAIN, 0)
    xte, lte, dte = dataset(N_TEST, 1)
    print(f"{N_TRAIN} train / {N_TEST} test boards, lifespans "
          f"{np.percentile(ltr, [25, 50, 75]).round(0)} at the quartiles, "
          f"{(ltr >= CAP).mean():.2f} still going at the cap\n")

    rows, keep = [], {}
    print(f"{'density window':<16} {'n':>5} {'thresh':>7} {'net':>6} {'hand':>6} "
          f"{'coin':>6} {'spread':>7}")
    for name, lo, hi in RUNGS:
        p, thresh, row, out, yb, lb = rung(xtr, ltr, dtr, xte, lte, dte, lo, hi)
        row["density_window"] = name
        rows.append(row)
        keep[name] = (p, thresh, out, yb, lb)
        print(f"{name:<16} {row['train_boards']:>5} {thresh:>7.0f} "
              f"{row['net_accuracy']:>6.3f} {row['hand_feature_accuracy']:>6.3f} "
              f"{row['majority_baseline']:>6.3f} {row['net_prediction_spread']:>7.4f}")

    easiest, hardest = RUNGS[0][0], RUNGS[-1][0]

    # where the easiest rung's errors sit: accuracy against how far the true
    # lifespan is from the threshold
    detail = {}
    for name in (easiest, hardest):
        p, thresh, out, yb, lb = keep[name]
        right = (out > 0.5) == (yb > 0.5)
        buckets, edges = [], [0, 10, 25, 50, 100, 200, CAP + 1]
        for lo, hi in zip(edges, edges[1:]):
            sel = (lb >= lo) & (lb < hi)
            if sel.sum() < 5:
                continue
            buckets.append({"lifespan_from": lo, "lifespan_to": hi,
                            "boards": int(sel.sum()),
                            "accuracy": round(float(right[sel].mean()), 3)})
        near = np.abs(lb - thresh) <= 15
        detail[name] = {"accuracy_by_true_lifespan": buckets,
                        "boards_near_threshold": int(near.sum()),
                        "accuracy_near_threshold":
                            round(float(right[near].mean()), 3) if near.sum() else None}
        print(f"\n  {name}, by true lifespan:")
        for b in buckets:
            print(f"    {b['lifespan_from']:>3}-{b['lifespan_to']:<4} "
                  f"n={b['boards']:>4}  accuracy {b['accuracy']:.3f}")
        if near.sum():
            print(f"    within 15 generations of the threshold: n={int(near.sum())}, "
                  f"accuracy {right[near].mean():.3f}")

    # The adversarial pair: five cells that run a long time, and the same five
    # cells with one moved, which do not. Scored with the easiest rung's model,
    # the one that demonstrably learned something.
    p, thresh, _, _, _ = keep[easiest]
    rpent = NAMED["r-pentomino"]
    variants = {"r-pentomino": rpent}
    for i in range(len(rpent)):
        for d in ((0, 2), (2, 0), (-1, 2)):
            cells = list(rpent)
            cells[i] = (cells[i][0] + d[0], cells[i][1] + d[1])
            variants[f"one cell moved {d}, #{i}"] = cells
    boards = np.concatenate([named_board(c, SIZE) for c in variants.values()])
    vl = lifespan(settle(boards, cap=CAP), CAP)
    vprob, _ = C.forward(p, boards)
    pairs = [{"pattern": name, "true_lifespan": float(t),
              "predicted_long_lived": round(float(q), 3),
              "actually_long_lived": bool(t > thresh),
              "correct": bool((q > 0.5) == (t > thresh))}
             for name, t, q in zip(variants, vl, vprob)]
    shown = [pairs[0]] + sorted(pairs[1:], key=lambda r: r["true_lifespan"])[:3]
    print(f"\n  five cells, moved one at a time ({easiest} model, "
          f"threshold {thresh:.0f}, prediction spread {vprob.std():.4f}):")
    for r in shown:
        print(f"    {r['pattern']:<28} true lifespan {r['true_lifespan']:>5.0f}  "
              f"predicted long-lived {r['predicted_long_lived']:.2f}  "
              f"{'right' if r['correct'] else 'WRONG'}")
    print(f"    {sum(r['correct'] for r in pairs)}/{len(pairs)} of the variants right")

    # which parts of a board the prediction leans on
    occ, base_p = C.occlusion(p, xte[0])
    save("route4_fate.json", {
        "size": SIZE, "cap": CAP, "k": K, "epochs": EPOCHS, "lr": LR,
        "train_boards_drawn": N_TRAIN, "test_boards_drawn": N_TEST,
        "rungs": rows,
        "easiest_rung": easiest, "hardest_rung": hardest,
        "detail": detail,
        "adversarial_variants": pairs,
        "adversarial_correct": sum(r["correct"] for r in pairs),
        "adversarial_spread": round(float(vprob.std()), 4),
        "occlusion_example": {"board": xte[0].tolist(),
                              "prediction": base_p,
                              "map": np.round(occ, 4).tolist()},
    })
