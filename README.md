# neural-network-gameoflife

Mechanistic interpretability experiments on Conway's Game of Life.

Life is a good interpretability target because the right answer is known. A
network either implements the rule exactly or it doesn't, and when it does you
can compare what it learned against a solution written out by hand. Everything
here is numpy with backpropagation written by hand — no PyTorch, no GPU.

## The rule, as one band

The usual statement of Life has two cases: a dead cell with three live
neighbours is born, a live cell with two or three survives. It can be written
as one. Let

    t = (number of live neighbours) + w * (centre cell)

Then a cell is alive next generation exactly when `t` falls inside a single
band. With `w = 1/2` that band is `[2.25, 3.75]`, and any `w` strictly between
0 and 1 gives a correct rule. `life.core.hand_built(w)` builds this as the 25
weights of the minimal network; the tests check it against all 512 possible
neighbourhoods.

That one-parameter family of solutions is part of why gradient descent can find
the rule at all, and the trained networks do find it: see below.

## The network

Architecture `L(1, m)`, following
[Springer & Kenyon, 2020](https://arxiv.org/abs/2009.01398):

    3x3 conv, 2m filters, relu      (periodic padding)
    1x1 conv,  m filters, relu
    1x1 conv,  1 filter,  sigmoid

`m = 1` is their minimal network: 25 weights, exactly enough to represent one
step of Life. Training draws a fresh random soup every step (batch of 8 boards
at 32x32, density drawn per board), Adam at 1e-3, 20,000 updates. A run counts
as converged only if it predicts every cell of 50 unseen boards correctly.

## What's in here

| path | what it is |
| --- | --- |
| `life/core.py` | Life itself, the neighbourhood gather, random soups, named patterns, the hand-built solution |
| `life/model.py` | the network, hand-written gradients, the training loop |
| `life/analyze.py` | reading a trained network: filters, ablation, bottleneck curve, linear probes, effective rank |
| `experiments/` | one script per experiment, each writing `results/*.json` |
| `results/` | the numbers, as json, for the figures to read |
| `weights/` | networks that converged, kept so figures and later experiments use the same ones |
| `tests/` | the checks that would have caught every bug this code has had |

## Running it

```sh
pip install -r requirements.txt
python tests/test_life.py              # or: python -m pytest tests -q
python experiments/route1_width.py     # ~15 min on 4 cores
python experiments/route1_density.py
python experiments/route2_probe.py     # reads weights/converged.json
python experiments/route3_features.py
python experiments/route5_highlife.py
python experiments/route6_forming.py
```

## Findings so far

**Route 1, learning the rule.** The rule fits in 25 weights but gradient
descent usually can't find it there. Perfect runs out of 16, by width:

| width | weights | perfect |
| --- | --- | --- |
| m=1 | 25 | 3 |
| m=2 | 53 | 6 |
| m=3 | 85 | 11 |
| m=4 | 121 | 13 |
| m=6 | 205 | 16 |

Holding width at the minimum and fixing the training density instead of drawing
it per board: 3 of 16 at 0.38, 1 of 16 at 0.2, none at 0.3, 0.5 or 0.7. Around
0.38 is where the most cells sit on the 2/3/4-neighbour boundaries.

**Route 2, what the converged networks learned.** All three minimal networks
found the same mechanism, and it is cleaner than the rule as usually written.
One filter is `relu(n - 3)`, with the centre weight at 0.000 and the spread
across the eight neighbour weights at 0.000. The other is `relu(3 - n - c)`,
with the same zero spread. So the learned rule is two inequalities:

    alive next generation  iff  n <= 3  and  n + c >= 3

where `n` is the live neighbour count and `c` the centre cell. A dead cell
needs `n <= 3` and `n >= 3`, so exactly three; a live cell needs `n <= 3` and
`n >= 2`, so two or three. The zero centre weight on the first filter is not an
accident: the upper boundary genuinely does not depend on the centre, because
live and dead cells alike die at four or more neighbours. Only the lower
boundary needs to know whether the cell is alive.

Patching a single first-layer activation confirms the split: the "too many
neighbours" boundary flips from one filter alone and the "too few" boundary
from the other, consistently across seeds. (Patching the bottleneck instead
proves nothing — the output is a function of the bottleneck by construction.)

Both filters are load-bearing, zeroing them costs 58% and 27% of cells. The
networks make no mistakes on born, survived or stayed-dead cells, and run the
block, blinker, glider, r-pentomino and diehard correctly for 8 generations
despite never having been shown a named pattern.

**Route 3, how much of the width is used.** The effective rank of the hidden
layer stays between 1.1 and 2.3 while the width goes from 2 to 32. Wider
networks carry one to four clean counters and fill the rest with noise. The
circuit stays the size of the rule however much room it is given.

**Route 4, predicting the fate instead of the next frame.** Asking whether a
starting board will still be changing later, with labels from running the
simulation. The answer depends entirely on which boards you ask about, so the
experiment walks five nested density windows with the same eight-channel
network on each, and logistic regression on nineteen hand-chosen statistics
alongside as a control.

| density window | boards | threshold | network | hand features | coin |
| --- | --- | --- | --- | --- | --- |
| all densities | 5981 | 29 | 0.907 | 0.904 | 0.500 |
| 0.05 - 0.70 | 3896 | 77 | 0.698 | 0.642 | 0.519 |
| 0.10 - 0.60 | 2974 | 94 | 0.594 | 0.499 | 0.529 |
| 0.15 - 0.55 | 2349 | 98 | 0.532 | 0.522 | 0.567 |
| 0.25 - 0.45 | 1222 | 103 | 0.421 | 0.521 | 0.579 |

Across all densities it looks like a solved problem, and it is not: the network
is reading the live density and little else. Very sparse boards die of
loneliness and very dense ones of overcrowding, and once those are gone there
is nothing left to read. By the narrowest window the network is below the coin,
which is what a constant predictor looks like when it picks the wrong constant
— its prediction spread falls 0.42, 0.18, 0.07, 0.015, 0.0015 down the ladder,
so it is visibly giving up rather than guessing.

The control is what makes this a statement about Life rather than about the
network. Hand-rolled logistic regression tracks the network down the whole
ladder and lands at chance in the same place, and inside the band density
correlates 0.04 with lifespan. A wider network trained three times as long
scores the same on the widest rung (0.917 against 0.920), so the ceiling is not
capacity.

The sharpest version is the five-cell test. The r-pentomino runs 67
generations; moving one of its cells can cut that to 1. Every such variant has
the same density, so the network — which only has density — predicts the same
thing for all sixteen and gets the r-pentomino itself wrong, with a prediction
spread of 0.0001. This is the undecidability showing up as a measurement:
whether a pattern settles is not a function of any coarse property of the
starting state, and a classifier restricted to coarse properties has to fail
exactly here.

**Route 5, transfer to HighLife.** Three arms at `m = 4`, eight runs each,
retraining on B36/S23:

| arm | perfect | median cell error |
| --- | --- | --- |
| Life's counter frozen in | 1/8 | 0.040 |
| random filters frozen | 0/8 | 0.151 |
| trained from scratch | 2/8 | 0.035 |

So the counter does transfer — freezing Life's filters is far better than
freezing random ones — but it is no better than letting HighLife learn its own.
The gap between 1/8 and 2/8 is noise at this sample size. The honest reading is
that the feature is reusable but not worth reusing.

**Route 6, when the counter appears.** Twelve runs at `m = 3`, checkpointed
every 250 steps. A counter formed in 7 of 12; in all 6 runs where both events
happened, the counter formed *before* the error fell, by a median of 750 steps.
One run learned the rule without ever passing the counter threshold, and one
formed a counter and still never converged, so the feature is neither strictly
necessary nor sufficient — but when it leads, it leads.

(Both "a counter formed" and "the error fell" are threshold definitions:
neighbour spread under 0.2, and cell error under 1%. The ordering holds for any
reasonable choice of the two.)

**Replicating the 2026 activation paper.** The same comparison at minimal
width, ten activations, sixteen seeds each, counting runs that get every cell
of fifty unseen boards right.

| activation | perfect here | rate | paper's rate |
| --- | --- | --- | --- |
| poly2 | 15/16 | 0.94 | 1.00 |
| square | 12/16 | 0.75 | 0.94 |
| prelu | 7/16 | 0.44 | 0.97 |
| silu | 6/16 | 0.38 | 0.94 |
| leaky relu | 4/16 | 0.25 | 0.25 |
| relu | 3/16 | 0.19 | 0.00 |
| sigmoid | 3/16 | 0.19 | 0.00 |
| celu | 1/16 | 0.06 | 0.06 |
| root square | 0/16 | 0.00 | 0.50 |
| tanh | 0/16 | 0.00 | 0.00 |

The headline replicates: replacing relu with a learnable degree-2 polynomial
takes the 25-weight network from almost never learning Life to almost always.
The ordering agrees at both ends. It disagrees in the middle — prelu and root
square do much worse here, relu and sigmoid slightly better — which is the
training loop rather than the activation: this one draws a fresh soup every
step instead of looping over a fixed set, which is also why relu reaches 3/16
in route 1 where they report 0.

Numbers above come from the matching files in `results/`.

## References

- Springer & Kenyon, [It's Hard for Neural Networks to Learn the Game of Life](https://arxiv.org/abs/2009.01398) (2020)
- Ahmed & Davis, [It's Much Easier ... with the Right Activation Function](https://arxiv.org/pdf/2606.23587) (2026)
- Gray, [Transformers Can Learn Rules They've Never Seen](https://arxiv.org/html/2603.17019v1) (2026)
