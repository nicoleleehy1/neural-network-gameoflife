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

Numbers above come from the matching files in `results/`.

## References

- Springer & Kenyon, [It's Hard for Neural Networks to Learn the Game of Life](https://arxiv.org/abs/2009.01398) (2020)
- Ahmed & Davis, [It's Much Easier ... with the Right Activation Function](https://arxiv.org/pdf/2606.23587) (2026)
- Gray, [Transformers Can Learn Rules They've Never Seen](https://arxiv.org/html/2603.17019v1) (2026)
