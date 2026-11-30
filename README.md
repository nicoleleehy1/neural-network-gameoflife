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
| `figures/` | the phase 1 and phase 2 plots |
| `llm/` | stage 4: the weight-reading tasks, baselines, OpenRouter runner, and every model answer in `llm/cache/` |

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

# stage 4 (needs OPENROUTER_API_KEY; cached answers are reused, so a rerun is free)
python experiments/stage4_zoo.py            # m = 2 rule zoo; add 4 for the m = 4 zoo
python experiments/stage4_ladder.py         # the size ladder, 305 to 17,425 weights
python -m llm.run --models haiku-5.5        # tasks 1 to 5
python -m llm.run --hard --models haiku-5.5 # disguised weights and the m = 4 zoo
python -m llm.run --ladder --models haiku-5.5

# phases 1 and 2 (local, no API calls)
python experiments/phase1_mechanism.py      # ~20 min
python experiments/phase1_plots.py
python experiments/phase2_fate_pairs.py     # ~1.5 h
python experiments/phase2_plots.py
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

## Stage 4: a controlled weight-reading benchmark

This is a separate experiment from the routes above, and from the
[weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/)
post that prompted it. The question is the same: can a language model tell
what a network does from its raw weights? Here every question has an exact
answer computed from the network, the networks are disguised so they cannot
be recognised by shape, and the same question is asked at sizes from 25 to
17,425 weights.

The networks are the architecture above, trained on six Life-like rules
(B3/S23, B2/S, B23/S, B34/S34, B3/S12345, B3/S012345678) and kept only if they
are exact on all 512 neighbourhoods after rounding to three decimals. The
question shown in every table below is "which of these six rules does this
network run?", multiple choice, chance 1 in 6. Reasoning effort was high for
every model. A timeout here means the answer stopped at the token cap without
reaching a final answer; it is counted separately from a wrong answer.

### The comparison at 2,753 weights

The three disguised 2,753-weight networks for B3/S23, B2/S and B34/S34, same
prompt for every model:

| model | cases | token cap | correct | wrong | timeout | spend |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Astra | 3 | 32,000 | 3 | 0 | 0 | $2.20 |
| Fable 5.2 | 3 | 32,000 | 0 | 0 | 3 | $4.23 |
| Fable 5.2, B3/S23 again | 1 | 64,000 | 0 | 0 | 1 | $2.69 |
| Haiku 5.5, same three | 3 | 64,000 | 0 | 0 | 3 | $0.10 |

Astra's three answers all match the ground truth, and the full tables it
gives (for each centre state and neighbour count, alive or not) are correct
for all three rules. It used 10,206, 16,288 and 15,728 tokens. Each answer
says it evaluated all 512 neighbourhoods in Python and prints the code. There
is no tool trace: the request offered no tools, and the response contains only
a final text answer, so the use of code is what Astra reported, not something
we can see. For scale, evaluating this network on 512 inputs by hand is around
a million multiply-adds.

Fable's four calls and Haiku's three were all still working through the
network by hand when they reached the cap. Doubling Fable's cap on one network
did not change the outcome.

What this supports, and no more: on these three networks, at these caps,
Astra returned correct answers and Fable and Haiku returned none. Three cases
per model cannot give a rate, and the 17,425-weight networks were not run on
either frontier model.

### Smaller networks, in the cases tested

Fable was also given one 865-weight network (B3/S23) at a 32,000-token cap and
named the rule correctly in 29,368 tokens ($1.22). With Haiku's 865-weight
result below, that puts the point where hand-evaluation stops finishing
somewhere between 865 and 2,753 weights for both, in the cases we ran.

### Haiku up the size ladder

One disguised network per rule at each size, 64,000-token cap:

| width | weights | cases | correct | wrong | timeout | mean output tokens | spend |
| --- | --- | --- | --- | --- | --- | --- | --- |
| m=4 | 121 | 6 | 6 | 0 | 0 | 18,058 | (in the $0.19 hard round) |
| m=8 | 305 | 6 | 6 | 0 | 0 | 22,860 | $0.07 |
| m=16 | 865 | 6 | 5 | 0 | 1 | 42,851 | $0.13 |
| m=32 | 2,753 | 6 | 0 | 0 | 6 | 64,000 | $0.20 |
| m=64 | 9,601 | 6 | 1 | 5 | 0 | 27,744 | $0.12 |
| m=88 | 17,425 | 6 | 1 | 5 | 0 | 15,106 | $0.10 |

Its answers say how it does it: it picks neighbourhoods, works the network out
layer by layer, and rules options out. That is running the network rather than
reading it, and it finishes up to about a thousand weights. At 2,753 it tries
the same thing and runs out of room on every case. Past that it stops early,
answers, and lands at chance.

### Disguising the weights

`llm.tasks.disguise` scales every hidden unit's incoming weights by a random
factor between 0.2 and 5 and its outgoing weights by the inverse, then
shuffles the units. The function is unchanged; the recognisable shapes (eight
equal neighbour weights, a zero centre) are gone. On the small networks this
kept Haiku's accuracy and cost it more tokens:

| question (Haiku, 64k cap) | cases | plain | disguised |
| --- | --- | --- | --- |
| name the rule, 53 weights | 11 | 11 correct, 9,512 tokens | 11 correct, 13,084 tokens |
| run a board one step, 53 weights | 4 | 99.6% of cells, 19,047 tokens | 99.6% of cells, 33,202 tokens |
| name the rule, 121 weights | 6 | | 6 correct, 18,058 tokens |

### The small tasks, four setups

On 25 to 53 weight networks, not disguised. Scores are over the calls that
returned; some Opus calls failed for lack of credit and are left out rather
than counted wrong, so the Opus columns give the number of cases in brackets.

| task | haiku-5.5 | glm-5.3 | opus-5.5 high | opus-5.5 low | baseline |
| --- | --- | --- | --- | --- | --- |
| 1. name the rule | 11/11 | 10/11 | 9/10 | 4/5 | chance 1/6, nearest neighbour 0.10, softmax regression 0.05 |
| 2. one step, from weights (cell accuracy) | 0.996 | 0.680 | 1.000 (3) | 0.797 (1) | assume Life 0.797, copy the board 0.645 |
| 2. one step, rule in English | 1.000 | 0.727 | 1.000 (2) | (0) | |
| 3. fate after 20 generations, from weights | 10/12 | 8/12 | 7/7 | 5/5 | assume Life 9/12, always "something else" 5/12 |
| 3. fate, rule in English | 12/12 | 11/12 | 4/4 | 5/5 | |
| 4. describe the first layer (fields right) | 0.98 | 0.98 | 1.00 (1) | 0.98 (3) | |
| 5. write the weights by hand (exact on 512) | 3/3 | 3/3 | not run | not run | |

Answers were capped at 64,000 tokens; GLM ran out on 8% of its calls. The
baselines trained on the weight vectors themselves score at or below chance,
so the rule is not readable off the overall shape of the numbers. Haiku did
nearly as well from weights as from the English rule (10/12 against 12/12 on
fates, 0.996 against 1.000 on boards), which is the control that makes this a
statement about reading weights rather than about simulating Life. Task 5 had
Life written in 25 weights, B34/S34 in 53 and HighLife in 121, each checked on
all 512 neighbourhoods. The one Opus-low answer to task 2 on a non-Life
network gave the Life answer instead, which is the failure the assume-Life
baseline exists to catch, but one answer is not a rate.

### Spend

OpenRouter reports $19.50 of usage against $20.00 of credit (two $10
top-ups) for all of stage 4. In order: $9.17 before the second top-up (Haiku,
GLM, Opus, one $0.25 Fable pilot, the Haiku ladder), then Fable at 2,753
weights $4.23, Astra at 2,753 weights $2.20, and the two Fable follow-ups
$3.91 (865 weights $1.22, the 64k retry $2.69).

| model | spend |
| --- | --- |
| Haiku 5.5 | $1.01 |
| GLM-5.3 | $3.28 |
| Opus 5.5, high | $2.19 |
| Opus 5.5, low | $0.68 |
| Fable 5.2 | $8.39 |
| GPT-6.2 Astra | $2.20 |
| recorded per call | $17.74 |
| not kept | $1.76 |
| account total | $19.50 |

The $1.76 not kept went on answers with no saved record: GLM's first attempts
that ran out of room at a 24,000-token cap and were asked again at 64,000, and
calls cut off by a dropped connection mid-run. The cache keeps only the latest
answer to each prompt, so the text of Fable's 32k attempt at B3/S23, 2,753
weights, was replaced by the 64k retry; its cost and result are in
`results/stage4_ladder_models.json`.

## Phase 1: what the one-step networks learned, on all 512 inputs

A one-step network only ever sees a 3x3 neighbourhood, so the 512 possible
neighbourhoods are every question it can be asked. `life/exhaustive.py` runs
a network on all of them and groups them by (centre, live-neighbour count):
18 groups, 1 to 70 layouts each. Within a group the rule's answer is fixed. A
network that computes the count gives the same activations to every layout in
a group; one that computes some other weighted score can still get every
decision right while its activations move around inside a group. The
measure is the **layout spread** of a unit: the largest range inside any group
divided by the range of the group means. It is 0 for a pure function of the
count. `python experiments/phase1_mechanism.py`, then
`python experiments/phase1_plots.py`; numbers in `results/phase1_*.json`,
figures in `figures/`.

**Every converged network is exact on all 512, but only the 25-weight ones are
pure counters.** All 49 converged Life networks get 512 of 512.

| width | networks | have at least one unit with spread under 0.05 | every live unit under 0.05 | all 512 kept when every unit is replaced by its count-only fit |
| --- | --- | --- | --- | --- |
| m=1 | 3 | 3 | 3 | 3 |
| m=2 | 6 | 5 | 0 | 6 |
| m=3 | 11 | 7 | 0 | 10 |
| m=4 | 13 | 5 | 0 | 7 |
| m=6 | 16 | 6 | 0 | 8 |

At m = 1 both units have spreads of 0.00005 to 0.0008: they are exact functions
of the count (`figures/phase1_m1_all_512.png` shows every one of the 512
activations, the min to max of each group, and the head's decision boundary,
both on the bottleneck and in the plane of the two units). The wider networks
mix: most keep one or more clean counting units, but the rest carry weighted
scores whose value depends on which neighbours are alive, with spreads from
0.1 up to 20 (`figures/phase1_layout_spread.png`). Those still give correct
decisions, because the head only needs the score on the right side of a
threshold. Replacing every unit of a wide network with its best linear fit in
(count, centre) keeps all 512 decisions in 34 of 49 networks and breaks 28 to
140 of them in the other 15, so in those networks the layout-dependent part is
doing work, not noise.

**The proposed explanation reproduces every decision at m = 1.** Each first-
layer unit is either a crowding check, whose input rises with the count and
which switches on at four or more neighbours, or a company check, whose input
falls with the count and which switches on when there are too few. In all
three 25-weight networks they are separate channels, one of each. Replacing
them with the rest of the network frozen:

| seed | crowding alone | company alone | both |
| --- | --- | --- | --- |
| count-only fit, seed 0 | 512, max change in logit 0.011 | 512, 0.068 | 512, 0.068 |
| count-only fit, seed 11 | 512, 0.011 | 512, 0.012 | 512, 0.012 |
| count-only fit, seed 15 | 512, 0.007 | 512, 0.003 | 512, 0.007 |
| textbook, seed 0 | 512, 9.36 | 512, 7.03 | 512, 9.36 |
| textbook, seed 11 | 512, 0.017 | 512, 0.015 | 512, 0.017 |
| textbook, seed 15 | 512, 0.013 | 512, 0.009 | 512, 0.013 |

"Textbook" is `gain * relu(n - 3)` for crowding and `gain * relu(3 - n - c)`
for company, with only the gain fitted. It keeps every decision in all three.
In seeds 11 and 15 the logits barely move. In seed 0 they move by up to 9.4,
still on the right side, because that network's company unit weights the
centre at 0.73 of a neighbour rather than 1, so it sits slightly on for a live
cell with two neighbours and the head absorbs it. The probabilities change by
at most 0.0006.

**HighLife: a frozen Life counter mostly cannot add the six-neighbour birth.**
HighLife (B36/S23) differs from Life only for a dead cell with six
neighbours, 28 of the 512 layouts, so those are scored on their own. Eight
runs per arm, 20,000 steps; the first three arms are route 5's, same seeds,
now kept and tested exhaustively (`figures/phase1_highlife.png`).

| arm | exact on 512 | dead-six right (each run, of 28) | other 484 right (median) |
| --- | --- | --- | --- |
| Life's first layer frozen, m=4 | 1/8 | 28, then 0 in all seven others | 484 |
| random first layer frozen, m=4 | 0/8 | 0 to 4 | 355 |
| from scratch, m=4 | 2/8 | 8 to 28 | 468.5 |
| true-count first layer frozen, m=8 | 8/8 | 28 in all | 484 |
| from scratch, m=8 | 8/8 | 28 in all | 484 |

Seven of the eight frozen-Life-counter runs get everything else right and
still answer every dead-six case exactly as Life would: the counter carries
over, and the head built on it cannot carve out a second birth band at this
width. The true-count oracle is a frozen first layer that is an exact counter,
`relu(n + c/2 - t)` at sixteen thresholds half a step apart; with it, HighLife
is learned in all eight runs, every decision depending on (centre, count)
alone. That shows a count is enough for HighLife given room. It does not
separate count from width, since from-scratch also gets 8/8 at m = 8.

**When the count forms during training.** The twelve route 6 runs again (m = 3,
checkpoints every 250 steps), now scored on all 512 instead of on random
boards (`figures/phase1_forming.png`). Seven runs reach 512 of 512, at steps
4,000 to 8,750. In six of them a unit with layout spread under 0.05 appeared
first, by 250 to 3,000 steps. The seventh, seed 910, the run that learned Life
without a clean counter, reaches 512 at step 6,000 with its most count-like
unit at a spread of 0.24, and ends at 0.21: it gets every decision right with
no unit that is a pure count. One run that never became exact (seed 903)
formed a clean unit anyway. So in these runs a clean counter usually comes
before exactness, but it is neither necessary (910) nor sufficient (903).

## Phase 2: telling apart two boards with the same density

Route 4's classifier reads the live density and little else. This builds a
benchmark where density cannot help and asks whether a model can use the
arrangement instead (`life/pairs.py`, `experiments/phase2_fate_pairs.py`,
numbers in `results/phase2_fate_pairs.json`, figure in
`figures/phase2_fate_pairs.png`).

**Definitions, fixed before training.** 16 x 16 wrapping board; each pattern is
a random arrangement in a 6 x 6 box in the middle. A board's *activity* is the
number of generations before it first returns to a state it has been in
(a still life, an oscillator, or a glider that has come round the wrapped
board), with repeats looked for at every lag up to 128. The cutoff is 1,000
generations; a board with no repeat by then is unresolved. Board A *stays
active longer* than B if its activity is larger; equal activities are a tie;
two unresolved boards are an unresolved pair. Ties and unresolved pairs are
counted and left out of accuracy. No board reached the cutoff, so there are no
unresolved pairs. Median activity is 21 generations (quartiles 8 and 71).

**Pairs and splits.** 3,000 random families. A family is a pattern plus up to
six of its one-cell moves (a live cell moved to an empty neighbouring
square), so each family gives pairs with the same live count where one cell
has moved. A second kind of pair joins two different patterns with the same
live count from the same split. Families whose patterns or moves coincide up
to rotation and reflection are merged before splitting, so near-duplicates
always share a split (70 / 15 / 15 by group). Training uses all eight
rotations and reflections, which do not change activity. The r-pentomino,
its rotations and reflections, and its 26 one-cell moves are kept out of
every split and used only as the final stress test.

| split | one-cell-move pairs (A longer / B longer / tie) | different-pattern pairs (A / B / tie) |
| --- | --- | --- |
| train | 12,624 (5,653 / 5,581 / 1,390) | 1,043 (508 / 502 / 33) |
| val | 2,688 (1,149 / 1,250 / 289) | 217 (116 / 98 / 3) |
| test | 2,688 (1,131 / 1,279 / 278) | 216 (104 / 104 / 8) |
| stress | r-pentomino vs each of 26 moves: 24 / 1 / 1 | |

**Results on held-out pairs.** Pairwise accuracy on decided test pairs (2,618
of them; 95% intervals are about plus or minus 0.02 for all pairs and 0.07 for
the 208 different-pattern pairs). The two new models are the same 6-layer,
16-channel convolutional scorer, trained 10 epochs on the training pairs with
a pairwise logistic loss; "intermediate" is also trained to predict the board
1, 2 and 4 generations ahead. Both see only the starting board at test time.

| model | all test pairs | one-cell move | different pattern | r-pentomino stress (200 = 25 decided pairs x 8 orientations) |
| --- | --- | --- | --- | --- |
| route 4 predictor, as is | 0.506 | 0.500 | 0.572 | 0.30 |
| route 4 hand features, as is | 0.527 | 0.520 | 0.606 | 0.32 |
| hand features, trained on pairs | 0.560 | 0.555 | 0.615 | 0.52 |
| direct, seed 0 | 0.536 | 0.530 | 0.601 | 0.78 |
| direct, seed 1 | 0.529 | 0.521 | 0.615 | 0.61 |
| intermediate, seed 0 | 0.566 | 0.561 | 0.620 | 0.72 |
| intermediate, seed 1 | 0.558 | 0.555 | 0.591 | 0.83 |

What each line supports:

- **The existing predictor is at chance on one-cell moves (0.500).** It was
  trained to read density, and the pairs share it, so this is the route 4
  result made exact.
- **Learning how the board evolves helped, a little.** With the same network,
  data and training, the intermediate model beat the direct one in both seeds
  on test (0.566 and 0.558 against 0.536 and 0.529, about three intervals'
  worth of difference) and on validation (0.547 and 0.549 against 0.541 and
  0.519).
- **It did not beat a simple baseline trained on the same pairs.** Logistic
  regression on the differences of nineteen hand features (density and the
  count of cells in each (state, neighbour count) class) scores 0.560, level
  with the intermediate model. Everything sits between 0.52 and 0.57: from the
  starting board alone, which of two same-density boards lasts longer is
  barely predictable by any of these.
- **The r-pentomino stress test is lopsided and should be read with that in
  mind.** The r-pentomino outlasts 24 of its 25 decided one-cell moves, so
  always picking the r-pentomino scores 0.96. The new models (0.61 to 0.83)
  rank it above most of its moves where the route 4 models (0.30, 0.32) rank
  it below, but none reaches the trivial answer.

**Intervention.** The intermediate model (seed 0) narrowly cleared the best
baseline on test, so the swap test was run on it, on 300 held-out one-cell-move
pairs it gets right. For each, the region is every cell within two squares of
where the two simulations first differ after the start; the model's
activations for board A in that region are written into board B's forward
pass, and B's score is checked against A's. Control: a region of the same
shape at a random place.

| layer | region: B's score moved toward A's | region: pair decision flipped | median share of the A-B gap closed | control: moved toward | control: flipped | control: gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| 3 of 6 | 292 / 300 | 134 | 0.99 | 125 / 300 | 26 | 0.05 |
| 6 of 6 | 292 / 300 | 113 | 0.96 | 191 / 300 | 20 | 0.04 |

The model's preference between the two boards comes from the region where
their futures first diverge, and almost none of it from anywhere else. That is
close to guaranteed for a convolutional network with mean pooling, since away
from the moved cell the two boards' activations are identical. It shows the
model is looking in the right place; it does not show it has learned anything
about what happens there that the hand features have not.

Numbers above come from the matching files in `results/`.

## References

- Springer & Kenyon, [It's Hard for Neural Networks to Learn the Game of Life](https://arxiv.org/abs/2009.01398) (2020)
- Ahmed & Davis, [It's Much Easier ... with the Right Activation Function](https://arxiv.org/pdf/2606.23587) (2026)
- Gray, [Transformers Can Learn Rules They've Never Seen](https://arxiv.org/html/2603.17019v1) (2026)
