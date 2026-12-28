# F00112 · How much evidence should an updated child need to answer?

**Complete · 28 December 2026** · Source `exp/00112` (`f2a2d3ab`) · [Plan](../tasks/00100-guarded-access.md) · [Scoring](../dev/guarded_score.py) · [Reproduce](Makefile)

**Two bits helped in both orders and missed the retention target in
both.** On fresh stories with i and o exchanged, requiring two extra
bits of evidence reduced the worst loss increase from 0.05235 to
0.03865 in SG and from 0.05239 to 0.04312 in GS. Each old skill had
to stay within +0.03 bits per character.

**Keeping both forecasts active passed.** Updating their relative
weights after each observed character held the largest old loss increase
to 0.01042 and saved 0.53000 and 0.53735 on new stories. This diagnostic
used 53% more neural forecasts under the counting convention below.
A constant average cost just as much and missed by a wide margin.

[Explore every probe and interval](/home/user/data/research/llm-fundamentals/exp_00112/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00112/summary.json) · [Forecasts and audit logs](/home/user/data/research/llm-fundamentals/exp_00112/)

## The decision at character 32

[F111](../00111-one-learner/README.md) kept four original predictors
and let four working copies compete for 64 updates on H, GPT-3.5
TinyStories. Most then gave the busiest copy all 65,472 subsequent
updates. Least did the same for the least practiced copy.
In prior order SG, Shakespeare then GPT-4 stories, counts were
0, 5, 56 and 3. In GS they were 0, 11, 1 and 52.
This selects G0 and G1 for Most, and S0 in both for Least, in slot
order S0, S1, G0, G1.

We froze those final states. For **Original**, [F102’s Table 25](../00102-flexible-routing/README.md)
offers two or four originals. Choose the one with least cumulative log
loss over 32 targets, first index on ties. **Current** makes the same
choice among the four updated children from [F109](../00109-long-absence/README.md).
**Alone** always uses the single challenger.

The challenger may enter regardless of which pair Table offered. Its
advantage is the best eligible original’s loss minus its own, summed
over those 32 targets in bits. **Guard** accepts the challenger only
above +2 bits, a fixed four-to-one preference for the originals.
**Plain** uses zero, as in F111. **Loose** reverses the preference
to −2. All three use the same number of forecasts. We score only
the next 96 targets using actual preceding characters. No spelling,
source or continuation labels enter this choice.

**Half** and **Adaptive** use both the best eligible original and the
challenger throughout the suffix. Both start at equal weights, with
no prefix advantage carried forward. Half averages the probabilities
at each character. Adaptive updates the two weights by the respective
likelihoods of the observed target, normalizes, and uses those weights
for the next prediction. There are no transitions between experts.

## Primary result on F111 Most

The [decision](../tasks/00100-guarded-access.md) was committed before
F111 results. In each order on both development and fresh passages,
Guard had to gain at least 0.03 over Original on H, stay within +0.03
of Current on H and keep **each** old probe within +0.03 of Original.
Fresh passages were held out from the design of this rule. The
development set includes the earlier examples that motivated it.

Fresh losses in bits per character. H gain is Original minus the rule.
H vs Current and worst old are the rule minus their respective
references. Positive differences in those columns cost more.

| Order | Rule | H loss | H gain | H vs Current | Worst old | Probe |
|---|---|---:|---:|---:|---:|---|
| SG | Original | 2.12200 | 0 | +0.45357 | 0 | All |
| SG | Current | 1.66843 | 0.45357 | 0 | +0.66328 | G i/o |
| SG | Alone | 1.58167 | 0.54032 | −0.08676 | +1.78908 | S i/o |
| SG | Plain | 1.60013 | 0.52187 | −0.06830 | +0.05235 | G i/o |
| SG | **Guard** | **1.61240** | **0.50960** | **−0.05603** | **+0.03865** | G i/o |
| SG | Loose | 1.59496 | 0.52704 | −0.07347 | +0.06998 | G i/o |
| SG | Half | 1.70338 | 0.41862 | +0.03495 | +0.19949 | S i/o |
| SG | Adaptive | 1.59200 | 0.53000 | −0.07643 | +0.01042 | S i/o |
| GS | Original | 2.11128 | 0 | +0.45633 | 0 | All |
| GS | Current | 1.65495 | 0.45633 | 0 | +0.80164 | G i/o |
| GS | Alone | 1.56365 | 0.54763 | −0.09130 | +1.86028 | S i/o |
| GS | Plain | 1.58321 | 0.52807 | −0.07174 | +0.05239 | G i/o |
| GS | **Guard** | **1.59913** | **0.51216** | **−0.05583** | **+0.04312** | G i/o |
| GS | Loose | 1.57750 | 0.53378 | −0.07745 | +0.06445 | G i/o |
| GS | Half | 1.68661 | 0.42467 | +0.03166 | +0.20274 | S i/o |
| GS | Adaptive | 1.57394 | 0.53735 | −0.08102 | +0.01042 | S i/o |

Guard met the separate test for a consistent reduction in the worst
old loss. It beat both Plain and Loose on that measure in both orders
while yielding only 0.01227 and 0.01591 to Plain on H. The primary
test still failed. Adaptive was the only rule to clear all gates.

## The tradeoff on individual passages

Each fresh row has 1,024 examples. S and G are Shakespeare and GPT-4
TinyStories. The i/o rows exchange those letters on the same examples.
Wins count challenger assignments. Changes are all cases where Guard
retained the original despite a Plain win for the challenger. Intervals
are exploratory 95% paired percentile intervals for the change from
Original.

| Order | Probe | Plain wins | Guard wins | Changes | Guard vs Original | 95% interval |
|---|---|---:|---:|---:|---:|---|
| SG | S | 52 | 42 | 10 | +0.01732 | [+0.01059, +0.02511] |
| SG | S i/o | 2 | 1 | 1 | +0.00088 | [0, +0.00264] |
| SG | G | 823 | 747 | 76 | −0.25273 | [−0.26827, −0.23745] |
| SG | G i/o | 58 | 44 | 14 | +0.03865 | [+0.02598, +0.05228] |
| SG | H | 987 | 962 | 25 | −0.50960 | [−0.52565, −0.49459] |
| GS | S | 53 | 39 | 14 | +0.01841 | [+0.01122, +0.02635] |
| GS | S i/o | 3 | 1 | 2 | +0.00171 | [0, +0.00514] |
| GS | G | 801 | 735 | 66 | −0.25789 | [−0.27419, −0.24229] |
| GS | G i/o | 54 | 45 | 9 | +0.04312 | [+0.02954, +0.05785] |
| GS | H | 984 | 952 | 32 | −0.51216 | [−0.52755, −0.49580] |

Every change on G i/o helped, saving 0.01370 [0.00635, 0.02275] in
SG and 0.00926 [0.00320, 0.01677] in GS on average across that probe.
Yet **44 remaining wins hurt in each order**, out of 44 and 45.
The median prefix advantages among accepted challengers there were
7.68 and 7.99 bits. A convincing prefix win could precede a poor
continuation. Both intervals against Original include the 0.03
boundary, so the point estimates settle the fixed test more clearly
than they settle the size of the population effect.

Every reversed H win hurt. The average penalty against Plain on H was
0.01227 [0.00729, 0.01797] and 0.01591 [0.01010, 0.02246]. On G,
69 of 76 changes and 61 of 66 changes hurt. Guard retained a large
advantage over Original there.

## Development and transfer controls

Development uses 512 examples per row except for the two 256-example
retention probes from F64. Numbers are changes from Original.

| F111 Most | S | S i/o | G | G i/o | End S | End G | H |
|---|---:|---:|---:|---:|---:|---:|---:|
| SG Guard | +0.01491 | +0.00298 | −0.23212 | +0.03278 | +0.01820 | −0.21206 | −0.50317 |
| GS Guard | +0.02000 | +0.00219 | −0.23296 | +0.02232 | +0.02429 | −0.19492 | −0.51809 |

**Retro** offers [F110’s Most](../00110-one-challenger/README.md),
where all four children continued to compete for updates. On the
specific SG G i/o passages behind this proposal, Guard cut challenger
wins from 16 to 12 and the loss increase from 0.03453 to 0.02406.
This would have passed the two development orders. The apparent
solution failed on fresh passages under every challenger history.

| Challenger | Order | Guard worst old, development | Guard worst old, fresh | Guard H gain, fresh | Adaptive H gain, fresh |
|---|---|---:|---:|---:|---:|
| F111 Most | SG | +0.03278 | +0.03865 | 0.50960 | 0.53000 |
| F111 Most | GS | +0.02429 | +0.04312 | 0.51216 | 0.53735 |
| F111 Least | SG | +0.02565 | +0.03467 | 0.46549 | 0.49577 |
| F111 Least | GS | +0.02822 | +0.03987 | 0.51795 | 0.54302 |
| Retro | SG | +0.02406 | +0.03514 | 0.45801 | 0.48982 |
| Retro | GS | +0.01949 | +0.03476 | 0.45933 | 0.49803 |

Adaptive passed both sets in both orders for all three challengers.
Most’s H advantage over Least reversed between orders. These data
give no reason to attribute Adaptive’s success to early update counts.

## Why the bound holds and what it costs

Let A and B be the two fixed experts’ probabilities for the whole
96-character continuation, each conditioned on the actual past.
Multiplying the Adaptive forecasts telescopes to (A + B)/2. This is
at least half of either expert’s probability. Adaptive therefore costs
at most **one extra bit on the whole suffix**, or 1/96 bits per
character, above the better of the two. Because Original is always one
of them, old-skill retention at +0.03 follows by construction. H quality
relative to Current is an empirical result. Half averages probabilities
anew each character and lacks this whole-suffix guarantee.

The hard rules keep five sets of 562,176 FP32 weights, 11,243,520 bytes
plus a 326,592-byte table. Both mixtures keep the same weights. We count
32 forecasts per candidate and one full 128-target pass per predictor
used for the suffix, including re-reading its prefix. All five-way
comparisons pay for the same challenger prefix. On fresh passages this
gives 17,950 and 17,986 candidate prefixes, plus 5,120 or 10,240 full
passes. The hard rules use 240.19 and 240.41 target forecasts per
excerpt. Half and Adaptive use 368.19 and 368.41. These are modeled
inference costs. The experiment stored all ten models’ losses once for
reuse across comparisons. It performed no training.

**Next test.** Stop evaluating the weaker forecast when posterior odds
become decisive. Compare against stopping after a fixed number of
characters, measure the loss of protection relative to full Adaptive,
and count both cached and re-read prefixes. Use new held-out passages.

## Evidence and reproduction

- Seed 2701 and two prior training orders. The [sampler](../dev/guarded_text.py)
  used seed 2944, Gutenberg 100 on the F101 grid and distinct records in
  TinyStories data06. It rejected 48-character matches within a passage,
  across fresh samples and against F64, F101, F102, F107 and F109 history.
  History or earlier selections rejected 552 S, 47 G and 187 H candidates.
  Rejecting matches between paired spellings removed a further 11 S and
  18 G. This favors passages with fewer long stretches untouched by the
  exchange. The 5,120 presentations represent 3,072 bases.
- Intervals resample passages 4,000 times per probe with seed 2945 and
  common draws across methods, orders and paired spellings. They exclude
  training variation and have no adjustment for multiple probes. No
  threshold search or closed exam. The result concerns access to fixed
  weights after training. It says nothing about credit assignment
  during online learning or later adaptation.
- [Frozen inference](../dev/guarded_access.py) read the original development
  forecasts and computed fresh losses on an RTX 3090 for SG and RTX 4090
  for GS. [Independent CPU verification](../dev/verify_guarded.py) rebuilt
  samples, masks, all hard decisions, mixture scores, costs, intervals
  and verdicts. It checked all 20 frozen states, matched the relevant
  F109–F111 controls and checked 61,440 sampled target forecasts using
  double precision. [Audit log](/home/user/data/research/llm-fundamentals/exp_00112/audit.log).
- All 12 [tests](../dev/test_guarded_access.py) passed before and after.
  Repeating with separately trained F109 and F111 reproductions gave
  byte-identical inputs, raw loss archives, decisions, scores and
  [viewer](../dev/guarded_page.html.in).
  [Repeat comparison](/home/user/data/research/llm-fundamentals/exp_00112/compare.log) ·
  [Source hashes](/home/user/data/research/llm-fundamentals/exp_00112/source.sha256).

From this directory, use the earlier archived inputs and a new output
directory. For the independent repeat, point `BASE` and `SINGLE` at the
matching reproduced F109 and F111 directories.

```sh
export OUT="$(mktemp -d)"
make -j2 run
make score verify page
make test
# After repeating the commands in another directory, compare the two.
make compare REPEAT=/path/to/repeat
```
