# F00103 · Can several weak writers produce a meaningful continuation?

**Complete · 27 December 2026** · Source `exp/00103` (`fa3b3621`) · [Plan](../tasks/00091-writing-tree.md) · [Reproduce](Makefile)

**The tree changed writers often. Those changes did little for prediction.**
Reconsidering the winner every character produced 3,134 switches on 100
prompts. The tree had no clear advantage over checking every 16 characters
or keeping the initial winner. Masked readers found an understandable thought
in just 3 of its 100 samples. Averaging the top two distributions improved
prediction on real text. Simply averaging both children before the second
split scored slightly better still. Stop at four leaves.

[Explore the writing and switch maps](/home/user/data/research/llm-fundamentals/exp_00103/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00103/summary.json) · [Writing scores](/home/user/data/research/llm-fundamentals/exp_00103/metrics.json) · [Masked readings](/home/user/data/research/llm-fundamentals/exp_00103/ratings.json)

## How often did the writer change?

Each prompt received 128 new characters. On the first character choose a writer.
On each eligible subsequent character, ask again and keep the current winner
if it still wins. The competition scores the preceding 32 characters starting
with the character before them. Writers condition their next character on the
full trailing 128. All weights remain fixed during generation. The router can
only see past text, including the writers' own output.

| Policy | Changes / opportunities | Prompts with changes | Mean run | Median run |
|---|---:|---:|---:|---:|
| Tree, fixed after prompt | 0 / 0 | 0 | 128 | 128 |
| Tree, every 16 | 284 / 700 | 96 | 33.33 | 32 |
| **Tree, every character** | **3,134 / 12,700** | **100** | **3.96** | **2** |
| Tree, mix two | 3,580 / 12,700 | 100 | 3.48 | 2 |
| Flat, every character | 3,707 / 12,700 | 100 | 3.36 | 1 |
| Pair, every character | 2,023 / 12,700 | 100 | 6.03 | 2 |

Runs count characters, including spaces and punctuation. Mix tracks the
highest-ranked writer even though two contribute. In the primary arm 1,256
changes crossed between pairs. The four children wrote 3,634, 3,650, 3,286
and 2,230 characters. Changes remained common in the first and second halves
(25.0% and 24.4%). Each prompt changed writers 9–58 times.

An exploratory check found 1,741 changes between consecutive letters (24.2%
of 7,204 such positions). At other positions 1,393 of 5,496 changed (25.3%).
There was little evidence that the writers waited for a word boundary.

## Did reconsidering help?

On the same 100 prompts, score the next real character, then reveal it and
repeat. This keeps **all histories identical** across policies. Lower bits
per character (BPC) are better. The last column is measured separately on
the freely generated samples and counts complete alphabetic tokens found
in the training vocabulary, ignoring case.

| Policy | Real BPC | Known words in samples |
|---|---:|---:|
| Small single, continued | 2.85791 | 74.7% |
| Pair, every character | 2.86862 | 71.8% |
| Pair, average both | **2.84469** | 71.9% |
| Tree, fixed | 2.89068 | 72.5% |
| Tree, every 16 | 2.88913 | 74.1% |
| **Tree, every character** | **2.88497** | **72.7%** |
| Tree, same schedules on other prompts | 2.89190 | 72.5% |
| Tree, average top two | 2.84888 | 71.8% |
| Flat, every character | 2.89279 | 71.9% |
| Flat, average top two | 2.84913 | 70.3% |
| Larger single, continued | 2.58276 | 94.5% |
| Genuine continuations | — | 91.3% |

The primary tree's differences from fixed, every 16 and shuffled were
−0.00571, −0.00416 and −0.00694 BPC. All three paired 95% intervals
include zero. Against the same tree averaging the best two, choosing just
one cost 0.03608 [0.02882, 0.04387]. Against the small single it cost
0.02706 [0.01677, 0.03766]. In an exploratory comparison the averaged
pair gained 0.01322 [0.00623, 0.02058] over the small single. Its advantage
over Tree mix was uncertain. Use 4,000 paired bootstrap resamples of
prompts. These intervals describe the prompt set conditional on one trained
system. Adjacent passages can be related. There are many comparisons.

**What did the new winner buy at the instant of a switch?** On real text
the tree changed 3,574 times. The new writer assigned more probability to
the actual next character than the previous one 1,811 times (50.7%), saving
0.00824 bits per switch on average. In 274 changes the selector excluded
the previous writer. In the other 3,300 it remained eligible. Fixed measures
the longer-term effect of sticking with a writer. A sampled continuation has
no corresponding known correct next character.

No generated passage contained a 48-character training match. The longest
match among all 26 conditions was 28. Only one repeated 12-character window
occurred across the generated passages, in Pair every 16. The larger writer
used more familiar vocabulary than the real passages.

## Could a reader understand the samples?

Three fresh AI readers each saw a different block of 33 or 34 prompts.
Across two masked packets per reader they judged 1,400 passages in randomized
order without model names, including genuine endings. Each saw the final
80 characters of two possible prompts and one 128-character continuation.
Use the [rubric](rubric.md). A single paraphrasable thought counts even if
surrounded by nonsense. Continuity requires a connected idea across at least
two clauses, lines or turns. One rating per passage, no human ratings.

| Condition | Grammatical clause / 100 | Thought / 100 | Relevant / 100 | Continuity / 100 |
|---|---:|---:|---:|---:|
| Small single | 8 | 6 | 1 | 0 |
| Pair, every character | 11 | 9 | 0 | 0 |
| Tree, fixed | 10 | 7 | 0 | 0 |
| Tree, every 16 | 12 | 9 | 0 | 0 |
| **Tree, every character** | **8** | **3** | **0** | **0** |
| Tree, mix two | 6 | 4 | 0 | 0 |
| Tree, shuffled | 9 | 5 | 0 | 0 |
| Flat, every character | 4 | 5 | 0 | 0 |
| Leaf 0 alone | 4 | 5 | 0 | 0 |
| Leaf 1 alone | 9 | 7 | 0 | 0 |
| Leaf 2 alone | 19 | 10 | 0 | 0 |
| Leaf 3 alone | 14 | 12 | 0 | 0 |
| Larger single | 50 | 45 | 2 | 1 |
| Genuine endings | 100 | 100 | 100 | 100 |

The primary arm's thought rate minus the small single was −3 percentage
points [−9, +3], versus fixed −4 [−10, +1] and versus every 16 −6 [−12, 0].
No evidence for a gain. The larger single did substantially better but
rarely maintained a thought. These are noisy judgments and the same reader
saw recurring prompts. The conclusions concern short passages only.

The following is the start of the first sample with a positive meaning
rating for Tree every character (prompt 26). It shows how little can qualify.

> to ame vereighan the im,\
> And besed wick'd a prount? Thy sword you worke\
> Pray count my ighth of and frengring one.

### A shortcut in matching prompts

Discard the original prompt-choice accuracy as evidence for context.
The primary arm got 85/100 right, yet an [exploratory check](../dev/verse_audit.py)
that treats prompts as opaque identifiers scored **96%**. Among other trials
mentioning either candidate prompt, find the continuation with the most
characters equal at the same positions. Choose the associated prompt and
give half credit for ties. Shared sampling draws made different versions
recognizable. This shows an available shortcut. It cannot tell us whether
readers used it. Treat the related relevance grades cautiously.

In a [separate follow-up](../dev/verse_match.py), three new masked readers
each saw every prompt **once**. For each pair, both prompts ended at the same
type of delimiter. Both endings came from the same system in random order.
Readers matched the two endings to the two prompts. Rotate the three systems
across readers to test all 50 pairs per system. Tree every character matched
36/50, the larger single 40/50 and genuine endings 50/50. Chance is 25/50.
This different task allows local syntax, punctuation, speaker names and
familiar quotations to help. It does not establish semantic continuity.

## Size calibration and growth

Use the [F1](../00001-karpathy-gpt-local/README.md) corpus with 65 characters
and F1-style [two-block GPTs](../dev/verse_model.py) with four heads, 128
learned positions and untied embeddings. Each row contains one initial
character and 128 targets. To compare growth stages, select from the first
32 targets and score the next 96 given true history with that writer held
fixed. This is a separate open test of 384 windows (36,864 scored targets).
The rolling results above use a different 100 prompts and always start with
128 characters of context.

| Width | Parameters | 2M | 4M | 8M | 16M targets |
|---:|---:|---:|---:|---:|---:|
| 32 | 33,601 | 3.65057 | 3.47875 | 3.18022 | 2.95483 |
| 48 | 68,801 | 3.52527 | 3.23884 | 2.97934 | 2.85449 |
| 64 | 116,289 | 3.44306 | 3.13925 | 2.90457 | 2.79184 |
| 96 | 248,129 | 3.20024 | 2.88501 | 2.74791 | 2.66685 |
| 136 | 482,049 | 3.01085 | 2.78026 | 2.64940 | 2.58265 |

Every size improved in the last doubling. We did not establish a minimum
size capable of meaningful writing. The 68,801-parameter model was chosen
beforehand as a weak but trainable candidate.

| At matched total exposure | 24M | 32M | Training rows won per model in final 8M |
|---|---:|---:|---|
| Small single | 2.82121 | 2.82197 | 62,500 |
| Larger single | 2.56011 | 2.56740 | 62,500 |
| Pair | 2.84249 | 2.83275 | 32,040 / 30,460 |
| Four directly competing, Flat | from Pair | 2.85044 | 15,230 / 17,088 / 10,175 / 20,007 |
| Four with selective eligibility, Tree | from Pair | 2.84711 | 16,589 / 16,434 / 17,427 / 12,050 |

Tree cost 0.02513 BPC more than the small single and 0.01436 more than
Pair. The required gain over each was 0.03. Its 0.00333 advantage over Flat
was uncertain. Allowing all Tree children to compete at test changed 75 of
384 choices and moved loss to 2.84680. Even removing this restriction left a
gap. Training one smaller model on the same stream was enough to beat both.

| Tree child | Open wins | Sibling loss minus own on those continuations |
|---|---:|---:|
| 0 | 107 | −0.00799 |
| 1 | 84 | +0.01315 |
| 2 | 111 | +0.02821 |
| 3 | 82 | −0.01167 |

Neither pair met the two-way specialization requirement. In each pair the
same child did better on average regardless of who won the prefix. In
[F101](../00101-frozen-tree/README.md) both siblings had distinct advantages
with two sources and an artificial spelling change. This single-source
experiment changed model size, training and input representation too.

## What was held constant?

- Split 1,115,394 characters at 892,315 and 1,003,854. Development and open
  loss windows and the separate writing windows are disjoint. Exclude any
  window with a 48-character match to training. Keep the closed exam sealed.
  Use 50 prompts ending in a space and 50 ending in a newline. A positional
  split can change the mix of speakers and plays.
- Seed 2701. Identical row offsets drawn with replacement from training, seed
  2931. This is repeated exposure to a small corpus. Each batch contains 25
  rows. AdamW at 0.001 for 5,000 updates, then 0.0003 for the next 5,000.
  Each row trains only its winning writer on all 128 targets. Average losses
  within the rows won by each writer. Idle writers skip optimizer steps.
  Matching targets leaves differences in batch size per model and number of
  optimizer updates. In the last stage Tree took 9,929 writer updates against
  2,500 for the small single and 9,949 for Flat.
- [Fork](../dev/verse_growth.py) at 16M and 24M. Keep frozen ancestors. Give
  siblings independent copies of the optimizer and opposite perturbations of
  0.1% of each tensor's norm. Flat starts with the same four children.
  Fit the [F102](../00102-flexible-routing/README.md) transition rule to 3,072
  earlier nonoverlapping training prefixes scored by the frozen 24M pair.
  Use another 1,024 to calibrate the 25th percentile gap, 0.092985 BPC.
  A larger gap admits just the preferred pair. The selector stays fixed.
- [Generation](../dev/verse_write.py) uses temperature 0.8, seed 2934,
  inverse CDF and matched uniform draws by prompt and position. Mix averages
  probabilities after temperature. Real forecasts use temperature one.
  Shuffle replays the primary schedule from a different row, separately for
  real and generated histories, retaining the exact writer counts.
- Training used both GPUs in PCI order. Widths 48, 32, 64, continued singles,
  continued pair and Flat used the RTX 3090. Widths 136, 96, the first split
  and Tree used the RTX 4090. Different training hardware can contribute
  numerical variation. All writing comparisons used the 4090.

## Storage, execution and next test

Seven small networks store 481,607 weights versus 482,049 in the larger single.
The frozen ancestors can stay offline after calibration. Four deployed leaves
need 1,100,816 bytes in FP32. The dense 65-symbol transition tables add
**2,230,800 bytes** plus the threshold. The table alone exceeds the large
model's 1,928,196 weight bytes. Four trainable leaves add 2,201,632 bytes for
the two moment arrays, excluding clocks.

Tree admitted 2.456 candidates per training row in the last stage. During
primary generation it admitted all four on 4,425 of 12,800 decisions, or
34,450 eligible prefix scores in total. The audit implementation evaluated
all four at every check and masked eligibility. It also ran all four full
forecasts on each character. This comparison establishes no speedup.

**Next proposed check.** Investigate the two-writer average before another
split. Compare it with one writer calibrated on development text and two
writers trained on randomly assigned rows with equal counts. This can
separate ordinary averaging and confidence correction from a benefit of
competitive training. Require a writing gain as well as lower prediction
loss. Learned messages between levels remain a separate proposal.

## Reproduction and checks

Use the [topic environment](../CLAUDE.md) and a new output directory.
The [driver](../dev/verse.py) expects two CUDA devices in PCI order. See the
[model tests](../dev/test_verse.py) and [measurement tests](../dev/test_verse_metrics.py).
Run each stage in order from this directory.

```sh
export OUT=/tmp/f103-reproduction
make test
make sizes
make grow
make write
make score
make match
make verify
make page
```

For the subjective readings, give only the [rubric](rubric.md) and the
corresponding two packets in `blind/` to each fresh reader. Put five-character
responses in matching `.ratings` files. For `match/readerN.txt`, show only
that packet to a new reader. Each row gives prompts A and B followed by
endings X and Y. Record A or B for the prompt that X continues. Run
`make ratings match_scores verify page` to include the judgments. The original
[archive](/home/user/data/research/llm-fundamentals/exp_00103/) contains the
readings. Reuse them only on identical packets. Fresh judgments can vary.

[Automated measures](../dev/verse_metrics.py) · [Paired comparisons](../dev/verse_summary.py) · [Independent CPU verifier](../dev/verse_verify.py) · [Viewer](../dev/verse_page.py)

All 11 unit tests and the topic CUDA suites passed. The CPU verifier checked
splits, test losses, update clocks, starting splits, all routing and sampling
records, selected logits in double precision, all 1,400 ratings and the
150 fresh matches. Repeating preparation, all 26 writing conditions and
scoring from saved weights reproduced the arrays, texts and packets exactly.
Training itself used one seed and was not repeated.
