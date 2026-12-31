# F502 · Recent kept all 78 name decisions that Full got right

**The ranking missed the winner.** [Plan](../tasks/00490-subword-namecheck.md)
· [Checks](../tasks/00490-subword-namecheck.json)
· [Inputs](../dev/namecheck_panel.py) · [Reader](../dev/namecheck_reader.py)
· [Scores](../dev/namecheck_scores.py) · [Run](../dev/subword_namecheck.py)
· [Tests](../dev/test_subword_namecheck.py) · [CPU audit](../dev/audit502.py)
· Source `f7a5bad3` · `exp/00502`
· [Results](/home/user/data/research/llm-fundamentals/exp_00502/001_namecheck/verified.json)

**Which replacement should we choose?** On 128 stories, Recent
preserved all 78 strict wins of the frozen dense model and added
five. Tree solved the most pairs overall, 84, losing three of
the original wins and gaining nine others. Mean made the most
correct first choices. Time8, the closest imitation on ordinary
text in [F498](../00498-subword-fidelity/README.md), led on
none of these measures.

The location of the clue mattered. Local scored 76 compared
with Full's 78, but failed on every one of the 24 pairs with
a cue beyond its direct view. Recent got 12 of those right.
With an additional 3,072 subwords **between** the cue and the
question, even Full solved zero pairs.

## Exact name decisions

Rebuild [F431](../00431-recsa-distance/README.md)'s 128 matched
stories, two edits apiece, as 4,096-ID prompts. In **Lead**
the extra 3,072 subwords come first. The changed name is
58–367 subwords from the answer query. In **Gap** the same
extra text interrupts the story between the cue and question.
The prompts in a pair differ at a single earlier name ID. Both Gap versions
end in the same 1,024 IDs. The intended resumption after an
unmarked interruption can be ambiguous.

A strict win requires the reader to rank A above B when
the cue says A and B above A when it says B. Ties fail. We also count how often the right name actually wins
among all 10,000 choices. The directional shift is half the
change in the log₂ odds of A over B between the two prompts.
A positive value can leave the same name preferred in both.

Keep [F435](../00435-recsa-length/README.md)'s DenseLong
checkpoint and the [F496](../00496-subword-replay/README.md)
attention operators frozen. Local uses the causal part of the
current block of 128 and the previous block. Recent adds up to four
recent blocks of 32 from beyond the local range, plus summaries
of skipped groups. Mean, Tree and Time8 search up to four branches
at a time by mean key. Mean discards the remaining groups,
Tree keeps one weighted average per skipped group and Time8
uses eight smaller summaries. Each method runs in all four
layers. The router gets no clue or answer annotations.

## Who preserved the same decisions on Lead?

Our first test predicted that Time8 would retain the most
Full wins, followed by Tree, Recent, Mean and Local. A pass
required the right unique winner and at least eight of ten
pairwise orders with lower 95% bound above five. Ties count
as misses. The three leading methods finished in reverse
order, giving **7 of 10 [7, 7]**. The narrow interval makes
sense for these stories. The sets of retained wins are nested.
For example, all 74 wins retained by Time8 are among the 75
retained by Tree, and Recent retained every one.

| Reader | Wins | Kept Full | Lost Full | New vs Full | Kept Local | Lost Local | New vs Local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 78 | 78 | 0 | 0 | 65 | 11 | 13 |
| Local | 76 | 65 | 13 | 11 | 76 | 0 | 0 |
| Recent | 83 | 78 | 0 | 5 | 67 | 9 | 16 |
| Mean | 79 | 70 | 8 | 9 | 70 | 6 | 9 |
| Tree | 84 | 75 | 3 | 9 | 68 | 8 | 16 |
| Time8 | 82 | 74 | 4 | 8 | 68 | 8 | 14 |

For each replacement, two separate checks required at least
90% of Full's wins, or 70.2 pairs, including the paired lower
confidence bound. The first allows newly solved cases to make
up for lost wins. The second requires the same individual
stories to succeed. Margins below are counts above 90% of
Full, recalculated on every draw. Time8 passed on count and
fell just short of a clear result on identity.

| Reader | Win margin | Count | Retention margin | Same pairs |
| --- | ---: | ---: | ---: | ---: |
| Local | 5.8 [−3.1, 15.0] | inconclusive | −5.2 [−11.6, 0.7] | negative |
| Recent | 12.8 [9.1, 17.4] | success | 7.8 [6.7, 8.8] | success |
| Mean | 8.8 [1.0, 16.9] | success | −0.2 [−5.6, 4.5] | negative |
| Tree | 13.8 [7.5, 20.6] | success | 4.8 [1.1, 7.7] | success |
| Time8 | 11.8 [5.4, 18.6] | success | 3.8 [−0.4, 7.2] | inconclusive |

### A clue just outside the local window

As a follow-up diagnostic, group cases by
`LeadQ // 128 - LeadCue // 128` in the saved `names.npz`.
For gaps of zero or one block the answer query can attend
directly to the edited name under Local. With two or
three blocks of separation, the cue could still influence
the answer through several layers. We examined this split
after scoring.

| Reader | Direct for Local, wins / 104 | Outside direct view, wins / 24 | Of Full's 10 outside, retained |
| --- | ---: | ---: | ---: |
| Full | 68 | 10 | 10 |
| Local | 76 | 0 | 0 |
| Recent | 71 | 12 | 10 |
| Mean | 71 | 8 | 5 |
| Tree | 73 | 11 | 7 |
| Time8 | 72 | 10 | 7 |

Recent opens enough additional exact context to see 23 of
those 24 cues directly. For the single remaining case, three
blocks away, Mean and Tree both succeeded and Full missed.
These data alone cannot identify whether a summary, an exact
read or another layer caused a success. Lead offers little
evidence about retrieval over thousands of words.

### First choices and cost

**Top** counts correct first choices among 256 queries.
**Both** counts pairs with two correct first choices.
**Changed** counts all departures from Full's first choice, including switches
between wrong answers. Loss is mean bits for the right name.
KL measures distribution disagreement from Full in bits.

| Reader | Top | Both | Changed | Gained vs Full | Lost vs Full | Gained vs Local | Lost vs Local | Loss | KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 101 | 37 | 0 | 0 | 0 | 15 | 23 | 4.1185 | 0.00000 |
| Local | 109 | 39 | 60 | 23 | 15 | 0 | 0 | 4.3607 | 0.38876 |
| Recent | 105 | 36 | 18 | 7 | 3 | 15 | 19 | 3.9585 | 0.06752 |
| Mean | 116 | 42 | 47 | 23 | 8 | 13 | 6 | 4.0241 | 0.26687 |
| Tree | 109 | 39 | 23 | 10 | 2 | 18 | 18 | 4.0466 | 0.10922 |
| Time8 | 108 | 38 | 21 | 9 | 2 | 17 | 18 | 4.0844 | 0.10542 |

Net changes with paired 95% intervals follow. None of the
improvements in strict wins or first choices over Local had
a lower bound above zero across all 128 pairs.

| Reader | Wins vs Full | Wins vs Local | Top vs Full | Top vs Local |
| --- | ---: | ---: | ---: | ---: |
| Full | 0 [0, 0] | 2 [−8, 11] | 0 [0, 0] | −8 [−21, 5] |
| Local | −2 [−11, 8] | 0 [0, 0] | 8 [−5, 21] | 0 [0, 0] |
| Recent | 5 [1, 10] | 7 [−3, 17] | 4 [−3, 11] | −4 [−16, 8] |
| Mean | 1 [−7, 9] | 3 [−5, 11] | 15 [3, 27] | 7 [−2, 17] |
| Tree | 6 [−1, 13] | 8 [−1, 17] | 8 [0, 16] | 0 [−12, 12] |
| Time8 | 4 [−3, 11] | 6 [−3, 15] | 7 [0, 14] | −1 [−13, 11] |

The other ranking tests were exploratory. The same predicted
order got 8 of 10 [3, 9] comparisons right on total wins,
3 [1, 8] on correct first choices, 8 [7, 10] on agreement with
Full's first choices and 8 [8, 10] on KL. It missed every best
method. Recent came closest to Full on the name questions by
both agreement and KL, and had the lowest name loss.

### Changing the odds

Full moved the odds in the right direction by more than .1 bit
on all 128 stories. All four replacements that read older
context had a larger mean effect than Local with positive
paired lower bounds. This measures sensitivity to a name
change, even if the reader still preferred the wrong answer.

| Reader | Positive | >.1 bit | Median | Mean | Mean minus Local |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 128 | 128 | 6.3763 | 6.5206 [5.9248, 7.1345] | 0.3074 [−0.1947, 0.8381] |
| Local | 105 | 104 | 7.0956 | 6.2131 [5.4813, 6.9344] | 0.0000 [0.0000, 0.0000] |
| Recent | 127 | 127 | 6.5287 | 6.7922 [6.1639, 7.4403] | 0.5791 [0.0929, 1.1024] |
| Mean | 120 | 118 | 7.0804 | 6.8548 [6.1450, 7.5700] | 0.6417 [0.2382, 1.1148] |
| Tree | 125 | 123 | 6.7060 | 6.7321 [6.0718, 7.3902] | 0.5189 [0.0779, 1.0055] |
| Time8 | 126 | 124 | 6.7094 | 6.7292 [6.0617, 7.3928] | 0.5161 [0.0714, 0.9970] |

## Gap failed the prerequisite for a retention test

The changed name now lies 3,130–3,439 IDs from the question.
All six methods scored **0 of 128** strict wins. Full needed
at least 64 before we could interpret a retention comparison.
Its odds still moved in the right direction in 108 cases,
but only three shifts exceeded .1 bit. Local produced exactly
the same logits for both edits. The Gap tables are descriptive.

| Reader | Positive | >.1 bit | Median | Mean | Mean minus Local |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 108 | 3 | 0.0182 | 0.0232 [0.0191, 0.0274] | 0.0232 [0.0191, 0.0274] |
| Local | 0 | 0 | 0.0000 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| Recent | 50 | 0 | −0.0007 | −0.0008 [−0.0014, −0.0003] | −0.0008 [−0.0014, −0.0003] |
| Mean | 60 | 0 | −0.0004 | −0.0007 [−0.0044, 0.0024] | −0.0007 [−0.0044, 0.0024] |
| Tree | 62 | 1 | −0.0001 | 0.0014 [−0.0015, 0.0061] | 0.0014 [−0.0015, 0.0061] |
| Time8 | 65 | 1 | 0.0002 | 0.0020 [−0.0008, 0.0062] | 0.0020 [−0.0008, 0.0062] |

| Reader | Top | Both | Changed | Gained vs Full | Lost vs Full | Gained vs Local | Lost vs Local | Loss | KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 16 | 0 | 0 | 0 | 0 | 2 | 3 | 10.7939 | 0.00000 |
| Local | 17 | 0 | 62 | 3 | 2 | 0 | 0 | 10.7440 | 0.30002 |
| Recent | 16 | 0 | 38 | 2 | 2 | 2 | 3 | 10.7110 | 0.06891 |
| Mean | 17 | 0 | 62 | 2 | 1 | 2 | 2 | 10.6728 | 0.19469 |
| Tree | 15 | 0 | 48 | 1 | 2 | 1 | 3 | 10.6892 | 0.08880 |
| Time8 | 14 | 0 | 48 | 1 | 3 | 0 | 3 | 10.7410 | 0.08410 |

| Reader | Wins vs Full | Wins vs Local | Top vs Full | Top vs Local |
| --- | ---: | ---: | ---: | ---: |
| Full | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | −1 [−5, 3] |
| Local | 0 [0, 0] | 0 [0, 0] | 1 [−3, 5] | 0 [0, 0] |
| Recent | 0 [0, 0] | 0 [0, 0] | 0 [−4, 4] | −1 [−5, 3] |
| Mean | 0 [0, 0] | 0 [0, 0] | 1 [−2, 4] | 0 [−4, 4] |
| Tree | 0 [0, 0] | 0 [0, 0] | −1 [−4, 2] | −2 [−6, 2] |
| Time8 | 0 [0, 0] | 0 [0, 0] | −2 [−6, 2] | −3 [−7, 0] |

## What to try next

Use the exact cue positions to vary how far a reader must
reach. Test a distance just beyond Local's entire four-layer
reach, over 639 IDs. Require Full to solve enough pairs there
first. Otherwise use a stronger reader or a clearer resumption
signal. These particular open stories have been studied
repeatedly. A claim about new stories would require a separate
panel.

## Work and checks

Each of six policies ran 512 prompts, covering both placements
and both edits. This totals 12,582,912 model positions and
201,326,592 attention head queries. Only each prompt's final
answer query needs an output distribution. There were 3,072
readouts, or 30,720,000 logits, plus fresh replay.

Over all query positions, average logical reads per head
were 2,048.5 for Full, 188.5 for Local, 322.09 for Recent,
336.47 for Mean, 350.06 for Tree and 445.22 for Time8. These
include F496's required comparison probes and summaries.
We count a comparison probe only for nodes that actually
compete for a limited slot. The vectorized implementation
also touches padded slots and keys at levels where everything
fits. These numbers exclude tree construction, storage and
other operations. We did not measure elapsed speed.

Use the [Makefile](Makefile) with the F146 cache, pinned
archives, a fresh OUT and GPU 1 in PCI order. Run
`make test preflight`, inspect the controls and admit before
`make run verify`. The [archive](/home/user/data/research/llm-fundamentals/exp_00502/001_namecheck/)
includes complete prompts, all query logits, both name scores,
choices, pair identities, intervals and work counters. No
training, new policies, additional stories or closed data.

We used FP32 on the 4090 with TF32 disabled and normalized
the final logits in FP64. Against the 3090 control, all first
choices agreed on the first F496 report row. The
largest absolute loss difference was .00002339 bits, under
.0001. Four prompts run together with independent heads.
Against original singleton inference the largest checked
logit change was .00001693, under .002 with all six first
choices unchanged. Altering the answer and every later token
left all checked query logits unchanged. The Full Lead
control reproduced [F499](../00499-recsa-swap/README.md)'s
78 strict wins.

A synthetic case exposed rounding at exactly 90% retention.
The qualified implementation counts integer tenths before
dividing. All confidence intervals resample complete stories
5,000 times within the three original groups of 32, 32 and 64,
seed 5021. Edits, methods and placements stay paired.

After scoring, we also compared the independently verified
[F499 archive](/home/user/data/research/llm-fundamentals/exp_00499/001_swap/outputs.npz)
with the Lead inputs and Full output. Both runs agreed on all
prompts, name IDs, offsets, story IDs, 256 first choices and
128 strict decisions. The largest absolute difference in
the 512 log probabilities of the name alternatives was
.00002157 bits.

A fresh process scored all 3,072 prompts in reverse order.
The full logits and all other arrays matched exactly. The
CPU audit reconstructed placements and independently derived
the probabilities, edits, paired results, work and decisions.
Both development suites passed.
