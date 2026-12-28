# F00109 · Can a sparse selector preserve skills during a long absence?

**Complete · 28 December 2026** · Source `exp/00109` (`75e451f0`) · [Plan](../tasks/00097-long-absence.md) · [Training](../dev/absence_train.py) · [Reproduce](Makefile)

**Both policies learned new stories. Both lost four of the six old
tests in each order.** After 65,536 stories from another generator,
the new test improved by 0.455–0.467 bits per character across four
runs. Ordinary stories from the old generator also improved. Both
Shakespeare tests and both spelling changes deteriorated. The
largest losses were 0.529–0.798 against a limit of 0.03.

[Explore both orders and all four children](/home/user/data/research/llm-fundamentals/exp_00109/001_absence/comparison.html) · [Scores and gates](/home/user/data/research/llm-fundamentals/exp_00109/001_absence/summary.json) · [Checkpoints and assignment records](/home/user/data/research/llm-fundamentals/exp_00109/001_absence/)

## When did the answer change?

At 256 updates every run passed both acquisition and retention.
By 1,024 every run violated at least one retention limit. The
trajectory matters. Even the two ordinary old story tests initially
got worse in all four runs. By 16,384 they were better than at
the start. The spelling changes went in the opposite direction.

In the viewer choose **Stories first**, **Table** for both
decisions, **4,096** and **Shakespeare**. Child S1 received 569
updates on new stories. Its Shakespeare loss rose by about 0.219.
Holding the original winners on all 512 Shakespeare passages still
cost 0.206 of the 0.225 increase. At the last checkpoint keeping
the original choices costs even more than selecting afresh.
Reconsidering winners repaired some damage. It could not recover
what those predictors had lost.

## What the learners saw

[F107](../00107-learning-routes/README.md) let all four skills
stay in practice. For each prior order start from its final Table
children, including AdamW moments and clocks. SG learned Shakespeare
then stories before splitting and GS reversed that order. Both
orders use seed 2701. The two arms in each order begin identically.

- **Free** always invites all four children.
- **Table** starts with the two favored by F102's character tables.
  Invite all four if the tables' gap falls within the threshold
  calibrated on earlier practice. Freeze the tables and cutoffs.

[Build the stream](../dev/absence_text.py) using one random offset
per eligible story from shards data04 and data05, with seed 2941.
Reject an excerpt if it repeats a 48-character sequence from the
earlier F64 lineage, F101, F102, F107 or another accepted excerpt.
[This excluded 9,609 candidates](/home/user/data/research/llm-fundamentals/exp_00109/data.log).
Shuffle the 66,048 remaining excerpts, use 65,536 once each for
practice and hold out 512. This excludes exact long matches. G
and H can share vocabulary, short phrases and story structure.

The [training loop](../dev/absence_train.py) gives every excerpt
a fresh context. From one starting character predict 32 targets
using the actual preceding characters. Choose the lowest cumulative
loss among the invited children, breaking ties by lower index.
Score that winner on 96 further characters before updating it
once on all 128 at learning rate 0.0001. No old passages,
source labels, spelling labels or test feedback enter training.
The open probes reuse 512 passages per F107 condition and 256
per original test. Both spellings use the same base excerpts.
The closed exam stayed sealed.

Require an improvement of at least 0.03 on H and an increase
of at most 0.03 on **each** of the six old probes in both orders
at 65,536 updates. To keep Table as a cheaper alternative, also
require at most 3.2 training candidates on average, online loss
within 0.03 of Free, and every final probe within 0.03 of Free
under both test rules. [Score each gate separately](../dev/absence_score.py).

## Before and after the absence

S is Shakespeare. G and H are GPT-4 and GPT-3.5 TinyStories.
Exchanged swaps **i** and **o**. Original S and G are the earlier
F64 end tests. All figures are mean bits per character on the
last 96 targets. Lower is better. Each row uses the same rule
for training and testing. Start is absolute loss. Later rows give
the change from that start. Positive numbers indicate damage.

### SG · Free

| Updates | S | S exchanged | G | G exchanged | Original S | Original G | New H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Start | 2.54770 | 2.58796 | 2.04574 | 2.12318 | 2.59877 | 1.95326 | 2.09863 |
| 64 | +0.00249 | +0.00129 | +0.00461 | +0.00484 | −0.00778 | +0.01744 | −0.02547 |
| 256 | +0.00208 | +0.00197 | +0.02419 | +0.00804 | −0.00779 | +0.02173 | −0.05416 |
| 1,024 | +0.00778 | +0.00558 | +0.03190 | +0.03439 | −0.00045 | +0.03087 | −0.07534 |
| 4,096 | +0.07566 | −0.00555 | +0.02089 | +0.17949 | +0.06430 | +0.03093 | −0.13332 |
| 16,384 | +0.17569 | +0.00653 | −0.05445 | +0.49553 | +0.16130 | −0.03109 | −0.24951 |
| 65,536 | +0.24122 | +0.13252 | −0.21002 | +0.52931 | +0.24301 | −0.18344 | −0.46304 |
| Worst old change | +0.24122 | +0.13252 | +0.03190 | +0.52931 | +0.24301 | +0.03093 | — |

### SG · Table

| Updates | S | S exchanged | G | G exchanged | Original S | Original G | New H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Start | 2.54587 | 2.58425 | 2.05916 | 2.13441 | 2.59162 | 1.96271 | 2.10598 |
| 64 | +0.00105 | +0.00072 | +0.00430 | +0.00646 | −0.00493 | +0.01681 | −0.02465 |
| 256 | +0.00328 | +0.00207 | +0.01815 | +0.01001 | −0.00183 | +0.02089 | −0.05396 |
| 1,024 | +0.01357 | +0.00024 | +0.02294 | +0.03603 | +0.01583 | +0.02917 | −0.07911 |
| 4,096 | +0.08932 | −0.00109 | +0.01335 | +0.16240 | +0.07825 | +0.03211 | −0.13192 |
| 16,384 | +0.15963 | +0.04776 | −0.05486 | +0.49956 | +0.15998 | −0.03931 | −0.25417 |
| 65,536 | +0.24954 | +0.23594 | −0.21082 | +0.67592 | +0.24777 | −0.18211 | −0.46349 |
| Worst old change | +0.24954 | +0.23594 | +0.02294 | +0.67592 | +0.24777 | +0.03211 | — |

### GS · Free

| Updates | S | S exchanged | G | G exchanged | Original S | Original G | New H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Start | 2.49549 | 2.56815 | 2.03513 | 2.05855 | 2.54775 | 1.93089 | 2.10442 |
| 64 | −0.00163 | +0.00115 | +0.00742 | −0.00168 | −0.00039 | +0.00446 | −0.02180 |
| 256 | +0.00620 | −0.00086 | +0.02913 | −0.00034 | +0.00697 | +0.01288 | −0.04634 |
| 1,024 | +0.10785 | −0.00704 | +0.02480 | +0.00309 | +0.11329 | +0.01618 | −0.08146 |
| 4,096 | +0.26654 | −0.00693 | +0.01560 | +0.13895 | +0.27941 | +0.02008 | −0.13629 |
| 16,384 | +0.31323 | +0.19754 | −0.05244 | +0.39025 | +0.29373 | −0.05405 | −0.24646 |
| 65,536 | +0.40537 | +0.78584 | −0.19179 | +0.70081 | +0.39786 | −0.17017 | −0.45524 |
| Worst old change | +0.40537 | +0.78584 | +0.02913 | +0.70081 | +0.39786 | +0.02008 | — |

### GS · Table

| Updates | S | S exchanged | G | G exchanged | Original S | Original G | New H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Start | 2.49674 | 2.57007 | 2.04190 | 2.06353 | 2.54985 | 1.92934 | 2.10251 |
| 64 | −0.00077 | +0.00041 | +0.00383 | +0.00010 | −0.00045 | +0.00534 | −0.02342 |
| 256 | +0.01008 | +0.00136 | +0.02355 | +0.00012 | +0.01026 | +0.01306 | −0.04722 |
| 1,024 | +0.09766 | −0.00612 | +0.01712 | +0.00261 | +0.09965 | +0.01360 | −0.08589 |
| 4,096 | +0.22462 | −0.01406 | +0.00484 | +0.19931 | +0.23266 | +0.02336 | −0.13497 |
| 16,384 | +0.28381 | +0.14864 | −0.06494 | +0.54209 | +0.28319 | −0.05280 | −0.26004 |
| 65,536 | +0.33659 | +0.62309 | −0.20828 | +0.79824 | +0.32379 | −0.16213 | −0.46728 |
| Worst old change | +0.33659 | +0.62309 | +0.02355 | +0.79824 | +0.32379 | +0.02336 | — |

## How much damage follows the original winner?

Save each passage’s winner at step zero. Ask that same child to
answer with its final weights. The first change measures what
happened to the predictor. Then select again under the same rule.
The second change measures what the new decision added, including
interactions with the weights. They sum to the total before
rounding. For each run the table follows the worst old test and H.

| Order and rule | Test | Initial winner | Selection | Total | Changed winners |
| --- | ---: | ---: | ---: | ---: | ---: |
| SG Free | G exchanged | +0.72315 | −0.19384 | +0.52931 | 376 / 512 |
| SG Free | New H | −0.47348 | +0.01044 | −0.46304 | 89 / 512 |
| SG Table | G exchanged | +0.70842 | −0.03250 | +0.67592 | 178 / 512 |
| SG Table | New H | −0.47042 | +0.00692 | −0.46349 | 83 / 512 |
| GS Free | S exchanged | +0.80821 | −0.02237 | +0.78584 | 45 / 512 |
| GS Free | New H | −0.48405 | +0.02881 | −0.45524 | 144 / 512 |
| GS Table | G exchanged | +0.81778 | −0.01954 | +0.79824 | 189 / 512 |
| GS Table | New H | −0.48154 | +0.01426 | −0.46728 | 93 / 512 |

### Test all four children on Table training

Compare both final routes on the Table weights to Free training
with Free access. These differences use absolute loss. The gap to
Free can be small even when both procedures lost an old skill.

| Order and test | S | S exchanged | G | G exchanged | Original S | Original G | New H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG Free | +0.01378 | +0.09356 | +0.01078 | +0.01805 | +0.00340 | +0.00742 | +0.00530 |
| SG Table | +0.00649 | +0.09971 | +0.01263 | +0.15784 | −0.00239 | +0.01078 | +0.00689 |
| GS Free | −0.05886 | −0.17062 | −0.00673 | −0.06830 | −0.07009 | +0.00390 | −0.01402 |
| GS Table | −0.06753 | −0.16084 | −0.00972 | +0.10241 | −0.07198 | +0.00650 | −0.01395 |

## Where did the updates go?

Each row has 65,536 updates. The child names refer to their
initial families. Stream loss is measured before each update.
Prefix cost is the number of children run per decision. Positions
charge 32 targets per prefix and 128 for the full winner pass.
This includes rebuilding its prefix for gradients.

| Order and rule | S0 | S1 | G0 | G1 | Online loss | Prefixes | Positions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG Free | 229 | 2,318 | 55,163 | 7,826 | 1.77941 | 4.0000 | 16,777,216 |
| SG Table | 458 | 3,435 | 53,743 | 7,900 | 1.79088 | 2.5003 | 13,632,064 |
| GS Free | 1,634 | 9,638 | 5,197 | 49,067 | 1.78059 | 4.0000 | 16,777,216 |
| GS Table | 1,068 | 6,618 | 6,720 | 51,130 | 1.77254 | 2.5615 | 13,760,384 |

Free and Table chose different children 5,591 times in SG and
10,972 times in GS. This includes the effects of previous
assignments. The busiest child received 75–84% of updates,
yet even the least used got 229 to 1,634. Each child in every
run improved on H when scored separately. Rare updates still
changed the specialists.

**Decision.** Table saved 37.5% and 36.0% of prefix calls and
met the online margin. The cost on H was within the margin too.
It missed the old-skill requirement in both orders. Its extra cost
on exchanged G versus Free reached 0.15784 and 0.10241. Opening
all four at evaluation reduced those particular gaps to +0.01805
and −0.06830. This relative improvement leaves substantial damage
against the original skills. Preserve the earlier weights in the
next test. Compare one updated child alongside the original four
with giving all four updated children a chance to answer.

The original and new story tests share a genre. A spelling
exchange is an artificial conflict. One initialization, two
related orders, fixed passage boundaries and an uninterrupted
new stream limit generalization. The 96 targets are predictions
conditioned on the actual previous characters. These scores say
little about long free generation.

## Reproduction and checks

Use the topic environment with Python 3.12.3, NumPy 2.4.2 and
PyTorch 2.10.0+cu128, the original F101, F102 and F107 archives
and local TinyStories shards data00, data03, data04 and data05.
SG used the RTX 3090 and GS the RTX 4090, in PCI bus order.
Keep each order on its own GPU. From here, using two new paths,

```sh
export OUT=/tmp/f109-first REPEAT=/tmp/f109-second
make -j2 run
make score verify-full page
make -j2 run OUT="$REPEAT"
make score verify page OUT="$REPEAT"
make compare
```

- Plan `a52812e0`. Training began at `5eed33f1`. The command
  sessions ended early. [SG](/home/user/data/research/llm-fundamentals/exp_00109/SG.log)
  resumed at 12,288 updates and [GS](/home/user/data/research/llm-fundamentals/exp_00109/GS.log)
  at 24,576 with the same training code at `1a477264`. Only
  complete segments survive a restart. F107's final checks
  overlapped part of the first run. Use call counts for cost.
- A [separate implementation](../dev/verify_absence.py)
  [reconstructed](/home/user/data/research/llm-fundamentals/exp_00109/full.log)
  the data, table rules, all 262,144 online assignments, weight
  and optimizer digests, cumulative costs and verdicts. It checked
  sample predictions on CPU and recomputed 44,040,192 frozen
  target losses on the original GPUs. [Browser checks](/home/user/data/research/llm-fundamentals/exp_00109/browser.log)
  covered 392 selections at each of eight widths in the
  [offline viewer](../dev/story_absence_page.py).
- The [clean repeat](/home/user/data/research/llm-fundamentals/exp_00109/repeat.log)
  [matched](/home/user/data/research/llm-fundamentals/exp_00109/compare.log)
  every forecast array, assignment, checkpoint fingerprint,
  score and decision. Revision and time records can differ.
  The [16 tests](/home/user/data/research/llm-fundamentals/exp_00109/tests-after.log)
  and topic CUDA suites passed. [Source hashes](/home/user/data/research/llm-fundamentals/exp_00109/source.sha256)
  cover the experiment, tests and dependencies.
  [Payload hashes](/home/user/data/research/llm-fundamentals/exp_00109/results.sha256)
  were checked on the archived copy.
- The first archive copy could not set group ownership. The new
  copy passed all 230 file checks. Before tagging, the viewer
  received a separate module name from F53. Both F109 pages and
  the existing F53 page regenerated byte for byte.
