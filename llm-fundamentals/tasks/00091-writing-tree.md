# F103 · Can several weak writers produce meaningful dialogue?

**27 December 2026 · Agreed pilot.** [F1](../00001-karpathy-gpt-local/README.md)
learned formatting but its sample lacked meaning. [V33](../../visual-motor-agent/00033-text-dream/README.md)
shows the problem with judging writing by matching the next letter.
[F101](../00101-frozen-tree/README.md) motivates direct competition and
[F102](../00102-flexible-routing/README.md) motivates opening a second pair on
close calls. Keep the closed exam sealed.

## Size and growth

Tiny Shakespeare, 65 characters with punctuation and case. Split by position
80% training, 10% development, 10% open test. Remove windows with 48 consecutive
characters matching training. Use disjoint windows for the test loss and 100
writing prompts (128 characters plus 128 true ending, 50 prompts ending on a
space and 50 on a newline). Keep all outcomes out of training.

F1-style two-block GPT, 128 positions, four heads, untied embeddings, widths
32/48/64/96/136. Seed 2701, identical random windows with replacement, AdamW
at 0.001, 25 rows × 128 targets. Check 2/4/8/16M targets. Preselect 48 for
growth. Show the size curve and samples. If 48 already achieves 50% meaningful
continuations call the weak-writer hypothesis inconclusive. Ongoing improvement
precludes a claim of genuine incapacity.

Continue 48 and 136 to 24M and 32M. Use 0.0003 from 16M in every arm.
At 16M freeze a copy of 48. Clone it twice with opposing relative tensor shifts
0.001 and independent inherited optimizer states. Split both children at 24M.
Also continue the pair. From identical four children train Flat (all compete)
and Tree (two or four). Per row select the lowest loss on the first 32 targets.
Each winner learns the whole row averaged over its own rows. Skip unused models
including optimizer state. Train a fixed transition selector on frozen 24M pair
prefix choices on previously seen training windows. Admit both pairs below the
25th percentile absolute gap calibrated on separate training windows. No labels.
Check open mean bits per character on the other 96 targets. Charge for diagnostic
work, optimizer state and inactive nodes as well as deployed costs.

## Writing and decision

Freeze weights. Match uniform draws, temperature 0.8, 128 new characters with
128 context. Score the last 32 characters starting with the previous character.
Select once, reconsider every 16, reconsider **every character** (primary), or
mix the best two equally every character. Never force a switch. Include each leaf,
the continued pair, direct competition, singles and shuffled Tree winner schedules
across prompts. Count switches per eligible decision, runs and concentration.
Also evaluate rolling loss before revealing each real next character.

Mask and randomize continuations from four Tree policies, shuffled, Flat every
character, continued 48 and 136, real endings, then four individual leaves and
the continued pair. Independent model readers see two possible prompts with a
matching delimiter. Same reader per prompt block. Record grammatical clause,
meaningful thought, relevance to chosen prompt, sustained continuity and forced
prompt choice. Credit relevance only with a correct guess. Treat ratings as
exploratory. Retain packets and ratings. Count complete known words, duplicate
12-character spans and training copies of 48+ characters.

Cap at four leaves. To grow further require at least 0.03 bits per character
improvement over both continued 48 and pair at 32M (F101 scale), both siblings
winning and beating each other on their own unseen suffixes, plus a positive
blind meaningfulness gain over 48, pair and fixed with paired 95% intervals
excluding zero. Flag copy or repetition increases over five percentage points.
Require gains over every leaf to claim cooperation and a quality or measured
cost advantage over Flat to credit hierarchy. A failing large control limits
our conclusion. Confirm a positive candidate on another seed before scaling.
Stop for leakage, nonfinite losses or failed verification. Latent communication
between levels is a separate future test.

## Correction after the first masked readings

The original forced prompt choice is compromised. A post hoc comparison of
character positions across outputs without the meanings of the prompts
scored 96% for the primary policy. Keep all original grades visible. For a
separate diagnostic of prompt matching, each fresh reader sees every prompt
once. Use 50 pairs of prompts with the same boundary character. Show both
continuations in random order and ask the reader to match them to the prompts.
Rotate real, Tree every character and the large single over three new readers
so each assesses a mixture and each pair is tested on all three conditions.
The unit is one pair, chance 50%. No new forecasts. Above-chance answers can
reflect local syntax. They cannot demonstrate semantic continuity on their own.
