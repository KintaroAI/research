# F656 · The reader combined familiar names from different learning phases

[Explore each transfer](/home/user/data/research/llm-fundamentals/exp_00656/001_mixed/index.html) · [Plan](../tasks/00644-e5-mixed.md) · [Artifacts](/home/user/data/research/llm-fundamentals/exp_00656/001_mixed/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Both tests passed.** On 256 pairs of people who had never appeared
together in training, the [F651 readout](../00651-e5-identity/README.md)
solved **442 of 512** pair and color combinations. [F647](../00647-e5-certify/README.md)
solved 213. The reader with the true sentences solved 483.
The updated readout retained 442 of those 483, gained 230 against F647
and lost one. It solved both colors for 211 pairs versus 84 previously.

One example shows the benefit and another the remaining problem.
For “David received the red box from Alice”, the earlier readout
substituted Joe for David. The direct connection to the original E5
vector restored David. For “Alice gave the red box to Mary”, the newer
readout said Alice twice. The reader answered Alice when asked who
had the box afterward.

## What counts as solving the same combination?

Match each of the original 16 people with each of the 16 from the
update. Repeat every pair with red and white boxes. Neither color
predicts the partner. One panel requires eight correct answers over both
name orders, transfer directions and questions, before and after. A
joint success needs **all 16** answers across “gave / received” and
“handed / took”. An exact tie fails. Every person is the answer 256 times.
No new learning, vocabulary, per-cast restriction or hints about the
other person. The memory address was supplied.

| Input to frozen Qwen | Answers /8,192 | Gave / received panels /512 | Handed / took panels /512 | Joint /512 | Both colors /256 | Ties |
|---|---:|---:|---:|---:|---:|---:|
| Original text | 8,160 | 490 | 502 | 483 | 233 | 7 |
| Prior readout | 7,478 | 285 | 334 | 213 | 84 | 10 |
| Direct E5 features, aligned | 8,095 | 472 | 471 | 442 | 211 | 9 |
| Shuffled extra features during fitting | 7,752 | 328 | 387 | 262 | 105 | 8 |
| Reverse only the extra input | 2,082 | 0 | 0 | 0 | 0 | 19 |
| Predicted names from another pair | 0 | 0 | 0 | 0 | 0 | 9 |
| Supply both true names to Prior | 8,160 | 490 | 502 | 483 | 233 | 7 |
| Aligned with a fixed first order | 4,082 | 0 | 0 | 0 | 0 | 12 |
| Aligned with unrelated memory | 0 | 0 | 0 | 0 | 0 | 9 |

Aligned answered 4,049/4,096 and 4,046/4,096 in the two wordings.
It retained 472/490 and 471/502 of the text panels. The joint advantage
over Prior was 44.73 percentage points (95% interval +32.62 to +57.23).
Against shuffled features the interval was +23.44 to +48.05. Against
the four remaining designated controls the lower bound was +77.15.
Against text the interval was −15.23 to −2.34. We resampled old and
incoming people independently with replacement 20,000 times, seed 656,
keeping both colors with each pair. These intervals measure sensitivity
to this cast. They do not account for variation across training runs.

## Where did the errors come from?

The two names in the correct order improved from 3,525 to 4,037 of
4,096 records. Both methods preserved the direction and preposition
in all records. Both got the exact verb in 4,088. Substituting the true
names alone in Prior reproduced every text answer, including errors.

| Name position and source | Prior /2,048 | Aligned /2,048 |
|---|---:|---:|
| First, original | 1,918 | 2,037 |
| First, incoming | 1,659 | 2,012 |
| Second, original | 1,943 | 2,033 |
| Second, incoming | 1,982 | 2,044 |

The complete transcribed sentence was exact 4,029 times against 3,517.
Unordered pairs of colliding records decreased from 497 to 45.
Aligned produced 4,066 distinct sentences. The most frequent occurred
five times. The [compact F653 matrix](../00653-e5-folded/README.md)
matched Aligned on all 8,192 name slots. All winners cleared the
rounding bound. We used the 81-token bank here. The unrestricted
comparison in F653 covered earlier records only.

**Change one person.** Consider every possible replacement in the
same cast. Each cell below compares 30,720 overlapping pairs of
questions. We require both answers to be correct even when the
answer should stay the same.

| Replaced | Expected answer | Both right before | Both right aligned | Aligned prediction changed |
|---|---|---:|---:|---:|
| Original person | Changes | 27,070 | 30,010 | 30,615 |
| Original person | Stays | 24,993 | 30,012 | 663 |
| Incoming person | Changes | 24,663 | 30,033 | 30,642 |
| Incoming person | Stays | 27,225 | 30,018 | 605 |

There is still variation by person. John appeared in 20 successful
joint combinations out of 32, while Amy, James, Jane, Kate and Rose
each appeared in 32. New names, free prose and selecting the right
address remain untested.

## Verification and reproduction

The [writer](../dev/e5_memory/mixed_bank.py) reproduced the old E5
sample, all 384 prior records including the 215 and 355 ordered-name
counts, and both word banks after permutation. All mixed pairs were
absent from the earlier archives. Each new event had its own E5 vector.
We froze the banks before creating questions. The [reader](../dev/e5_memory/mixed_run.py)
replayed both earlier top twos on all 1,024 prompts and controls.
It matched direct and embedded text on all new requests. Empty memory
solved no questions. Reversing the text exactly reproduced the opposite
order's logits. The [audit](../dev/e5_memory/mixed_audit.py) checked
collisions, outputs, all panel identities, substitutions and intervals.
The viewer passed 84 offline views and 21,504 cell checks.

Six main arms took 203 seconds of timed reader batches on a single RTX
3090 with peak allocation 7.43 GB, excluding admission and preparation.
Study code at `d307ed33`. Use the pinned F627, F636, F637, F647, F651
and F653 outputs and the same E5 and Qwen revisions. Closed exam sealed.

```sh
cd llm-fundamentals/00656-e5-mixed
out=$(mktemp -d)
make setup bank check OUT="$out"
make test audit page OUT="$out"
```
