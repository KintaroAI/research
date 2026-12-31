# F453 · The listener learns four messages but loses ground on one

**Primary negative. Mixed history passed for 13 of 16 readers.**
· [Plan](../tasks/00441-subword-rehearse.md)
· [Setup](../tasks/00441-subword-rehearse.json)
· [Experiment](../dev/subword_rehearse.py)
· [Training](../dev/rehearse_fit.py)
· [Scoring](../dev/rehearse_score.py)
· [Tests](../dev/test_subword_rehearse.py)
· [CPU audit](../dev/audit453.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00453/001_rehearse/verified.json)

Practicing one and four messages equally helped the second
Transformer read four. With Joint, it saved **0.2841 and 0.3690
bits per next subword** on two panels versus spending the same
additional training on one message then reading four. But
reading one cost 0.0770 and 0.0711 extra bits, well over the
0.02 allowance. Practicing only four increased that cost to
0.1769 and 0.1830. Practicing two gave useful information
about early words, yet extending to four missed the required
overall gain for every writer.

**The most useful arrangement kept the latest 16 IDs literal.**
Three older MeanB messages with the Four adapter saved 0.0886
and 0.0790 bits over 22 literal IDs at the same 22 reader
positions. This used 1,574 bytes against 44 for uint16 literals.
The next question is what survives a real byte limit.

## Next eight subwords

Costs are bits per ID on F348 / F430. Lower is better. The
third through fifth columns give the number of messages read
at test, covering 16, 32 and 64 IDs. Mixed appends the most
recent 16 literal IDs after three older messages covering 48.
Every reader was evaluated in every layout.

| Writer | Practice | One | Two | Four | Mixed |
|---|---|---:|---:|---:|---:|
| Joint | One | 3.5746 / 3.3461 | 3.6550 / 3.4591 | 3.7861 / 3.6393 | 2.8484 / 2.6488 |
| Joint | Two | 3.6714 / 3.4432 | 3.5304 / 3.2963 | 3.5543 / 3.3533 | 2.8092 / 2.6075 |
| Joint | Four | 3.7516 / 3.5291 | 3.5646 / 3.3351 | 3.4557 / 3.2246 | 2.8114 / 2.6050 |
| Joint | Blend | 3.6516 / 3.4172 | 3.5541 / 3.3236 | 3.5020 / 3.2703 | 2.8170 / 2.6138 |
| Predict | One | 3.5630 / 3.3351 | 3.6487 / 3.4496 | 3.7817 / 3.6267 | 2.8474 / 2.6479 |
| Predict | Two | 3.6654 / 3.4364 | 3.5294 / 3.2930 | 3.5584 / 3.3499 | 2.8083 / 2.6073 |
| Predict | Four | 3.7464 / 3.5273 | 3.5604 / 3.3318 | 3.4548 / 3.2206 | 2.8102 / 2.6045 |
| Predict | Blend | 3.6426 / 3.4114 | 3.5471 / 3.3190 | 3.4982 / 3.2637 | 2.8158 / 2.6138 |
| MeanB | One | 3.8460 / 3.6246 | 3.8598 / 3.6650 | 3.9449 / 3.7823 | 2.8525 / 2.6365 |
| MeanB | Two | 3.9243 / 3.7068 | 3.7930 / 3.5597 | 3.7853 / 3.5930 | 2.8108 / 2.5981 |
| MeanB | Four | 4.0029 / 3.7949 | 3.7945 / 3.5703 | 3.6611 / 3.4466 | 2.8040 / 2.5865 |
| MeanB | Blend | 3.9333 / 3.7218 | 3.8016 / 3.5875 | 3.7196 / 3.5055 | 2.8154 / 2.5992 |
| Recent | One | 3.7677 / 3.5459 | 3.8212 / 3.6207 | 3.9024 / 3.7379 | 2.8796 / 2.6701 |
| Recent | Two | 3.8635 / 3.6438 | 3.7369 / 3.4953 | 3.7284 / 3.5189 | 2.8393 / 2.6305 |
| Recent | Four | 3.9283 / 3.7226 | 3.7458 / 3.5170 | 3.6072 / 3.3893 | 2.8299 / 2.6177 |
| Recent | Blend | 3.8579 / 3.6398 | 3.7550 / 3.5274 | 3.6712 / 3.4519 | 2.8423 / 2.6318 |

| Literal context | 2 | 8 | 16 | 22 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| F348 | 4.2124 | 3.4564 | 3.0636 | 2.8926 | 2.7092 | 2.4396 |
| F430 | 4.0481 | 3.2702 | 2.8503 | 2.6655 | 2.4895 | 2.2492 |

## How far did Blend get?

Positive savings favor Joint Blend. Intervals are paired
95% bounds. One and Four in the reference column indicate
the practice schedule followed by the number of messages
used at test. All displacement tests leave the final literal
of each message intact.

| Test | Reference | F348 | F430 |
|---|---|---:|---:|
| Four messages | Original reader, four | 0.2914 [0.2834, 0.2993] | 0.4045 [0.3904, 0.4180] |
| Four messages | One, four | 0.2841 [0.2763, 0.2917] | 0.3690 [0.3565, 0.3814] |
| Four messages | One, one | 0.0726 [0.0614, 0.0839] | 0.0758 [0.0612, 0.0907] |
| Four messages | Last eight literals | −0.0456 [−0.0632, −0.0289] | −0.0001 [−0.0228, 0.0224] |
| Four messages | Displace three | 0.6705 [0.6550, 0.6859] | 0.5961 [0.5759, 0.6165] |
| Four messages | MeanB Blend, four | 0.2176 [0.2073, 0.2276] | 0.2352 [0.2208, 0.2495] |
| Four messages | Recent Blend, four | 0.1692 [0.1600, 0.1787] | 0.1816 [0.1679, 0.1950] |
| Early repeats | Blend, two | 1.1364 [1.0638, 1.2119] | 1.4519 [1.3005, 1.6056] |
| Early repeats | Displace two | 1.4364 [1.3530, 1.5264] | 1.7915 [1.6298, 1.9613] |
| New targets | One, one | −0.0645 [−0.0820, −0.0474] | −0.0945 [−0.1180, −0.0708] |
| Delayed | One, one | 0.1136 [0.1077, 0.1197] | 0.1183 [0.1095, 0.1271] |
| Single message | Original reader, one | −0.0708 [−0.0762, −0.0654] | −0.0677 [−0.0748, −0.0607] |
| Single message | One, one | −0.0770 [−0.0824, −0.0719] | −0.0711 [−0.0777, −0.0645] |
| Single message | Last two literals | 0.5608 [0.5445, 0.5770] | 0.6309 [0.6094, 0.6518] |

The four-message improvement over One on one retained 11.64%
and 12.60% of the full 64-over-16 literal gain. Even Four on
four retained only 19.06% and 20.21% against the required 25%.
It saved 0.0007 [−0.0166, 0.0173] and 0.0456 [0.0232, 0.0684]
over the last eight literals. None of the six learned-writer
comparisons passed the full four-message or single-message
criteria on both panels.

Early repeats are less frequent targets with letters that
occurred in the first 32 source IDs only, excluding literals,
donor history and previous answers. There were 1,711 and
701. New excludes all seen history, the donor's first 48
IDs and earlier answers, giving 28,254 and 14,590. Delayed
scores the eight IDs after revealing 16 true continuations.
The advantage for early repeats coexisted with a cost on new
targets.

## Transfer and mixed history

Two practice on Joint saved 0.2318 and 0.2860 over One when
both read four. But using four instead of two with the same
Two adapter cost 0.0238 [0.0160, 0.0316] and 0.0570
[0.0462, 0.0677]. Each of the four writers missed the
required 0.02 saving on both panels in this comparison.

In Mixed, all twelve adapters trained with any additional
longer examples passed, as did MeanB One. Each saved at
least 0.02 bits over 16 raw IDs, 22 raw IDs and displacement
of the three older summaries, with positive lower bounds
on both panels. Selected savings over 22 literals follow.

| Mixed reader | F348 | F430 |
|---|---:|---:|
| Joint One | 0.0442 [0.0356, 0.0527] | 0.0167 [0.0047, 0.0285] |
| Joint Two | 0.0834 [0.0751, 0.0917] | 0.0580 [0.0463, 0.0694] |
| Joint Blend | 0.0755 [0.0672, 0.0837] | 0.0517 [0.0402, 0.0630] |
| Predict Four | 0.0824 [0.0742, 0.0905] | 0.0610 [0.0495, 0.0721] |
| MeanB Four | 0.0886 [0.0804, 0.0969] | 0.0790 [0.0676, 0.0903] |

Both raw and mixed inputs use 22 positions here. These
figures provide no evidence for storage savings, nor was a
pairwise test of the best mixed reader planned.

## Time and early checks

Rotate schedule order every 64 updates. The four writers
together took 316.2, 317.1, 319.4 and 316.8 seconds of
synchronized updates for One, Two, Four and Blend. This
compares matched operations on a shared GPU. It excludes
message preparation, pilots and evaluation. Unused losses
would be unnecessary in ordinary training. On 512 separate
pilots the smallest saving over displacing all messages at
a practiced length was 2.7281 bits at 1,024 updates and
2.7413 at 4,096. All cleared the 0.02 stop rule.

## What changed?

[F440](../00440-subword-courier/README.md) trained two writers
on a frozen TinyStories Transformer A. Each turns the first 15
subwords into a 256-dimensional FP16 vector. The final ID remains
literal. Joint learned by prediction and ordered reconstruction,
Predict by prediction alone. MeanB averages the second model's
own embeddings. Recent gives more weight to nearby embeddings,
with a four-subword half-life. All send the same number of scalars
and one literal.

B has a separate 526,336-parameter forecast adapter for each
writer. The adapter translates each message independently into
two reader positions. [F449](../00449-subword-chain/README.md)
concatenated messages after training on singles. Here only that
adapter continues to learn. Writers, the two models and the
independent reconstruction heads stay frozen.

Each writer starts with four identical copies of its original
forecast adapter. All receive the same 4,096 batches of 256
examples. Every update computes all three contexts and uses a
one-hot loss mask so each target contributes exactly once.
One uses the latest message, Two and Four use the corresponding
number of messages. Blend alternates examples of one and four
within each batch. Each target is teacher-forced after its
forecast. Use AdamW, a 128-update warmup to 0.0002, cosine
decay to 0.00002 and gradient norm limit one.

All 1,048,576 training examples come from previously seen
F440 listener windows extended by 48 earlier IDs. Filter out
blank-line crossings, 476 withheld ID types and windows with
any block starting with the same eight IDs as a pilot or report
block. Sample from 1,751,626 eligible offsets without replacement.
Different windows can overlap.

## Qualification and verification

Replayed 56 F449 layouts exactly and kept its two open panels
of 8,192 and 4,096 passages. Full 64 literal IDs saved 0.6240
and 0.6011 bits over 16. On Early repeats, 64 saved 3.7511 and
4.2591 bits over 32 and 4.8058 and 5.4673 over swapping the first
32 raw IDs. All gains cleared their required margins with positive
paired lower bounds. Verified first-target causality and zero
gradients on unused messages under each practice mask. All four
disposable updates changed the adapter and preserved frozen weights.

Two initial attempts stopped before training. The eligibility
count caught a newline escape error. A later CUDA graph check
caught reuse of a gradient graph on another stream. Corrected both,
retained the failed logs under `blocked/` and repeated setup.
The CPU audit independently recounted offsets and exposures,
checked sampled logits, recomputed forecast costs, and verified
5,000-draw bootstrap intervals and decisions. Resample each
displaced pair of stories together. Intervals describe variation
within panels, with one training seed and no adjustment for
the many secondary comparisons. These are reused development
panels. The closed exam stayed sealed.

Use `7e88be9a` with the F449 archive and its dependencies,
an RTX 4090 and a fresh `OUT`. Run `make test preflight`,
check admission and run `make run verify`. All four CPU tests,
fresh replay and both development suites passed.
