# F449 · Four messages retrieve earlier words but worsen immediate prediction

**Four messages failed. One mixed variant passed.**
· [Plan](../tasks/00437-subword-chain.md)
· [Gates](../tasks/00437-subword-chain.json)
· [Study](../dev/subword_chain.py)
· [Scoring](../dev/chain_score.py)
· [Tests](../dev/test_subword_chain.py)
· [CPU audit](../dev/audit449.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00449/001_chain/verified.json)

Giving the listener four Joint messages instead of one
**cost 0.2126 and 0.3254 extra bits per immediate target** on
two panels. Yet adding the earliest two messages saved 0.8500
and 1.0610 bits on words present only in those two. Both
findings matter. A message can carry helpful evidence while
making the next prediction worse on average.

**Keeping the latest 16 subwords literal helped.** With those
literals, three older MeanB messages saved 0.03949 and 0.02646
bits over spending the same 22 positions on recent literal text.
That was the only mixed variant to clear the separate 0.02
threshold on both panels. Joint saved 0.04393 and 0.01276.

## Immediate prediction

Each entry is bits per subword, averaging the next eight
predictions and revealing each true ID after scoring it.
Lower is better. One, two and four messages cover 16, 32
and 64 source IDs. Mixed uses the first three messages and
16 recent literals over the same 64.

| Panel | Writer | One | Two | Four | Mixed |
|---|---|---:|---:|---:|---:|
| F348 | MeanA | 3.8685 | 3.8907 | 3.9848 | 2.8726 |
| F348 | MeanB | 3.8582 | 3.8711 | 3.9582 | 2.8531 |
| F348 | Recent | 3.7796 | 3.8295 | 3.9122 | 2.8785 |
| F348 | Joint | 3.5808 | 3.6583 | 3.7934 | 2.8487 |
| F348 | Predict | 3.5685 | 3.6503 | 3.7874 | 2.8477 |
| F430 | MeanA | 3.6475 | 3.7018 | 3.8489 | 2.6631 |
| F430 | MeanB | 3.6331 | 3.6746 | 3.8200 | 2.6391 |
| F430 | Recent | 3.5523 | 3.6294 | 3.7732 | 2.6684 |
| F430 | Joint | 3.3495 | 3.4650 | 3.6748 | 2.6528 |
| F430 | Predict | 3.3384 | 3.4553 | 3.6650 | 2.6527 |

| Literal context | 8 | 16 | 22 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| F348 | 3.4564 | 3.0636 | 2.8926 | 2.7092 | 2.4396 |
| F430 | 3.2702 | 2.8503 | 2.6655 | 2.4895 | 2.2492 |

All five writers got worse between one and four on both
panels. Four messages also lost to eight recent literal IDs
for every writer. Joint had the benefit of more accurate
ordered readback than Predict in F440. Predict still had
slightly lower continuation cost here.

## What information was useful?

Savings in bits per target from four Joint messages.
A positive sign means four helped. For the first displacement
control, replace the first three summaries with those from a
story half a panel away. For the Early repeat displacement
control, replace only the oldest two summaries. Keep the
actual 16th, 32nd, 48th and 64th literal in each case.

| Contrast | F348 | F430 |
|---|---:|---:|
| Against one Joint message | −0.2126 [−0.2249, −0.1994] | −0.3254 [−0.3446, −0.3065] |
| Against displacement of three | 0.6704 [0.6544, 0.6869] | 0.5792 [0.5580, 0.6002] |
| Against eight recent literal IDs | −0.3370 [−0.3547, −0.3200] | −0.4046 [−0.4294, −0.3800] |
| Against four MeanB messages | 0.1648 [0.1555, 0.1739] | 0.1452 [0.1321, 0.1583] |
| Against four Recent messages | 0.1188 [0.1102, 0.1276] | 0.0984 [0.0858, 0.1106] |
| Early repeat, against two Joint | 0.8500 [0.7850, 0.9161] | 1.0610 [0.9332, 1.1866] |
| Early repeat, against displacement of two | 1.3037 [1.2272, 1.3789] | 1.6268 [1.4801, 1.7732] |
| New target, against one Joint | −0.4189 [−0.4392, −0.3978] | −0.6109 [−0.6422, −0.5801] |
| After 16 visible IDs, against one Joint | 0.0520 [0.0456, 0.0586] | 0.0405 [0.0308, 0.0502] |

Both Early repeat controls cleared the required 0.20 bits.
The primary missed the broad gains over one message and raw
eight and lost the entire improvement of full 64 over full 16.
The deficit relative to the required quarter of that improvement
was 0.3686 and 0.4756 bits. Predict also failed both panels.

For Joint, once the model had seen 16 true subwords the
older messages helped slightly on the next eight targets.
This suggests the part that needs work is how to use several
compressed inputs together near the forecast boundary.
The test does not isolate the cause.

## Mixed history at equal reader positions

Savings over 22 recent literal IDs, in bits per immediate target.

| Older message | F348 | F430 |
|---|---:|---:|
| MeanA | 0.01997 [0.01169, 0.02818] | 0.00249 [−0.00927, 0.01344] |
| MeanB | 0.03949 [0.03115, 0.04768] | 0.02646 [0.01456, 0.03778] |
| Recent | 0.01411 [0.00655, 0.02173] | −0.00286 [−0.01383, 0.00729] |
| Joint | 0.04393 [0.03545, 0.05240] | 0.01276 [0.00050, 0.02441] |
| Predict | 0.04489 [0.03655, 0.05340] | 0.01285 [0.00045, 0.02462] |

MeanB also saved 0.2105 and 0.2113 bits over 16 raw IDs
and 0.3945 and 0.3948 bits over displacing the older
summaries. All three contrasts cleared 0.02 with positive
lower bounds on both panels. Joint narrowly missed 0.02
on the F430 panel despite positive bounds. A result over
equal reader positions says little about relative time or
memory use.

## How much does older context help?

[F440](../00440-subword-courier/README.md) trained writers with
one frozen TinyStories model. Separate adapters taught a second
frozen model B to forecast and read back the message. Each writer
sends 256 FP16 coordinates summarizing 15 subwords plus a final
literal ID. Joint learned by continuation and reconstruction.
Predict learned continuation only. Both had fresh decoders at B.
MeanA and MeanB average the respective model's subword embeddings.
Recent weights B's embeddings with a half-life of four IDs.

Preserve F440's exact newest context, forecast targets and
readers. Prepend the 48 earlier IDs from each of 8,192
[F348](../00348-subword-gap/README.md) and 4,096
[F430](../00430-subword-trust/README.md) passages. Encode the
four blocks independently. The same adapter maps each pair to
two positions. Concatenate these positions in chronological
order without any training. The mixed variant appends the
most recent 16 literal IDs after three messages.

| Input | Reader positions | Transmitted bytes |
|---|---:|---:|
| Last eight literal IDs | 8 | 16 |
| Full 64 literal IDs | 64 | 128 |
| One message | 2 | 514 |
| Two messages | 4 | 1,028 |
| Four messages | 8 | 2,056 |
| Three messages and last 16 literals | 22 | 1,574 |
| Last 22 literal IDs | 22 | 44 |

These are two-byte IDs and packed message sizes. The extra work
of the writer and adapters counts separately from the positions
presented to B. The original adapters had only ever seen a
single message.

## Is the information available?

Early repeat counts immediate targets containing an ASCII letter,
with at most 400,000 occurrences in training. They occur in the
oldest two blocks and in neither of the last two. None were
supplied as literals, seen among previously revealed targets or
available in the donor's first 48 IDs. There were 1,711 eligible
targets in 1,463 F348 stories and 701 in 621 F430 stories.
New excludes any target in the context, donor's first 48 IDs
or already visible targets, leaving 28,254 and 14,590 positions.
This grouping is for scoring only.

Full 64 saved 0.6240 [0.6089, 0.6396] and
0.6011 [0.5804, 0.6213] bits per immediate target over 16
literal IDs. On Early repeat it saved 3.7511 and 4.2591 over
32 literal IDs and 4.8058 and 5.4673 over displacing the
oldest two raw spans. All qualification gains cleared their
floors. Every F440 single-message forecast and readback matched
exactly. The independent Joint readback on the three older
blocks ranged from 86.81% to 93.26%, above 70% on every block.

## Repeat and limitations

Use `5b84451d` with F440 and its archived dependencies.
Choose a fresh OUT on the RTX 4090. Run `make test preflight`,
check admission, then `make run verify`. All five CPU tests,
both development suites and fresh replay passed. The CPU audit
reconstructed the subsets, checked readback, sample logits and
costs, and recomputed paired intervals and decisions. Intervals
use 5,000 bootstrap draws of story pairs so each donor stays
with its recipient. The closed exam stayed sealed.

Both panels use previously scored open text. One speaker and
listener pair shared a tokenizer and pretraining corpus. Next,
keep each writer unchanged and fit the listener on four messages
together, comparing against the same extra training on one
message with identical targets. Check whether individual message
performance survives too.
