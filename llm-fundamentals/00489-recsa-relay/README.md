# F489 · A trained search head helped a second reader at 4K

**4K passed. 16K missed.** [Plan](../tasks/00477-recsa-relay.md) ·
[Checks](../tasks/00477-recsa-relay.json) ·
[Address](../dev/recsa_proposal.py) · [Runner](../dev/recsa_relay.py) ·
[Tests](../dev/test_recsa_relay.py) · [Audit](../dev/audit489.py) ·
Source `a78d5bc5` · `exp/00489` ·
[Scores](/home/user/data/research/llm-fundamentals/exp_00489/001_relay/verified.json)

**Sending one predicted location raised interrupted recall from
1 to 25 of 128 stories at 4K.** Intact recall was 84 versus 81.
The sender on its own had answered 34 interrupted pairs and only
44 intact. Asking it to search while a separate model answered
gave 31 more combined wins [14, 48] than using its own predictions.
At 16K the location often missed the clue.

## Give a frozen reader one address

Use the two [F461](../00461-recsa-address/README.md) readers
trained to find earlier mentions, one with true training labels,
the other with displaced labels. Each sends the highest scoring
earlier position among the 64 leaves visited by head zero in
its last layer. F420 Learned opens that group in all heads and
layers only at the query, using [F438](../00438-recsa-force/README.md).
The sender and receiver see the same text. Neither uses the true
location. They never combine their next-word probabilities.

Counts require both edits to favor their corresponding answer.
Lead places extra words before the story. Gap places them between
the two mentions. Every column uses the same 128 open questions.
Free uses ordinary scores, Nearby moves the proposed location by
32 positions, and Known supplies the real location.

| Condition | Free | Sender alone | Relay | Displaced | Nearby | Known |
|---|---:|---:|---:|---:|---:|---:|
| Lead 4K | 81 | 44 | 84 | 81 | 82 | 88 |
| Gap 4K | 1 | 34 | 25 | 13 | 10 | 55 |
| Lead 16K | 77 | 16 | 74 | 81 | 80 | 86 |
| Gap 16K | 1 | 7 | 8 | 2 | 1 | 45 |

The 4K interrupted gains were **24 [15, 33]** against Free,
**12 [3, 21]** against Displaced and **15 [8, 23]** against Nearby.
At 16K they fell to 7 [1, 13], 6 [0, 12] and 7 [2, 13].
The 16K combined gain over Sender was 59 [45, 73], mostly from
preserving intact skills. Brackets use 5,000 paired bootstrap
draws over stories, preserving both placements.

## Where the address went

| Condition | Exact word /256 | Right group /256 | Both edits in right group /128 | Displaced both /128 |
|---|---:|---:|---:|---:|
| Lead 4K | 126 | 128 | 49 | 4 |
| Gap 4K | 81 | 83 | 34 | 17 |
| Lead 16K | 63 | 64 | 22 | 0 |
| Gap 16K | 22 | 24 | 8 | 3 |

At 4K the interrupted count met its 25-win threshold exactly.
At 16K the address test needed 32 pairs, and the answer test
needed 15. The Nearby control retained the original address
where flipping bit five would land in the future. This happened
on 0, 2, 2 and 2 of the 256 edits respectively.

The message fits in 12 or 14 bits. Generating it requires
another set of weights, an additional tree pass through the
last attention layer and rescoring up to 64 leaves. The receiver
uses the same number of group comparisons. These measurements
do not establish a speed advantage, ordinary language quality
or a first-place win over the full vocabulary. The test reuses
development edits. [F494](../00494-recsa-delegate/README.md)
checks other stories and ordinary text.

## Verification

Use [Makefile](Makefile) with F461 and listed prerequisites,
GPU 0, the F146 CACHE and fresh OUT. Run `make test preflight`,
review setup and admit, then `make run verify`. Sender paths,
recipient controls, causal isolation and equal group work passed.
A fresh process reproduced all outputs. Independent CPU checks
verified ranks, positions, counts, intervals and decisions.
Both development suites passed.
