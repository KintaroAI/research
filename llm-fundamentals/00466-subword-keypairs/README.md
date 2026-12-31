# F466 · A short message helps even when both stories share the same keywords

**Replication and matched-keyword tests passed. No new training.**
· [Plan](../tasks/00454-subword-keypairs.md)
· [Gates](../tasks/00454-subword-keypairs.json)
· [Panel](../dev/keypairs_panel.py)
· [Study](../dev/subword_keypairs.py)
· [Scoring](../dev/keypairs_score.py)
· [Tests](../dev/test_subword_keypairs.py)
· [CPU audit](../dev/audit466.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00466/001_keypairs/verified.json)

On **8,192 new passages**, JointBit saved **0.08555 bits per
next subword** against the last 16 literal IDs at the same 28
bytes and 16 reader positions. All weights stayed frozen from
[F463](../00463-subword-envelope/README.md). The learned-writer
advantage also replicated, saving 0.03802 over using another
trained compressor on native mean embeddings.

In **2,048 additional pairs**, the two stories would send
exactly the same two Rare keywords, down to token order.
The learned messages still carried useful differences. Swapping
the 28 bits within pairs raised average prediction cost by
**0.24930 bits**, and by **0.19835 bits** on targets absent
from either source and earlier answers. Every recent literal
remained correct. The two keyword controls remained identical
byte for byte.

## A direct check beyond keywords

On the matched panel, positive values give JointBit savings
with paired 95% bounds. New targets exclude any ID occurring
in the current 62-ID history, the partner's old 48 IDs or
already visible answers. There were 14,045 such targets.

| Reference | All eight immediate positions | New targets |
|---|---:|---:|
| Partner's signs | 0.24930 [0.23566, 0.26321] | 0.19835 [0.18095, 0.21593] |
| Two keyword literals | 0.08873 [0.07455, 0.10239] | 0.15682 [0.14089, 0.17198] |
| Two keywords with adapter | 0.08288 [0.07063, 0.09446] | 0.09505 [0.08088, 0.10904] |

All six gains exceeded 0.02 with positive lower bounds. The
result rules out explaining the benefit by just those two
selected IDs. Other lexical information, word order, style
and topic are all possible carriers. This comparison cannot
establish a shared vocabulary or semantic abstraction.

## Locked replication

The first 48 of 62 history IDs produce one 28-bit message.
JointBit uses the frozen F440 writer and F463 compressor,
MeanBit uses B's own mean embeddings per 15-ID block body
and each final ID, and Random keeps the initial JointBit
compressor. Each learned receiver turns 28 signs into two
positions, then B reads the latest 14 IDs literally. Rare
instead sends the two least frequent distinct IDs in the
older 48, with ties broken by recency. Tail adapts the two
actual IDs just before the last 14. Soft uses 28 FP16 values.
All forecasts read back the actual serialized fields.

Each cell gives **ordinary / matched** bits per subword.
Lower is better. The first eight predictions are scored
before each true target is revealed. Delayed scores the
eight after revealing 16 true continuations. Early repeats
occur only in the first 32 source IDs and contain an ASCII
letter. They exclude donor IDs, previous answers and IDs
seen over 400,000 times in training. The ordinary panel had
1,772 Early repeats and 28,329 New targets. The matched panel
had 589 Early repeats. Matching changes the story distribution,
so compare methods within each panel.

| History | Immediate | New | Early repeats | Delayed |
|---|---:|---:|---:|---:|
| Raw14 | 2.97779 / 2.85839 | 3.81714 / 3.71182 | 7.62826 / 6.64326 | 2.61846 / 2.50695 |
| Raw16 | 2.90102 / 2.78458 | 3.75633 / 3.64945 | 7.58376 / 6.60581 | 2.58876 / 2.47116 |
| Tail | 2.94668 / 2.82738 | 3.73084 / 3.62132 | 7.57326 / 6.60146 | 2.59975 / 2.48442 |
| RareLiteral | 2.89165 / 2.78575 | 3.78351 / 3.70359 | 6.34350 / 6.61256 | 2.57780 / 2.47514 |
| Rare | 2.89075 / 2.77990 | 3.72437 / 3.64181 | 6.37324 / 6.52858 | 2.56469 / 2.45913 |
| Random | 2.97917 / 2.85982 | 3.74619 / 3.63972 | 7.54157 / 6.55526 | 2.60416 / 2.49549 |
| MeanBit | 2.85348 / 2.73444 | 3.66855 / 3.56486 | 7.15324 / 6.13719 | 2.55557 / 2.44879 |
| JointBit | 2.81546 / 2.69702 | 3.64160 / 3.54676 | 6.79485 / 5.86306 | 2.54283 / 2.43441 |
| Soft | 2.75172 / 2.63821 | 3.60842 / 3.52245 | 6.41349 / 5.49226 | 2.51839 / 2.41269 |
| Huffman | 2.65306 / 2.53684 | 3.59022 / 3.48580 | 7.33465 / 6.32489 | 2.47483 / 2.35677 |
| Raw62 | 2.26801 / 2.17978 | 3.37970 / 3.29301 | 2.87909 / 2.55878 | 2.25715 / 2.16533 |
| RawSwap | 3.70341 / 3.16004 | 4.43630 / 4.00238 | 9.78386 / 8.16953 | 3.04637 / 2.67702 |
| JointBitSwap | 3.22692 / 2.94632 | 3.97900 / 3.74511 | 8.21903 / 6.98595 | 2.71053 / 2.52958 |

The ordinary panel used all F463 gates unchanged. Savings
for JointBit on the immediate targets follow. Early contrasts
use the restricted Early subset, and Swap exchanges just the
28 learned bits.

| Reference | Ordinary | Matched |
|---|---:|---:|
| Huffman | −0.16241 [−0.17343, −0.15120] | −0.16018 [−0.17556, −0.14539] |
| MeanBit | 0.03802 [0.03264, 0.04348] | 0.03742 [0.02974, 0.04514] |
| Random | 0.16371 [0.15716, 0.17029] | 0.16280 [0.15369, 0.17172] |
| Rare | 0.07529 [0.06695, 0.08333] | 0.08288 [0.07063, 0.09446] |
| RareLiteral | 0.07618 [0.06655, 0.08557] | 0.08873 [0.07455, 0.10239] |
| Raw14 | 0.16233 [0.15458, 0.17032] | 0.16137 [0.15042, 0.17196] |
| Raw16 | 0.08555 [0.07690, 0.09426] | 0.08756 [0.07583, 0.09903] |
| Raw62 | −0.54746 [−0.56103, −0.53361] | −0.51724 [−0.53723, −0.49675] |
| Soft | −0.06374 [−0.06830, −0.05918] | −0.05881 [−0.06547, −0.05225] |
| Tail | 0.13122 [0.12415, 0.13845] | 0.13036 [0.12041, 0.13959] |
| Delayed vs last 16 | 0.04593 [0.04095, 0.05100] | 0.03675 [0.02968, 0.04379] |
| Swap | 0.41146 [0.40070, 0.42231] | 0.24930 [0.23566, 0.26321] |
| Early vs last 16 | 0.78892 [0.70850, 0.86784] | 0.74276 [0.60853, 0.87801] |
| Early vs Swap | 1.42418 [1.31220, 1.53948] | 1.12290 [0.94679, 1.30528] |
| New vs last 16 | 0.11473 [0.10391, 0.12545] | 0.10268 [0.08816, 0.11717] |

Both panels independently cleared the required 0.02 against
raw 14, raw 16, Tail, RareLiteral, Rare and Swap. The Early
gains beat 0.20 against raw 16 and Swap. Both also cleared
the separate 0.02 gains over MeanBit and Random. All required
lower bounds were positive. MeanBit passed the main criteria
and Random failed. On ordinary Early repeats Rare actually
had a lower mean cost than JointBit. The binary channel did
better on average.

## Why the position limit matters

At the same 28 bytes, Huffman saved **0.16241 and 0.16018
additional bits per subword** over JointBit with 25.05 and
25.17 literal positions on average. Each packet pays six
bits for length, uses the longest fitting contiguous suffix
and pads with zeros. JointBit spends exactly 28 signs and
14 × 14 bits on the suffix. All formats have a fixed stride
and no per-passage index or delimiter. Soft costs 81 bytes,
raw 14 costs 25, and raw 62 costs 109, including padding.

| Method | Packet bytes, 12,288 rows | Extra weights, tables and calibration | Total excluding B |
|---|---:|---:|---:|
| Last 16 literals | 344,064 | 0 | 344,064 |
| Huffman | 344,064 | 10,000 | 354,064 |
| Two keyword literals | 344,064 | 40,000 | 384,064 |
| MeanBit | 344,064 | 4,319,344 | 4,663,408 |
| JointBit | 344,064 | 41,881,716 | 42,225,780 |

Charge B once at 27,058,176 parameter bytes for every
method. JointBit includes A, its frozen writer, the compressor
and receiver and one four-byte calibration value. Shared
tokenizer, optimizer state, working memory and filesystem
metadata are excluded. The result compares prediction under
limits on payload size and reader positions. Relative runtime
and overall system storage are separate questions.

## Story selection and checks

Use open shard 43. Exclude canonical document matches with
the F257 source shards and shard 42, covering all prior F463
stories. This checked 2,467,767 excluded document fingerprints.
Out of 100,000 candidates, remove three duplicates, 530 short
stories and 62 blank-line crossings. Shuffle one random
interior 86-ID window per remaining story. Keep a 9,216-row
ordinary reserve. From the rest, 4,297 distinct Rare tuples
had at least two stories. Reserve the first 2,560 such pairs,
one pair per tuple. Feasibility counts were checked before
registration without forecasts.

Exclude exact F257 training-stream hits on the older 48
IDs or the 16 most recent and next eight IDs together.
The 14,336 reserved stories had five first-span and 23
second-span hits. Drop 18 ordinary cases and nine whole
pairs. Take the first 8,192 ordinary survivors and 2,048
surviving pairs. Both panels are open development evidence.
Other studies may have seen this shard. The closed exam
stayed sealed.

All 16 original F463 F348 packet files and forecasts matched
exactly. Before scoring new learned messages, raw 62 saved
0.6330 and 0.6048 bits over raw 16, which saved 0.0768 and
0.0738 over raw 14. On Early repeats, raw 62 saved 4.7047
and 4.0470 against raw 16 and 6.9048 and 5.6107 against
swapping the old 48. Matched raw New savings against the
swap were 0.7094 [0.6760, 0.7432]. All gates passed.

Use `c77431ef` on the RTX 4090 with the F463 artifacts,
open JSON shards, F146 cache manifest and a fresh `OUT`.
Run `make test preflight`, check admission, then `make run
verify`. Three local tests, both shared suites, fresh replay
and the CPU audit passed. The audit checks canonical story
exclusions and token alignment, training hits, serialized
records, keyword identity, sample logits, costs and decisions.
Intervals resample whole pairs 5,000 times. They measure
variation over stories for one fixed model without adjustment
for the secondary comparisons.
