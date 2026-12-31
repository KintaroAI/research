# F463 · A 28-bit message beats the two literal IDs it replaces

**Primary passed. Learned writer advantage passed.**
· [Plan](../tasks/00451-subword-envelope.md)
· [Gates](../tasks/00451-subword-envelope.json)
· [Driver](../dev/subword_envelope.py)
· [Training](../dev/envelope_fit.py)
· [Storage](../dev/envelope_wire.py)
· [Reader](../dev/envelope_io.py)
· [Scoring](../dev/envelope_score.py)
· [Tests](../dev/test_subword_envelope.py)
· [CPU audit](../dev/audit463.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00463/001_envelope/verified.json)

**A second Transformer benefited from a short binary description
of earlier text.** JointBit sent 28 bits about 48 old subwords
alongside 14 recent literal IDs. This cost exactly 28 bytes
and used 16 reader positions. Against the last 16 literal IDs
at the same costs it saved **0.06114 and 0.08023 bits per
predicted subword** on two open panels. When the answer occurred
nowhere in the input, the donor’s old 48 IDs or the visible
answers, savings were 0.10003 and 0.10496.

**The result depends on the position budget.** At the same
28 bytes, Huffman could supply 24.61 and 25.18 literal IDs
on average. It saved 0.16072 and 0.16785 more bits per target
than JointBit. The binary writer also requires extra weights.
This is evidence for a compact communication channel under
two constraints. It leaves open whether separate models could
learn a common vocabulary without a shared loss.

## Next-subword predictions

Each cell gives bits per subword on F348 / F430. Lower
is better. Score the immediate eight targets, revealing
each true ID after prediction. Delayed scores the next
eight after 16 visible continuations.

| History | Immediate | First | Early repeats | New | Delayed |
|---|---:|---:|---:|---:|---:|
| Raw14 | 3.13771 / 2.92871 | 3.23846 / 3.02994 | 7.25960 / 7.61868 | 4.17493 / 3.79786 | 2.79270 / 2.55680 |
| Raw16 | 3.06359 / 2.85033 | 3.13889 / 2.91653 | 7.16410 / 7.55570 | 4.10780 / 3.73524 | 2.76490 / 2.52902 |
| Tail | 3.13463 / 2.89792 | 3.22328 / 2.97701 | 7.18718 / 7.53694 | 4.10637 / 3.71801 | 2.79172 / 2.56703 |
| RareLiteral | 3.06842 / 2.84003 | 3.15286 / 2.93519 | 6.29106 / 6.08282 | 4.13826 / 3.76647 | 2.76169 / 2.52637 |
| Rare | 3.08951 / 2.83560 | 3.17915 / 2.92276 | 6.30569 / 6.11676 | 4.10397 / 3.71175 | 2.76395 / 2.53699 |
| Random | 3.16260 / 2.92809 | 3.25771 / 3.02172 | 7.17936 / 7.50194 | 4.12610 / 3.73292 | 2.79467 / 2.56781 |
| MeanBit | 3.04025 / 2.80557 | 3.11413 / 2.86807 | 6.76794 / 7.01180 | 4.03903 / 3.65050 | 2.74712 / 2.51401 |
| JointBit | 3.00245 / 2.77010 | 3.06244 / 2.80503 | 6.46612 / 6.67925 | 4.00777 / 3.63028 | 2.73542 / 2.49931 |
| Soft | 2.93611 / 2.70558 | 2.97294 / 2.73534 | 6.00144 / 6.19752 | 3.97065 / 3.59362 | 2.70869 / 2.47976 |
| Huffman | 2.84173 / 2.60225 | 2.85218 / 2.60555 | 6.99122 / 7.23469 | 3.94065 / 3.55133 | 2.66520 / 2.42206 |
| Raw62 | 2.44846 / 2.25677 | 2.42747 / 2.22704 | 2.87235 / 2.67427 | 3.71913 / 3.34514 | 2.45288 / 2.23528 |
| RawSwap | 3.92083 / 3.61513 | 4.13091 / 3.89933 | 9.44155 / 9.82574 | 4.97518 / 4.34140 | 3.24963 / 2.95360 |
| JointBitSwap | 3.40496 / 3.16358 | 3.53970 / 3.33199 | 7.82538 / 8.14916 | 4.39509 / 3.93981 | 2.90463 / 2.66405 |

Early counts 1,932 / 791 targets containing an ASCII letter,
with at most 400,000 training occurrences. They occur among
the oldest 32 IDs only, excluding earlier answers and the
donor's 48 old IDs. New excludes all 62 earlier IDs as well,
leaving 28,553 / 14,670 targets. Masks are applied after
prediction. The Rare keyword controls did better than
JointBit on Early repeats while losing on average.

## Savings from the learned signs

Positive numbers favor JointBit. Paired 95% intervals are in
brackets. Swap changes only the 28 bits, using a passage half
a panel away. Every literal and forecast target stays fixed.

| Reference | F348 | F430 |
|---|---:|---:|
| Last 14 | 0.13526 [0.12699, 0.14325] | 0.15861 [0.14748, 0.16976] |
| Last 16 | 0.06114 [0.05232, 0.06981] | 0.08023 [0.06831, 0.09216] |
| Adapted last 16 | 0.13217 [0.12506, 0.13893] | 0.12782 [0.11802, 0.13740] |
| Rare literals | 0.06597 [0.05647, 0.07572] | 0.06993 [0.05647, 0.08345] |
| Adapted Rare | 0.08706 [0.07908, 0.09488] | 0.06550 [0.05378, 0.07700] |
| Swap | 0.40251 [0.39127, 0.41365] | 0.39348 [0.37757, 0.40932] |
| MeanBit | 0.03780 [0.03227, 0.04319] | 0.03547 [0.02768, 0.04283] |
| Random | 0.16015 [0.15345, 0.16673] | 0.15798 [0.14843, 0.16722] |
| Soft | −0.06634 [−0.07102, −0.06175] | −0.06452 [−0.07127, −0.05781] |
| Huffman | −0.16072 [−0.17149, −0.15007] | −0.16785 [−0.18207, −0.15338] |
| All 62 | −0.55400 [−0.56922, −0.53994] | −0.51334 [−0.53225, −0.49407] |
| Last 16, Early | 0.69798 [0.62865, 0.76466] | 0.87645 [0.74376, 1.01003] |
| Swap, Early | 1.35926 [1.25790, 1.46475] | 1.46992 [1.31303, 1.62849] |
| Last 16, New | 0.10003 [0.08914, 0.11041] | 0.10496 [0.09088, 0.11941] |
| Last 16, delayed | 0.02948 [0.02457, 0.03430] | 0.02971 [0.02239, 0.03678] |

JointBit cleared the required 0.02 gain over raw 14 and 16,
both Rare versions, Tail and displaced signs. It also cleared
0.20 on Early repeats against raw 16 and displacement. The
lower bounds were positive on both panels. MeanBit passed
those same tests. Random failed. Soft passed the forecast
criteria at 81 bytes. The separate learned-writer comparison
required beating both Random and MeanBit by 0.02. JointBit
saved 0.03780 and 0.03547 over MeanBit, the closer control.

JointBit used 8,141 distinct codes in 8,192 F348 cases and
4,090 in 4,096 F430 cases. The fraction of positive signs by
bit ranged from 26.35% to 79.36% and 22.73% to 65.04%.
Displaced pairs differed by 13.28 and 13.40 bits on average.
No bit was constant. Random gave 8,192 and 4,095 distinct
codes despite poor forecasts. Counting distinct codes alone
would have missed the performance difference.

## Storage on disk

The input files contain fixed-stride records and use a
shared method per file. Each 14-bit ID and each sign is
packed in order, most significant bit first. The record
order identifies passages. This costs zero delimiter, length
or offset bits for JointBit and Raw16. Each Huffman packet
includes a six-bit count and pads to 224 bits with zeros.
Soft packs 28 FP16 values and 14 literals with four padding
bits. Raw14 and Raw62 each have four padding bits too.
All reported forecasts use files read back from disk.
A received code has no direct access to the original 48 IDs.

Count 12,288 records per method. Incremental bytes include
FP32 parameters for any extra model and the cost of a
frequency or code-length table where applicable. All methods
share the tokenizer and B. The last column adds B's 27,058,176
parameter bytes. Counts exclude optimizer state, training
artifacts, working memory and filesystem metadata.

The verified accounting covers parameter bytes and lookup
tables. The totals below add **four fixed bytes** for JointBit,
Random and Soft. Their F440 writer needs a calibration value
outside its parameter list. The archived value
`0.02075638622045517` round-trips exactly in FP32. The
receiver scale can be recomputed from the shared B table.
Neither scale is sent with each passage.

| Format | B/row | Packet bytes | Extra weights | Tables and scale | Incremental bytes | Including B |
|---|---:|---:|---:|---:|---:|---:|
| Raw14 | 25 | 307,200 | 0 | 0 | 307,200 | 27,365,376 |
| Raw16 | 28 | 344,064 | 0 | 0 | 344,064 | 27,402,240 |
| Tail | 28 | 344,064 | 2,101,248 | 0 | 2,445,312 | 29,503,488 |
| RareLiteral | 28 | 344,064 | 0 | 40,000 | 384,064 | 27,442,240 |
| Rare | 28 | 344,064 | 2,101,248 | 40,000 | 2,485,312 | 29,543,488 |
| Random | 28 | 344,064 | 41,881,712 | 4 | 42,225,780 | 69,283,956 |
| MeanBit | 28 | 344,064 | 4,319,344 | 0 | 4,663,408 | 31,721,584 |
| JointBit | 28 | 344,064 | 41,881,712 | 4 | 42,225,780 | 69,283,956 |
| Soft | 81 | 995,328 | 41,881,712 | 4 | 42,877,044 | 69,935,220 |
| Huffman | 28 | 344,064 | 0 | 10,000 | 354,064 | 27,412,240 |
| Raw62 | 109 | 1,339,392 | 0 | 0 | 1,339,392 | 28,397,568 |

JointBit's extra weights include all 6,764,544 parameters
of A, the frozen 2,626,048-parameter writer, and 1,079,836
parameters of compressor and adapter. If A and the writer
are already available, only 4,319,344 extra parameter bytes
are needed. Equal packet bytes do not equalize compute,
model size or latency. The comparison with MeanBit also
changes embedding source and previous writer training.

## How the message traveled

Take 62 consecutive subwords immediately before each forecast.
The sender sees only the oldest 48, as three blocks of 16.
For JointBit use the frozen [F440](../00440-subword-courier/README.md)
writer trained on A for both reconstruction and continuation.
For each block send its first 15 through that writer and take
A's own embedding of the final ID. MeanBit forms the same
six vectors using B's mean embedding of 15 and its literal
embedding. Each vector is normalized independently.

A trainable network with 512 hidden units reads all six
vectors in order and produces 28 tanh values. JointBit and
MeanBit send their signs. The straight-through gradient uses
the derivative through tanh while the receiver gets only
−1 or +1 for each bit. Random freezes the initial compressor
on the Joint features. Soft uses 28 FP16 values instead.
A separate adapter with 512 hidden units transforms each
message into two positions in B. Append the most recent
14 literal embeddings to give 16 positions.

Rare selects two distinct IDs with the lowest F257 training
counts in the 48, breaking ties by recency and transmitting
in chronological order. Score these as literals and through a
trained adapter. Tail uses the same adapter architecture on
the actual two IDs before the final 14. Each of these adapters
sees B's embeddings of its two received IDs.

Keep both language models and A's Joint writer frozen.
Train the six fits independently on identical batches with
next-eight cross-entropy. Each gets 6,144 updates of 256
windows and one seed. Use AdamW, gradient norm limit one,
192 warmup updates to 0.0005 and cosine decay to 0.00005.
Read pilot costs at 1,536 and 6,144 updates. Evaluate the
terminal weights without selection.

Use 1,572,864 distinct F440 listener offsets sampled from
1,794,495 eligible. Allow overlap. Exclude the same 476
types and blank-line crossings as
[F453](../00453-subword-rehearse/README.md). Exclude starts
matching the first eight IDs of any old 16-ID block in the
pilots or reports at this alignment. Both language models
share a vocabulary and training distribution. These reused
open panels measure development performance. The closed
exam stayed sealed.

## Checks and reproduction

Replayed the 16-literal forecasts from packed bytes exactly.
All 62 raw IDs saved 0.6151 and 0.5936 bits over 16 and
4.2918 and 4.8814 bits on Early repeats. The corresponding
Early gains over swapping the 48 older IDs were 6.5692 and
7.1515. Last 16 saved 0.0741 and 0.0784 bits over last 14.
All raw gates cleared their required margins with positive
lower bounds. Verified first-prediction causality, six
disposable updates, exact field recovery and frozen parameters.

Use source `426775f7`, F453 and its dependencies, a fresh
`OUT` and an RTX 4090. Run `make test preflight`, check
admission, then `make run verify`. Both shared suites,
six CPU tests, fresh packet and forecast replay, and the
independent CPU audit passed. The audit recounts offsets,
parses all delivered fields, checks the longest Huffman
suffixes, verifies byte costs and sampled logits, and
recomputes intervals and outcomes. Confidence intervals
use 5,000 bootstraps of donor pairs. They do not measure
variation across seeds or adjust for secondary comparisons.
