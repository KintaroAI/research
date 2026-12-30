# F408 · A literal tail retained more prediction value per byte

**Root failed. Tail passed.** [Plan](../tasks/00396-subword-payload.md)
· [Setup](../tasks/00396-subword-payload.json)
· [Inference](../dev/subword_payload.py)
· [Scoring](../dev/payload_probe.py)
· [Tests](../dev/test_subword_payload.py) · [CPU recount](../dev/audit408.py)
· Source `e0c5f6c5` · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00408/001_payload/verified.json)

**A 96-byte learned root kept 45.65% of the benefit of the
original words.** Storing the last 54 subwords literally in 95
bytes kept 85.66%. Lossless variable-length coding needed about
76 bytes per passage on average, including framing, a directory
and its share of the dictionary. The learned tree was useful for
retrieval. Its compressed payload lost too much information.

## Score each candidate from its stored contents

Replay [F386](../00386-subword-confirm/README.md)'s top two learned
addresses in each 24,576-passage bank. Each of 3,840 stories has its
earlier source present once and missing once. Store every payload in
advance. Open the two candidates and let the frozen F258 reader
price the observed 96-subword query after each. Use the lower
cost, then F386's unchanged rule for deciding how much to trust it.
There are 96 missing subwords between the source and the query.

[Soft](../00392-subword-donor/README.md) puts 75% on the selected
view when accepted, 6.25% otherwise. The other view sees the recent
query alone. Update the probabilities after observing each target.
Measure the average savings over the recent view on 32 targets.
Positive values mean better prediction. The same 256-byte learned
search key and the same index nodes are needed in every condition.
This test changes the bytes used *after* finding the two addresses.

| Payload | Per 64-ID record | Source present, bits saved per ID | Missing | Winner is source / 3,840 | Accepted / 7,680 |
|---|---:|---:|---:|---:|---:|
| Exact, full text | 112 bytes | .018757 | .002437 | 1,183 | 1,051 |
| Root, F367 Hybrid | 96 bytes | .008563 | .001979 | 1,104 | 583 |
| Tail, last 54 IDs | 95 bytes | .016068 | .002380 | 1,166 | 960 |

Compared to retaining 80% of Exact, Root fell .006443 bits short
[.005306, .007637]. Tail cleared the margin by .001062
[.000414, .001677]. Head to head, Tail saved .007505 more than
Root [.006114, .008899]. All three improved over the suffix in both
banks. Intervals resample the same 3,840 stories 5,000 times, holding
the banks and trained models fixed.

## Where the loss happened

Only **five of 26,496** distinct passages decoded in full from
Root, although 78.96% of individual IDs survived. Root changed
1,280 winners and 644 acceptance decisions relative to Exact.
Tail changed 483 winners and 221 decisions.

If we use the original words for selection, then substitute Root's
decoded text only at prediction, present savings improve to .009401.
The .000839 gain [.000167, .001495] recovers little of the loss
relative to Exact. Tail improves to .016601 with exact selection.
These are diagnostic interventions requiring the original payload.
A decision rule calibrated on full words may also misprice a
shorter or imperfect record.

## How much did lossless storage cost?

[F374](../00374-subword-usefulbits/README.md)'s canonical Huffman
code reproduced every ID. Charging two length bytes and a four-byte
offset per record, plus 10,000 shared dictionary bytes per bank,
gave **75.802 and 75.793 bytes** per row. Only seven rows in each
bank exceeded 96 bytes before sharing the dictionary. The largest
rows including offsets were 100 and 102 bytes. Fixed storage can
still matter when every record must fit one slot. These figures
exclude the common search index and model weights. The experiment
does not establish a latency advantage for any storage scheme.

## Reproduce

Use the verified F257, F258, F367, F386, F391 and F392 archives.
Choose fresh `OUT` for `make test preflight`, then `make run verify`
after admission. Qualification checks 2,048 prior roots and the
first 32 pricing and readout histories. Replay requires identical
bytes, probabilities and results, including the exact original
F392 costs. The CPU audit recounts lengths, choices, mixtures and
paired comparisons. No training or closed exam data.
