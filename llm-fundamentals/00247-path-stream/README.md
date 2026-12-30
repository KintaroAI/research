# F247 · Reopen old keys as each new byte arrives

**Negative for speed, passed fidelity** · [Plan](../tasks/00235-path-stream.md)
· [Streaming kernel](../dev/online_paths.py) · [Driver](../dev/path_stream.py)
· [Tests](../dev/test_path_stream.py) · [Audit](../dev/audit247.py)
· Source `2ccacb9e` · `exp/00247`
· [Verified records](/home/user/data/research/llm-fundamentals/exp_00247/001_online/verified.json)

**The online reader reopened old details and agreed on every
top byte with its own parallel implementation.** It used
40.75 MiB of persistent keys and values against Dense's 64 MiB
at 8K. Its 1.15× throughput missed the required 1.25× on both
starts. The matched fast Dense kernel changes the practical
conclusion from [F232](../00232-forest-stream/README.md).

## What happens on append

Write one normalized key and one value per head in the current
page. Raise the new entry's log weight from minus infinity to
zero. The reader can immediately see it. At the next 128-byte
boundary a full page enters the previous-block window. Keep
one preceding block in each of layers one to three and four
in layer four. The oldest excess block joins the remote cover.

With n retired blocks, keep bit_length(n) remote nodes. Each
node carries 128 weighted means. The schedule performs the
first n minus bit_length(n) merges in right-endpoint order,
smaller spans first at ties. That difference grows by zero
at powers of two and one at every other increment. No
insertion triggers a chain of carries or changes an existing
summary. A storage slot can be reused. An address continues
to designate the same historical interval.

In the last layer only, before reusing physical slots for the
parent and new page, copy both children to their permanent
device addresses. The path from a parent entry at heap index i
goes to 2i and 2i + 1. At each query, keep the original Recent
weighted reduction, then subtract the four selected parents
and add their exposed descendants in the same normalization.
Keep siblings and normalize again. The initial scores choose
the four strongest pooled keys per head without a count bonus.
The reader uses no information from later bytes.

## Numerical agreement

Run both original FP32 F157 starts on the RTX 3090 at batch
one. Pilot on report passage 256. Score all 8,192 positions
on 257 against independent parallel readers, including
[F240](../00240-path-prefill/README.md) for Key4. All reads
start with empty caches. There is no training or closed exam.

| Start | Reader | Stream bits/byte | Parallel bits/byte | Largest logit error | Rows over 0.001 |
|---|---|---|---|---|---|
| 1461 | Dense | 0.760018675 | 0.760018680 | 0.000244 | 0 |
| 1461 | Recent | 0.782805031 | 0.782804522 | 0.000154 | 0 |
| 1461 | Key4 | 0.783221873 | 0.783221419 | 0.000152 | 0 |
| 1462 | Dense | 0.752572813 | 0.752572923 | 0.000201 | 0 |
| 1462 | Recent | 0.779232904 | 0.779232531 | 0.000153 | 0 |
| 1462 | Key4 | 0.779717882 | 0.779717353 | 0.014536 | 1 |

The single exception was at zero-based query 5,642. Small
rounding differences can switch discrete paths, although the
trace here does not identify the cause. No most likely byte
changed. All loss differences were below 0.000001 bits per
byte. All block boundaries passed the 0.001 logit limit.

All 64 synthetic layouts matched the original intervals and
means, including every archived child. The worst discrepancy
against direct FP64 attention was 3.81 × 10⁻⁸ over 12 checks.
Opening paths changed sampled heads by at least 0.00546 in
maximum absolute output. Later edits left the prefix identical
and changed the suffix. The earlier pilot saw one and two
outlying positions for Key4, below the limit of eight. Four
unit checks including a synthetic GPU replay passed. Fresh
processes reproduced the results. CPU checks independently
recounted layouts, timing ratios and FP64 scores.

## Cost on one passage

| Start | Reader | µs per byte | Speed vs Dense | Live K/V MiB | Archive MiB |
|---|---|---|---|---|---|
| 1461 | Dense | 203.15 | 1.000× | 64 | 0 |
| 1461 | Recent | 171.84 | 1.182× | 8.75 | 0 |
| 1461 | Key4 | 176.59 | 1.150× | 8.75 | 32 |
| 1462 | Dense | 202.03 | 1.000× | 64 | 0 |
| 1462 | Recent | 170.79 | 1.183× | 8.75 | 0 |
| 1462 | Key4 | 176.14 | 1.147× | 8.75 | 32 |

Reserve 128 archive pages, write 106 distinct pages during 53
final-layer merges, and keep 11 active. Early layers make 56
merges each. The base live reads cost 29,589,504 legal key
scores per head over four layers against 134,234,112 for Dense.
Key4 also reconsiders live pooled scores and computes at most
48 further child dots per eligible last-layer head and position
with the unrolled six-level implementation. The addressable
archive grows linearly. The working cover grows logarithmically.

The table counts persistent K/V. Exclude weights, biases,
CUDA graph storage and scratch. The page reduction allocates
65 floats per head and page, plus a four-head output and four
log normalizers. The searching layer also buffers 128 scores
per head per live page, at most 22 KiB, and 11 page codes.
These are sizes of arrays. Total GPU allocation includes
other activations and graph reservations.

Warm single-step CUDA graphs for all occupied shapes. Time
the synchronized model, cache updates and host dispatch with
resident inputs in every order. Report median time over six
runs and median within-order ratios. Exclude initial reset,
capture, static geometry, transfers and scoring. Matching the
kernel across readers cut Dense time from F232's 3,102 µs
to about 203 µs on the same first start. Its speed changes
the baseline substantially. Reopening details added about 3%
to matched Recent time. This measures a stream of supplied
bytes on one passage. Sampling, training, off-device retrieval
and end-to-end generation require separate measurements.

## Reproduce

Use the [archived inputs](Makefile), topic environment and
verified F146 cache. Set CACHE to the absolute cache path.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
make test
../dev/venv/bin/python -B ../dev/test_path_stream.py
make preflight
```

Check the [admission criteria](../tasks/00235-path-stream.json)
before comparison.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
