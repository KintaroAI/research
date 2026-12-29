# F178 · Test attention algorithms without running the Transformer again

**Passed · 29 December 2026** · Source `exp/00178` · Capture `a2a388ed` · Replay `88ed6945` · [Plan](../tasks/00166-attention-replay.md) · [User guide](../../ATTENTION_REPLAY.md) · [Inspect the matrices](/home/user/data/research/llm-fundamentals/exp_00178/001_replay/comparison.html)

**One capture now supports repeated CPU comparisons with no model
weights or PyTorch.** The native and replayed answers agreed within
0.000003 across 8,192 sampled head queries. The previous query still
found most of the same peak blocks, but using it to assign the weights
more than doubled output error. The next question is whether we can
share the search alone.

## What is stored

The [capture](../dev/attention_capture.py) ran each frozen 3.22M
[F157](../00157-story-normalized-long/README.md) Dense reader once
per input, plus a suffix-edit check. Store the normalized query,
key, value and actual answer for each position and head, with the
original bytes. Two starts, validation row zero and report row 32,
four layers, four heads, length 8,192. The portable [pack](/home/user/data/research/llm-fundamentals/exp_00178/001_replay/pack/manifest.json)
is about 512 MiB. This is linear storage in sequence length.
It includes each current self key and full-model queries.
A previous attention matrix cannot identify the next query.

[Standalone replay](../dev/attention_replay.py) incrementally extends
a prefix index. Each selector receives the current query and a view
of the completed prefix. It returns exact positions or aligned summary
groups, optionally estimating their log masses. Only the evaluator
expands votes to dense rows. A skipped branch mean represents equal
weights within the branch. Future positions are zero. The reference
computes a full softmax directly from the recorded Q and K.

## Which reconstructions work?

Slashes separate 1461 and 1462 on the same report passage. Each
start contributes 128 evenly spaced queries in the second half
of each of 16 heads (2,048 total). TV is half the absolute probability
difference summed across keys and averaged over queries. Output error
is the combined error norm divided by the full output norm. Peak is
the fraction of queries where an exact read touched the strongest
remote block. All methods include the local 192 positions on average.

| Method | TV | Output error | Peak % | Exact old | Summaries | Index keys scored |
|---|---:|---:|---:|---:|---:|---:|
| Full | 0 / 0 | 0 / 0 | 100 / 100 | 5,952 | 0 | 0 |
| Local | .516 / .528 | .833 / .811 | 0 / 0 | 0 | 0 | 0 |
| Recent | .188 / .194 | .217 / .221 | 36.2 / 36.4 | 128 | 22.84 | 0 |
| Mean, drop skipped nodes | .436 / .443 | .644 / .629 | 77.5 / 78.0 | 128 | 0 | 45.72 |
| Tree | .173 / .181 | .189 / .195 | 77.5 / 78.0 | 128 | 22.84 | 45.72 |
| Time8 | .137 / .149 | .157 / .162 | 77.5 / 78.0 | 128 | 182.75 | 45.72 |
| Lag | .208 / .216 | .411 / .424 | 75.1 / 74.2 | 128 | 22.84 | 45.72 |
| Flat plug-in | .136 / .148 | .155 / .160 | 93.9 / 95.0 | 128 | 182 | 186 |

* Tree selects four 32-byte leaves with a mean-key beam. Unlike
  [F174](../00174-search-routes/README.md), this implementation skips
  scores at levels where every candidate fits. It produces the same
  selections. Time8 adds eight smaller time groups per rejected node.
  Here that change is measured separately in every head. [F177](../00177-search-groups/README.md)
  applied it in layer two only during full inference.
* The [flat plug-in](../dev/attention_example.py) scans all remote
  block means. Despite a higher peak hit rate it gained little on
  Time8 in output error. Index and payload reads count different
  operations. The flat scan would grow linearly per query.
* Lag uses the preceding query to select positions and assign weights
  on the current prefix. Layer four was particularly sensitive.
  Output error rose from .215 / .224 to .579 / .600. This control
  still has access to the current K and V. It does not simulate
  predicting the next token without any new input.

## One complete matrix

[Full.npy](/home/user/data/research/llm-fundamentals/exp_00178/001_replay/matrices/Full.npy)
and [Tree.npy](/home/user/data/research/llm-fundamentals/exp_00178/001_replay/matrices/Tree.npy)
are the complete 8,192 × 8,192 FP32 matrices for report-1461, layer 2,
head 1. Each is 256 MiB. The whole matrix had TV .06036 and relative
output error .09259. Every row normalized and had no future mass.
[Multiplying the exports by V](../dev/check_attention_matrices.py)
reproduced the compact outputs within 0.000000016. The browser
shows 64 adjacent rows, including byte-level zoom. All 448 displayed
method rows were checked against the numeric data. Offline tests
passed on 320, 375, 768 and 1280 pixel screens.

## Verification and limits

[Verified results](/home/user/data/research/llm-fundamentals/exp_00178/001_replay/verified.json) ·
[Setup](/home/user/data/research/llm-fundamentals/exp_00178/001_replay/setup.json) ·
[Benchmark](../dev/attention_benchmark.py) · [Tests](../dev/test_attention_replay.py)

* Future edits had no effect. All 11 forbidden selections were
  rejected. Reversing the signs of the values changed each head's
  answer by at least 0.164 in at least one coordinate on the probe.
  The maximum probability sum error was below 5e-16.
* The validation row matched F174 coverage and relative output error
  within 0.000000017. The verifier reran three positions per head
  and multiplied each expanded row by raw V. An independent review
  checked all archive hashes, 320 further dense rows and all 32
  aggregate TV and RMS scores. Seven CPU fixtures and the topic suite
  passed.
* The eight methods took about 61 seconds together on CPU with
  one BLAS thread, including scoring. This tests quality and read
  counts. It is not a GPU benchmark. The flat plug-in was quicker
  than Python tree descent here despite examining more keys.
* Replaying single heads does not propagate changes through later
  layers, infer a query for arbitrary new text or establish language
  quality. This uses only two passages on the open corpus. No
  Transformer updates or closed exam.

See [the guide](../../ATTENTION_REPLAY.md) for the short path.
To reproduce the experiment, use `make test capture preflight` with
the original F146 cache and F157 checkpoints, then `make run verify
demo page matrices check-matrices`. Only capture uses a GPU. The
study comparison additionally reads F174's saved scores.
