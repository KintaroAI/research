# Testing token-to-token attention without rerunning the model

[Long-context catalog](LONG_CONTEXT.md) · [F178 evaluation](llm-fundamentals/00178-attention-replay/README.md) · [Matrix explorer](/home/user/data/research/llm-fundamentals/exp_00178/001_replay/comparison.html) · [One search path](/home/user/data/research/llm-fundamentals/exp_00174/001_routes/comparison.html)

## Quick start

**Capture once. Change a search rule and replay the same queries.**
A prepared [capture](/home/user/data/research/llm-fundamentals/exp_00178/001_replay/pack/manifest.json)
contains the inputs and outputs of every head in two small pretrained
TinyStories models. Replay needs Python 3 and NumPy. It runs offline
on CPU. Start at the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pack="$HOME/data/research/llm-fundamentals/exp_00178/001_replay/pack"
python3 llm-fundamentals/dev/attention_replay.py "$pack" \
  --case report-1461 --layer 2 --head 1 --positions 4095,8191 \
  --methods Full,Local,Recent,Mean,Tree,Time8,Lag \
  --plugin llm-fundamentals/dev/attention_example.py \
  --out /tmp/my-attention
```

Choose `validation-1461`, `validation-1462`, `report-1461` or `report-1462`.
Layer and head numbers start at 1. Byte positions start at 0. Try
`--positions 4032:4096` for 64 adjacent rows. Use `--positions all`
for a whole matrix. Omit `--out` to keep just terminal metrics.

Each method writes a NumPy matrix of shape (requested rows, sequence
length). Columns are original token positions. Future entries are zero.
At 8,192 positions one whole FP32 matrix is 256 MiB per method.
A single row is 32 KiB. The exporter streams rows. For large contexts
use a few positions and keep the dense reference cost separate.

```python
import numpy as np

p = np.load("/tmp/my-attention/Tree.npy", mmap_mode="r")
print("Most attended positions in the last query", p[-1].argsort()[-8:][::-1])
print("Row sums", p.sum(axis=1))
```

`index.json` records positions and column names for `metrics.npz`.
`outputs.npz` has the resulting 64-number vectors. If you have your
own projected tensors, pass a single `.npy` file in place of the pack.
Use shape **[time, 3, head width]**, ordered Q, K, V. Supply one
causal head after position transformations, with standard dot-product
scaling. An arbitrary model may require different scaling, extra biases,
cross-attention masks or a different query-to-KV head mapping.

## Replay a frozen subword reader

[F496](llm-fundamentals/00496-subword-replay/README.md)
provides another [capture](/home/user/data/research/llm-fundamentals/exp_00496/001_replay/pack/manifest.json)
with 4,096 subwords per window, a 10,000-item text vocabulary
and four heads in each of four layers. The saved queries and
keys already include the dense model's rotary transformation.

```bash
pack="$HOME/data/research/llm-fundamentals/exp_00496/001_replay/pack"
python3 llm-fundamentals/dev/attention_replay.py "$pack" \
  --case validation --layer 2 --head 1 --positions 2047,4095 \
  --methods Full,Recent,Mean,Tree,Time8
```

Use `validation` for development and `report` for a second example.
[F498](llm-fundamentals/00498-subword-fidelity/README.md) tested
the ranking against running each method in every layer of the
same frozen reader. On 64 further windows the single-capture
ranking got all ten pair comparisons right for agreement with
the original distribution, seven for actual wordpiece loss and
only three for loss in the last quarter. Scoring 16 full
validation windows ranked all ten correctly on overall loss.
These were five related alternatives at 4K. Test other operators
separately. In particular the learned pooling and local ranks of
[F499](llm-fundamentals/00499-recsa-swap/README.md) require keys
and queries from **before** dense rotation.

## What information is available?

At position t, take the recorded query q and append just the new K and V
to a growing cache. The current position can attend to itself. An algorithm
may open earlier keys exactly, approximate a group or omit it. The evaluator
computes the real row after collecting the proposed reads.

```text
reference row    = softmax(q · K[0:t+1]ᵀ / sqrt(head width))
reference output = reference row × V[0:t+1]
summary score    = q · mean(K in group) / sqrt(head width) + log(group size)
```

The previous attention matrix alone loses information. Hold the prefix
fixed and change only the next query. All earlier rows stay identical,
but the new row can be completely different. A recorded query lets us
test that step without any model weights. A completely new text still
requires projection by a model. Every later query here came from the
original full model. Replaying a modified attention rule does not
propagate its errors to later layers. Use an [all-layer test](llm-fundamentals/00175-search-reader/README.md)
for that question.

## Plug in a new search rule

Copy [the flat block example](llm-fundamentals/dev/attention_example.py)
or save the following as a local Python file. Use its path with
`--plugin`. Only load trusted code.

```python
def select(q, memory, beam):
    # Open the first few old blocks exactly. Drop all other remote data.
    count = min(memory.cut, beam * memory.leaf)
    return [(i, 1) for i in range(count)]
```

* The argument `q` is the new query. `memory.length` counts visible
  positions including self. `memory.cut` is the exclusive end of
  remote history. The preceding complete 128-byte block and the
  causal current block are read automatically.
* `memory.keys(starts, widths)` fetches exact keys for width 1 or
  group means for aligned power-of-two ranges. A scalar width can
  serve many starts. Candidate key reads count separately from
  final payload reads. Avoid reading every key to decide which
  keys to read. The example deliberately scans all leaf means
  to provide a strong comparison.
* Return disjoint `(start, width)` pairs entirely below `memory.cut`.
  Width 1 opens an exact position, larger powers of two read one
  weighted summary. Each start must be a multiple of its width.
  An omitted region gets zero weight. The default limit is 4 × 32
  exact remote positions. Change it with `--beam`. The program
  checks this limit and reports additional probes and summary reads.
  It places no hard cap on those additional costs.
* To change weighting too, return `dict(cells=pairs, logits=scores)`
  with one finite, **unnormalized log mass** per pair. Include any
  size correction yourself. Exact local scores remain unchanged.
  The readout mixes all chosen keys and local positions in one softmax.
* A summary contributes its average value. The evaluator can therefore
  expand its weight evenly over its positions to compare with the dense
  matrix. Expansion belongs to scoring. It is unnecessary to produce
  the candidate vector. Candidates never receive the reference row.
  This is a trusted research interface, with accounting through its
  public methods. Python code is unsandboxed.

## Reading the metrics

| Measurement | Interpretation |
|---|---|
| TV | Half the sum of absolute probability differences on a row. Zero is exact. |
| Relative RMS | Combined output error norm divided by the full output norm. Values that look alike can make this small even with an inaccurate attention row. |
| Remote mass | Fraction of original distant probability recovered in exact reads. Approximate summaries get no credit. Undefined without remote history. |
| Peak | Did an exact read touch the remote 32-byte block with highest total original probability? |
| Exact old, local and summary reads | Number of entries used in the weighted output. |
| Index reads | Extra candidate keys scored before the final selection. The flat example scans all old blocks. Count these even if payloads are sparse. |

`Full` reads all positions. `Local` sees only the automatic recent window.
`Recent` opens the most recent four old blocks and keeps the rest
as summaries. `Mean` selects by the current query and drops skipped
branches. `Tree` makes the same selection and retains one summary for
each skipped sibling. `Time8` keeps eight time subgroups per skipped
sibling on the tested head. `Lag` runs Tree with the **preceding**
query for selection and weighting on the current prefix.

## Capture or rerun the study

The [capture script](llm-fundamentals/dev/attention_capture.py)
uses the two [F157](llm-fundamentals/00157-story-normalized-long/README.md)
checkpoints and the F146 cache. Follow [the experiment Makefile](llm-fundamentals/00178-attention-replay/Makefile).
Only `make capture` needs the frozen models and a GPU.
The archive contains NumPy arrays and a hash manifest. The main
[replay module](llm-fundamentals/dev/attention_replay.py) is self-contained.
For a fast loop copy the pack to local storage once. Do not overwrite
the original captures when experimenting.

## Increase a query's budget

[Design proposals and evidence](ATTENTION_BUDGETS.md) · [Rare changes in video](LONG_CONTEXT.md#still-scenes-and-rare-changes)

[Explore one query interactively](/home/user/data/research/llm-fundamentals/exp_00182/001_budget/comparison.html)
or reuse the [F182 selector](llm-fundamentals/dev/attention_progressive.py)
with `--plugin llm-fundamentals/dev/attention_progressive.py --beam 16`.
The selector treats the last argument as a total number of remote
leaves. It keeps a queue for the current query and retains all old
details. This example uses one saved head, with the repository root
as the working directory.

```python
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, 'llm-fundamentals/dev')
from attention_replay import load_head, Prefix, Memory, attend, dense
from attention_progressive import Search

pack = Path.home() / 'data/research/llm-fundamentals/exp_00178/001_replay/pack'
z, _ = load_head(pack, 'report-1461', layer=2, head=1)
t = 8191
q = z[t, 0].astype(float)
index = Prefix(len(z), q.size)
index.extend(z[:t+1, 1:])
search = Search(q, Memory(index))
for n in [0, 4, 16, 64, search.limit]:
    search.refine(n)
    y, x, widths, weights, exact, summaries = attend(q, search.mem, search.cells(), n)
    print(n, 'leaves', exact, 'exact older bytes', summaries, 'summaries')
# Full reference for verification only
_, target = dense(q, z[:t+1, 1:].astype(float))
np.testing.assert_allclose(y, target, atol=1e-12, rtol=0)
```

At full budget the order of summation can differ. On this fixed
history the output agreed to floating point precision. A larger
budget cannot recover data discarded from the index, undo errors
from earlier layers, or ensure a better answer on every intermediate
step. See the [results](llm-fundamentals/00182-attention-budget/README.md).
