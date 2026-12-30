# How should a Transformer keep and revisit its own history?

**29 December 2026 · 19:51–21:51 Chicago time** · [Previous findings](TREE_RESEARCH.md)
· [Persistent summaries](LEARNED_SUMMARIES.md#an-append-only-tree-with-a-learning-reader)
· [Attention budget](ATTENTION_BUDGETS.md)

[Interactive guide](/home/user/data/research/2026-12-29-fold/index.html)
· [Offline ZIP with code and evidence](/home/user/data/research/2026-12-29-fold.zip)
· [Experiment index](#findings)
· [Reproduction](#reproduction)

**Keep recent text exact. Summarize older blocks once. Let the last
attention layer reopen four paths per head.** This is the configuration
we recommend for recalling details in 8,192-byte prompts.
The clearest evidence comes from switching search on and off with
the *same weights*. It recovered 121 and 132 additional name pairs
on the two starts, losing no previous win.

## What changed when we opened the tree?

In [F248](llm-fundamentals/00248-path-deploy/README.md), every reader
processed every position. We used a four-layer, width-256 TinyStories
Transformer with four heads. Each start produced two checkpoints after
5,000 more updates on identical bytes, one with full attention and one
with the Recent tree. Key4 uses the Recent checkpoint without further
training. Dense uses fused FlashAttention.

| Reader | Pairs won out of 256 | Ordinary text, bits per byte ↓ | 8K throughput vs Dense | Private graph pool |
|---|---|---|---|---|
| Dense | 168 / 212 | 0.77077 / 0.76379 | 1.00× | 174 MiB |
| Recent, summaries only for old history | 63 / 90 | 0.76612 / 0.75967 | 1.41× / 1.42× | 174 MiB |
| Key4, reopen four paths | **184 / 222** | 0.76640 / 0.76007 | **1.26× / 1.26×** | 256 MiB |

Each cell lists starts 1461 and 1462 in order. A story has two versions.
Change only the earlier name. To win, the reader must prefer the matching
whole spelling in **both** versions. There are 800–1,279 intervening bytes.
Every earlier spelling starts inside summaries on the final read.
The model never gets its address. This measures sensitivity to a detail
in context. Unrestricted generation and long-term learning remain open.

Key4 won more pairs than Dense on both starts, but the second paired
95% interval reaches zero. The small ordinary-text advantage over Dense
was already present with search off. Recent was faster on that task.
The prompt speed comparison used warm, resident batches of two with BF16
inference on one RTX 3090. Three of eighteen timings on the first start
fell below 1.25×. Graph pools grew with search.

## How a new byte enters the tree

[Fold128](llm-fundamentals/00223-fold-front/README.md) moves its older
bands with the current block. A group can mean something different at
the next boundary. [Recent](llm-fundamentals/00230-forest-frontier/README.md)
gives each finished interval a permanent address within the prompt.

1. Write the new key and value in the current 128-byte block. Keep the
   preceding block exact in layers 1–3 and the preceding four exact in
   layer 4. Repeated phrases keep separate addresses.
2. When a complete block leaves this window, add it to the older history.
   A merge joins two adjacent equal-sized groups. Concatenate their 128
   entries apiece, then average adjacent pairs to get 128 parent entries.
   Earlier summaries remain unchanged. Only the final layer needs
   a searchable archive of both children in the online implementation.
3. Spread the merges over arrivals. With `m` older blocks keep
   `bit_length(m)` groups. Adding one older block triggers **zero or one**
   merge. At eight blocks the reader keeps finer detail near the present.

```text
Older blocks       Visible groups, oldest first         Merge on this arrival
7                  ABCD  EF  G                          E and F
8                  ABCD  EF  G  H                       none
9                  ABCD  EF  GH  I                      G and H
10                 ABCD  EFGH  I  J                     EF and GH
```

4. For each eligible query and head in layer four, choose the four
   highest dot products between the query and pooled keys. This ranking
   omits the group-size bonus. Compare both children at each fork, follow
   the stronger child to an individual key and retain the sibling as a
   vote. All unopened regions still vote.
5. Give an entry covering `w` bytes weight proportional to
   `w × exp(q · mean_key / √64)`. Replace each opened parent with its
   descendants and normalize once. Every past byte belongs to one entry.
   A rare detail may still be hidden if its starting mean scores poorly.

The [interactive guide](/home/user/data/research/2026-12-29-fold/index.html)
lets you advance a block at a time. Under **Follow a real path to a single
key**, switch between spelling, start, head and path. Story 3 illustrates
a rescue. Story 21 illustrates why one query alone can be misleading.

## Where the work goes

At fixed width, head count, block size and number of paths, the initial
cover has O(log n) entries per query. Selecting four winners takes four
linear scans over that cover. Each descent scores two children per level
and has at most logarithmic depth. The [parallel implementation](llm-fundamentals/dev/precision_kernel.py)
builds a linear-size hierarchy and performs **O(n log n) attention work**
for a prompt of length n. It never forms a full attention matrix for the
tree reader. The parallel search buffer can also take O(n log n) space.
The projections and feed-forward layers remain dense in model width.
The measured kernel supports power-of-two capacities from 1K to 32K.

* **Streaming.** The [online reader](llm-fundamentals/00247-path-stream/README.md)
  keeps O(log n) live groups and an O(n) archive for exact descent.
  At 8K, persistent FP32 keys and values took 8.75 MiB live plus 32 MiB
  archived, against 64 MiB for Dense. With matched kernels it reached
  1.15×, below the 1.25× target. This supersedes the speed comparison in
  [F232](llm-fundamentals/00232-forest-stream/README.md). One supplied
  passage, unadapted weights and batch one limit the result.
* **Training.** On a 4090 the 5,000 steps took about 84 seconds for
  [Dense](llm-fundamentals/00231-fold-tune/README.md), 122 for
  [Recent](llm-fundamentals/00238-recent-tune/README.md) and 226 for
  Fold128. Search was only applied at inference. The timings include
  checks and checkpoint saves. No training speedup was demonstrated.
* **Lifetime.** Within a stream, an old address remains stable. During
  training the model rebuilds its summaries for each prompt. Whether
  a changing reader can interpret yesterday's frozen summaries remains
  [an open question](LEARNED_SUMMARIES.md#what-stays-frozen).

## What did search retrieve?

These diagnostics used the original frozen starts and scored the answer
queries in the last layer. Their numbers are separate from the trained
full-prompt comparison above.

* [F242](llm-fundamentals/00242-path-transfer/README.md) found 203 and
  199 wins with four paths. Moving the same choices to other addresses
  at equal search cost gave 79 and 80. In [F251](llm-fundamentals/00251-path-hit/README.md),
  keeping only selected intervals touching the name preserved 123 of 124
  and 119 of 121 rescues. Those intervals can also contain neighboring
  bytes and contextual states.
* [F255](llm-fundamentals/00255-path-values/README.md) got just 131
  pairs on each start with exact keys and parent values. Swapping the
  final sibling values brought performance below the closed tree.
* [F256](llm-fundamentals/00256-path-detail/README.md) stored one small
  difference between siblings. Given their mean M and half-difference
  D = (L − R) / 2, retrieve L as M + D and R as M − D. Repeat down the
  path. Quantizing each 64-component D to 64 signed bytes and a four-byte
  scale used 68 bytes where two FP32 values used 512. This **13.28%**
  applies to archived values alone. Keys stayed exact. All 512 paired
  decisions matched Key4. Scores can change. Total GPU savings remain
  unmeasured.
* [F250](llm-fundamentals/00250-path-order/README.md) made initial
  groups eight times wider and let both children compete for further
  splits. Spending more splits early restored 199 and 204 wins. After
  choosing the first 32 entries, [F253](llm-fundamentals/00253-path-descend/README.md)
  ranked only their descendants. It kept every paired decision across
  two widths and starts with under 15% of the ranking inputs. Key dot
  counts stayed the same. A complete reader still needs timing.

## Why we stop the quality claim at 8K

Two lengths matter independently. A **larger gap** moves the cue farther
from its use. A **longer prompt** can move both mentions to unfamiliar
positions while keeping their gap fixed.

* Beyond 1,280 intervening bytes, Dense itself won 47 and 56 of 96
  pairs. [F235](llm-fundamentals/00235-deep-names/README.md) stopped
  because one start missed the minimum of 48.
* Adding earlier text while holding the gap fixed took Dense from 84 and
  104 of 128 at 8K to zero and one at both 16K and 32K in
  [F249](llm-fundamentals/00249-path-length/README.md). Assigning later
  position codes to the *same 8K bytes* also broke Dense in
  [F252](llm-fundamentals/00252-path-position/README.md). Three attempted
  position fixes failed the pilot. Positions alone can induce failure.
  Additional distractors may still matter.
* [F254](llm-fundamentals/00254-path-learn/README.md) trained at 16K
  for another 1,000 updates. Later-half Dense loss fell by over half,
  but it recovered just 3 and 6 pairs. All six reader and start combinations
  regressed on 8K text. Every update was clipped. The 16K search comparison
  remains unresolved. The 1.69× and about 2.65× figures at 16K and 32K in
  [F244](llm-fundamentals/00244-path-precision/README.md) measure speed only.

**Next test.** Freeze the 8K reader. Learn a correction to position codes
only beyond byte index 8,191. Verify unchanged 8K outputs, then qualify
Dense at 16K on both names and ordinary text before comparing tree readers.
Reserve fresh prompts for confirmation. These studies repeatedly used
open development material. The closed exam stayed sealed.

## Starting questions

Start with the two frozen [F157 models](llm-fundamentals/00157-story-normalized-long/README.md).
In [F223](llm-fundamentals/00223-fold-front/README.md), Fold128
came close to Dense on distant names near the start of the prompt.
[F221](llm-fundamentals/00221-name-place/README.md) showed that adding
real preceding text could change the outcome dramatically.

1. Move the original questions late in the prompt. Check both name
   distances against the same Dense weights.
2. Move the first mention to unpredictable pages in new stories.
   Requalify Dense before interpreting failures.
3. Write completed nodes once and keep their children available.
   Check what a large merge costs and what happens when a query
   opens selected branches. Compare against moving Fold bands.
4. Use the strongest qualified controls to decide what to adapt.
   Count losses of previously correct answers alongside gains.

Keep duplicate occurrences separate. Use only open material.
The [general RAG indexing question](OPEN_QUESTIONS.md#can-rag-index-and-retrieve-a-growing-stream-in-on-log-n-total-work)
is for later.

## Findings

* [F227](llm-fundamentals/00227-fold-placement/README.md) · Fold128 kept 122 and 118 medium pairs and 83 and 78 far pairs at 1.26× Dense prompt speed. Front64 saved 22 and 31 more far pairs than Fold64 at equal slots.

* [F228](llm-fundamentals/00228-fold-scatter/README.md) · Fresh far pairs fell from 109 and 114 for Dense to 59 and 68 for Fold128. Both stayed above 120 medium pairs.

* [F229](llm-fundamentals/00229-forest-replay/README.md) · Opening three high-mass nodes cut error by 12.08% and 14.50% versus roots alone but lost to opening recent nodes by 1.68% and 0.74%.

* [F230](llm-fundamentals/00230-forest-frontier/README.md) · Recent kept 113 and 103 far pairs against Dense 106 and 103 at 1.57× prompt speed. Its last layer preserved 115 of 128 first mentions individually.

* [F231](llm-fundamentals/00231-fold-tune/README.md) · Fold128 beat continued Dense by 0.00372 and 0.00357 bits per byte. Scattered far pairs were 52 and 68 versus 101 and 116 for Dense.

* [F232](llm-fundamentals/00232-forest-stream/README.md) · Recent used 8.75 MiB versus 64 MiB at 8K by dropping merged children. The initial 3.67× speed estimate fell to 1.18× for Recent after matching the Dense kernel in F247.

* [F233](llm-fundamentals/00233-fold-depth/README.md) · Restoring Dense in layer four alone lifted 59 and 68 to 105 and 108 far pairs. Restoring the earlier three alone gave 62 and 76. Early layers mattered more for ordinary loss.

* [F234](llm-fundamentals/00234-forest-window/README.md) · Recent kept 85 and 87 far pairs versus Dense 109 and 114. For the 46 names compressed during scoring it kept just 12 and 14. Window cost 0.702 and 0.556 extra bits per byte.

* [F235](llm-fundamentals/00235-deep-names/README.md) · Dense won 47 and 56 of 96 names beyond direct reads. One start missed the 48-win floor, so no tree comparison ran.

* [F236](llm-fundamentals/00236-forest-paths/README.md) · Key32 lifted 85 and 87 pairs to 109 and 110. Four paths per head alone got 108 on both starts against 109 and 114 Dense.

* [F237](llm-fundamentals/00237-forest-archive/README.md) · At 8K the host archive added 0.14% median streaming time. Fetching a leaf took 26 µs and gathering the full last layer plus one read took 2.23 ms.

* [F238](llm-fundamentals/00238-recent-tune/README.md) · After 5,000 updates Recent reached 0.75349 and 0.74420 bits per byte. Scattered far pairs fell to 81 and 85 against targets of 88 and 93.

* [F239](llm-fundamentals/00239-path-fidelity/README.md) · Key4 cut divergence to the full last layer from 0.08927 and 0.07709 bits to 0.01987 and 0.01108. The long-gap name test stays blocked.

* [F240](llm-fundamentals/00240-path-prefill/README.md) · Key4 kept 108 of 128 far pairs twice at 1.75× Dense prompt speed on the 3090. Peak memory was 1,210 and 1,222 MiB against 262 and 274.

* [F241](llm-fundamentals/00241-path-adapt/README.md) · After training, Key4 lifted 81 and 85 scattered pairs to 102 and 109. Displaced search gave 81 and 85. Shifted far pairs improved by two on each start.

* [F242](llm-fundamentals/00242-path-transfer/README.md) · Key4 got 203 and 199 of 256 pairs against Base 79 and 79, shifted starts 79 and 80, Dense 178 and 206. Gaps were 800–1,279 bytes.

* [F243](llm-fundamentals/00243-path-gate/README.md) · At 10% of eligible head queries on text and 21% on names, Peak won 106 and 104 pairs. It retained 42% and 34% of the ordinary fidelity gain.

* [F244](llm-fundamentals/00244-path-precision/README.md) · BF16 Key4 ran at 0.98× Flash Dense at 2K, 1.05× at 4K, 1.26× at 8K, 1.69× at 16K and about 2.65× at 32K. Quality was checked only at 8K.

* [F245](llm-fundamentals/00245-path-combined/README.md) · Trained Key4 got 186 and 221 of 256 pairs vs continued Dense 168 and 211. Loss was 0.00426 and 0.00377 bits/byte lower at 1.44× Dense FP32 speed.

* [F246](llm-fundamentals/00246-path-coarse/README.md) · Key4 retained 171 and 173 of 256 pairs at twice the group width. At four times it missed with 151 and 148. Key32 recovered 178 and 185.

* [F247](llm-fundamentals/00247-path-stream/README.md) · At 8K, Key4 used 40.75 MiB of persistent K/V vs Dense 64. It ran at 1.15× the matched Dense rate, short of 1.25×. Every top byte agreed with parallel Key4.

* [F248](llm-fundamentals/00248-path-deploy/README.md) · Key4 won 184 and 222 of 256 vs Dense 168 and 212. It cost 0.00437 and 0.00372 fewer bits/byte at 1.26× Flash Dense throughput. Graph pools were 256 vs 174 MiB.

* [F249](llm-fundamentals/00249-path-length/README.md) · On 128 matched stories trained Dense fell from 84 and 104 wins at 8K to zero and one at both 16K and 32K. Longer tree comparisons were withheld.

* [F250](llm-fundamentals/00250-path-order/README.md) · At 8× group width and 128 splits, Broad won 199 and 204 pairs vs Late 182 and 189. At 16× Broad retained 190 and 197.

* [F251](llm-fundamentals/00251-path-hit/README.md) · Opening only intervals touching the name preserved 123 of 124 and 119 of 121 rescues. Omitting them lost 117 rescues on each start.

* [F252](llm-fundamentals/00252-path-position/README.md) · Giving the original 8K bytes codes for positions 8K–16K raised loss from about 0.78 to 4.27 and 4.29 bits/byte. All three longer code repairs failed.

* [F253](llm-fundamentals/00253-path-descend/README.md) · Family kept 199 and 204 wins at 8× and 190 and 197 at 16×, using under 15% of Broad’s ranking slots. Keeping only the latest children missed the accuracy limit.

* [F254](llm-fundamentals/00254-path-learn/README.md) · Dense reached 3 and 6 of 128 pairs at 16K after 1,000 updates. Later-half cost fell to 2.41 and 2.23 bits/byte. Original 8K loss rose for all readers.

* [F255](llm-fundamentals/00255-path-values/README.md) · Archived keys with parent values won 131 and 131 pairs versus 203 and 199 for Key4 and 79 and 79 for Base. Exchanging final sibling values gave 50 and 30.

* [F256](llm-fundamentals/00256-path-detail/README.md) · Detail8 kept all 203 and 199 Key4 wins with zero pair changes at 13.28% of archived value bytes. This excludes the unchanged keys, live slots and workspace.

## Reproduction

The [tag register](/home/user/data/research/2026-12-29-fold/experiments.tsv)
maps each study to its commit, report and data directory. The [guide
builder](llm-fundamentals/dev/fold_guide.py) verifies hashes, relationships
between studies and the stopped setups. The [release builder](llm-fundamentals/dev/fold_release.py)
also checks the source manifests against the corresponding Git tags. From
the repository root with archived data at `~/data/research`, run

```sh
python3 -B llm-fundamentals/dev/test_fold_guide.py
python3 -B llm-fundamentals/dev/test_fold_release.py
python3 -B llm-fundamentals/dev/fold_release.py
```

The [archive checksums](/home/user/data/research/2026-12-29-fold/archives.sha256)
cover 361 run files, including model checkpoints produced in the study.
From `~/data/research` use `sha256sum -c 2026-12-29-fold/archives.sha256`.
For a compact overview and source lookup, run `./research tool Key4`
from the repository root.

The ZIP includes its own rebuild command in `OPEN.txt`. Extracting it,
checking `SHA256SUMS` and rebuilding the guide using only the included
measurements and Python standard library reproduced the HTML exactly.
The same instructions include independent CPU recounts of F248 and F256
using NumPy and Make. Both passed with the files from the ZIP alone.
The corpus, environment and training checkpoints stay outside the ZIP.

### Recheck model scores from a tag

We replayed [F248](llm-fundamentals/00248-path-deploy/README.md) and
[F256](llm-fundamentals/00256-path-detail/README.md) on the 3090 from
freshly extracted tags with published checkpoint and prompt directories.
The original environment and F146 cache were reused. Each replay recomputed
the model scores and checked them against saved floats with the study's
tolerances. Both final files matched byte for byte. Verification reuses
archived timings and memory measurements. It does not retrain.

* [F248 tests and CPU audit](/home/user/data/research/2026-12-29-fold/repro-test.log)
  · [F248 GPU replay](/home/user/data/research/2026-12-29-fold/repro-verify.log)
* [F256 tests, GPU replay and CPU audit](/home/user/data/research/2026-12-29-fold/repro256.log)
* [Both replays using the commands below](/home/user/data/research/2026-12-29-fold/recipe.log)

Use Bash at the repository root. Set `CACHE` to the absolute path of the
verified F146 stream cache and use the topic virtual environment. Keep
the original archives read-only by using a new output directory.

```sh
set -euo pipefail
: "${CACHE:?Set CACHE to the F146 cache directory}"
py="$PWD/llm-fundamentals/dev/venv/bin/python"
for pair in 00248-path-deploy/001_deploy 00256-path-detail/001_detail
do
  study=${pair%/*}
  id=${study%%-*}
  data="$HOME/data/research/llm-fundamentals/exp_$id"
  root=$(mktemp -d)
  git archive "exp/$id" 'llm-fundamentals/dev/*.py' \
    'llm-fundamentals/tasks/*.md' 'llm-fundamentals/tasks/*.json' \
    "llm-fundamentals/$study" | tar -x -C "$root"
  (cd "$root" && sha256sum --quiet -c "$data/checks-F$((10#$id))/source.sha256")
  out="$root/measurements"
  mkdir "$out"
  cp "$data/${pair#*/}/"{setup,scores}.json "$out/"
  if [[ $id == 00248 ]]; then
    cp "$data/001_deploy/dense.json" "$out/"
  fi
  CUDA_VISIBLE_DEVICES=0 make -C "$root/llm-fundamentals/$study" \
    test verify PYTHON="$py" CACHE="$CACHE" OUT="$out"
  cmp "$out/verified.json" "$data/${pair#*/}/verified.json"
done
```
