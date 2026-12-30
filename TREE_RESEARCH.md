# Can fast local attention still recover distant details?

**29 December 2026 · five-hour study** · [Background](LONG_CONTEXT.md)
· [Prior guide](/home/user/data/research/2026-12-29-search/index.html)
· [Reading budget](ATTENTION_BUDGETS.md) · [Learned summaries](LEARNED_SUMMARIES.md)

We used the five-hour window from 13:47 to 18:47 Chicago time
to test ordinary prediction, access to distant evidence and
actual computation separately. The [original five questions](#five-questions),
[reproduction steps](#recheck-the-published-scores) and
[experiment log](#results-as-verified) follow the findings.
[Offline guide with linked results](/home/user/data/research/2026-12-29-tree.zip)
· [Experiment tags](/home/user/data/research/2026-12-29-tree/experiments.tsv)

## What we learned

[Interactive results and training curves](/home/user/data/research/2026-12-29-tree/index.html)
· [Guide source](llm-fundamentals/dev/tree_guide.py)
· [Visual memory examples](/home/user/data/research/visual-motor-agent/exp_00489/comparison.html)

**Train with a wide exact window in the last layer for ordinary
prediction. Keep a separate test for finding details outside it.**
Bridge predicts the next byte well, yet neither trained copy
followed a name change at gaps of 640 bytes or more on the
original stories. A strong score on nearby names can come from
seeing them directly. Check which words each query can see
before crediting the tree with remembering them.

### 1. A fast trained reader

All rows below use 3.22M parameters, the same 1.6384 billion
TinyStories byte targets and 100,000 updates at 8,192 bytes.
Training used the same 4090 and seed 1461 throughout this table.
Lower loss is better. Speed compares synchronized training steps.
Each test changes the first mention of a name. A point requires
the reader to prefer the correct complete spelling in **both**
versions. Each gap has 128 stories near the beginning of the
input. Erased removes the remote summaries’ content for the
256–511 byte test.

| Reader | Bits/byte | Training speed | 256–511 byte gap | Erased | Gap of 640+ bytes |
|---|---:|---:|---:|---:|---:|
| Dense | 0.76491 | 1.00× | 97 | — | 41 |
| Key | 0.70393 | 1.68× | 13 | 0 | 17 |
| Narrow | 0.70211 | 1.74× | 4 | 3 | 3 |
| Local4 | 0.69839 | 1.73× | 94 | — | 0 |
| Bridge | 0.66484 | 1.70× | 112 | 110 | 0 |

[F202](llm-fundamentals/00202-branch-long/README.md) and
[F214](llm-fundamentals/00214-bridge-long/README.md) used
the same lower-layer design in Key, Narrow and Bridge. Key keeps
one unusual key plus a mean for each older interval. Narrow uses
an exact final layer covering one previous 128-byte block. Bridge
covers four. Local4 uses four previous blocks in **every** layer.
Bridge beats Narrow by 108 pairs on the first start. Reducing its
window at evaluation leaves one pair. Erasing the lower summaries
leaves 110. The separate test for benefit from those summaries
did not clear zero. Local4 changes both lower window size and
access to summaries, making it a useful alternative and an
imperfect control for their contribution.

The second Bridge got **107 medium pairs and zero far**. Reducing
its window left one pair and erasing summaries left 105. The
second Narrow control got 2 medium pairs. Training for that start used
the 4090 for Bridge and Narrow and the 3090 for Dense and Key,
so we avoid a speed comparison across devices. The two starts
for Key gave 13 and 14 medium pairs against 4 each for a random
survivor. Erasing Key’s remote summaries reduced those counts
to zero and four. Two means per interval gave seven on both
starts. The summaries helped in Key, but much less than giving
Bridge direct access. [F221](llm-fundamentals/00221-name-place/README.md)
supplies the far counts for Dense and Key on the 3090. The independent
single-mean Tree repeat was optional and did not fit its budget.

At fixed width, Bridge uses O(n log n) attention and selection in
three layers and O(n) attention in the last. This concerns context
length n. The ordinary dense channel projections remain. Neither
the training ratio nor this complexity bound establishes the cost
of generating one token at a time with a cache.

### 2. Where to allocate detail

[F208](llm-fundamentals/00208-attention-menu/README.md) distributed
detail across older intervals within each query. It cut attention
head output error by 3.52% and 3.38% against Time8, which keeps
eight averages per interval, at matched cost. The gain over a
width rule was below 1%. On language
in [F211](llm-fundamentals/00211-menu-transfer/README.md) the
Tuned rule saved 0.00444 and 0.00664 bits/byte against Time8.
Static, using interval width alone, saved 0.00402 and 0.00666.
Both fell short of the required gain on one start.
[F220](llm-fundamentals/00220-fold-votes/README.md) tested a
simpler alternative. Fold32 divides the older history into bands
that double in length with age. Each band gets 32 averages,
so recent bands have finer detail. Each average votes in
proportion to the number of keys it represents. Fold32 gained
0.01031 and 0.00878 bits per byte over uniform grouping with
the same slots, reading whole prompts at 2.24× Dense throughput.
It missed the combined target.

[F223](llm-fundamentals/00223-fold-front/README.md) kept
the number of slots fixed and spent more on the first block
outside the exact window. **Front64** cut loss by 0.01919
and 0.01959 bits/byte against Fold64 at 1.72× Dense prompt speed.
It passed the combined ordinary loss, speed and medium recall
test on both starts. It kept just 10 and 17 far pairs against
33 and 41 for Dense. **Fold128** gave each age band twice the
original budget and got 30 and 38. Its speed advantage shrank
to 1.253× and 1.255×, with roughly 2.9× the peak allocation.
These speeds measure whole prompts with frozen Dense-trained
models. The ordinary text comparison uses different checkpoints
and 32 of the same 1,024 report windows as the training comparison,
rows 256–287. The names were all in the first 2,048 positions.

### 3. Learned descriptions as an index

[F198](llm-fundamentals/00198-summary-recursive/README.md)
recovered 99.50% of bytes from eight messages per 64 positions,
falling to 67.37% after summarizing those eight into one.
[F200](llm-fundamentals/00200-summary-history/README.md)
independently changed the old and recent histories. When asked
to follow the older name under both recent versions the reader
got zero strict wins with the root, 64 with its children and 94
with the original states. Knowing four positions to reload gave 92.

[F222](llm-fundamentals/00222-summary-budget/README.md) used
the children to locate several four-position spans. Opening four
disjoint spans got **67** versus **29** for one contiguous region
of 16, 26 at borrowed addresses and 23 at the beginning. Opening
eight spans reached 77. At 64 positions the first page beat the
selector 87 to 81, with 120 names on that page. This is a way to
locate evidence with raw states retained and dense answering
layers still required. These strict counts use one start and a
different criterion from the training table.

### 4. Spend full reads sparingly

[F219](llm-fundamentals/00219-native-retry/README.md) gave Key
the exact request time. Four full reads in the last layer got
110 and 107 medium pairs. After 6,144 bytes of ordinary preceding
text, [F224](llm-fundamentals/00224-last-retry/README.md) got
only 13 and 17. Limiting those reads to the latest 640 keys gave
68 and 85. Dense kept 121 and 124. Applying the wide window to
every last-layer query of the already trained Key readers raised
ordinary loss by 0.09344 and 0.06688 bits/byte. This is why the
first recommendation specifies training with the wide window.

[F221](llm-fundamentals/00221-name-place/README.md) kept the
gap fixed. Dense got 41 and 42 far pairs on the original stories.
Shifting the position codes alone reduced this to 6 and 8. Adding
the real preceding text raised it to **107 and 105**. Those last
two conditions had identical position codes for the name.
[F216](llm-fundamentals/00216-prompt-auto/README.md)
also found that a capital-letter trigger could exhaust its budget
before the last quarter of an ordinary passage.

[F225](llm-fundamentals/00225-bridge-retry/README.md) applied
the same four full reads to the trained Bridge reader, after
the long prefix. Far recall went from zero to **36 and 25**
against 107 and 105 for Dense. Medium recall went from
**125 and 121 to 27 and 25**. The request added 32,768 attention
entries per head on top of 11,763,712. Keeping the raw last-layer
keys and values in FP32 costs 16 MiB per input across all heads.
A 640-key cache would use 1.25 MiB.

[F226](llm-fundamentals/00226-bridge-blend/README.md) checked
a simple fix using the saved probabilities. A 10% share of the
full read preserved 121 and 119 medium answers but recovered just
two and one far. A 50% share gave 14 far answers each, cutting
medium to 90 and 67. Even feeding the full reader the opposite
first name lowered the average cost of the correct far spelling.
This is why the paired preference check matters.

[F203](llm-fundamentals/00203-attention-idle/README.md) moved
33.75% of modeled foreground work into quiet periods at 1.72×
peak storage. With enough service, the final result matched
immediate maintenance. With too little, 14 packets remained
pending. Ordinary means gave lower late query error. Scheduling
worked better than the particular refinement rule we tested.

### 5. Preserve events before compressing vision

[V486](visual-motor-agent/00486-cursor-memory/README.md) found
zero exact cursor/goal overlap pairs out of 572 per alignment
even at full resolution in the latent memory. We stopped that
comparison. With exact patches, [V487](visual-motor-agent/00487-cursor-patches/README.md)
got 288/288 mazes with adaptive slots versus 144 for fixed slots,
but the full unpadded record already fit the byte budget.
[V488](visual-motor-agent/00488-cursor-flash/README.md) preserved
288/288 with a median filter on isolated flashes and zero with
two-frame flashes, the same duration as commands.

[V489](visual-motor-agent/00489-cursor-index/README.md) kept
all pixels and event order using a reversible patch dictionary.
On the two-frame flashes this used 3,845.5 bytes per clip versus
12,498.5 for the full patch representation. A simple stream used
70.7 fewer bytes. Reading a random 4×4 patch took 183.5 logical
bytes on average with the stream and 26.8 with the index. Most reads tied the full representation.
These are storage and lookup results. Learned visual compression
and future prediction remain open.

## What to test next

Start with `./lab queue fold-placement`. Use the matched F157
readers on [F217](llm-fundamentals/00217-prompt-shift/README.md)
layouts with the same 6,144 bytes of extra length for every
first mention. Compare Dense, Fold64, Front64 and Fold128 at
both distances. Count correct answers lost as well as new wins,
score spelling cost and record time and peak allocation. Verify
that the full reader still qualifies before drawing conclusions.

Then try fresh open examples with the first mention on
unpredictable pages and with distracting prior names. Keep
a known-location control. Do both checks before training
either variant or considering the closed exam.

All results use open development material. Several probes reuse
the same stories and model weights. The two starts are independent
initializations and example orders on the same corpus. The closed
exam stayed sealed. We kept
[duplicate text summaries](ATTENTION_BUDGETS.md#when-a-phrase-occurs-twice)
separate and deferred the time-scale proposal.

## Five questions

1. **Train a Tree with exceptional keys.** First qualify the original
   [8K readers](llm-fundamentals/00161-tree-long/README.md) on the
   [paired names](llm-fundamentals/00158-normalized-name/README.md).
   Then compare ordinary Dense and Tree with two means, one random
   item and the remaining mean, or one unusual item and the
   remaining mean. Check single-step cost and a short matched
   training pilot before scaling promising candidates to 100k
   updates. Target at least 1.25× Dense throughput, matching or
   lower held loss and at least 80% of the qualified Dense recall,
   with subquadratic selection and attention.
2. **Allocate detail adaptively.** At matched total slots test
   allocating exceptions to informative regions. Use fixed and
   randomly allocated alternatives. Report real computations and
   memory separately from the number of attention entries.
3. **Learn descriptions.** Find where [two difficult word
   pairs](llm-fundamentals/00194-latent-pair/README.md) go wrong.
   Try describing 64 states through eight messages and one root.
   Check loss of order, reconstruction, actual reader behavior
   and whether old summaries help after controlling for local cues.
4. **Spend a search budget.** Use the [replay framework](ATTENTION_REPLAY.md)
   to compare adaptive and fixed effort. Test the final choice in
   a reader when qualified. Include the cost of the decision and
   all retries. [High confidence](llm-fundamentals/00187-search-suffix/README.md)
   can miss confidently wrong answers.
5. **Transfer to cursor vision.** Validate the actual input path
   first. Compare memory of rare changes and their order amid
   repeated frames. Keep image restoration, attention and actual
   prediction claims separate.

## Evidence

The linked task plans define the tests and thresholds before fitting.
An ordinary prediction score alone never certifies long memory.

## Separate foreground reads and background maintenance

The user clarified the budget during the study. Treat O(n log n)
as the target for routine work over n positions at fixed width.
An exceptional full re-read is allowed. A logarithmic number of
full single-query reads over n arrivals can still fit that total
work. Recomputing a full dense prefix on every step cannot.
Restoring full attention for one saved query requires its exact
keys and values. If earlier approximations changed those states,
exact recovery can require a larger replay.

Keep arriving records available while expensive summarization
waits for spare compute. A cheap provisional index can still serve
reads. At idle time pay for a bounded number of merges, update the
index and preserve the original data or release it explicitly.
Measure peak live storage, backlog over bursts and idle periods,
age of the oldest pending record, query error, latency and the
cost of draining the queue. Compare immediate maintenance, delayed
work with equal total budget and no maintenance. Include a trace
with too little idle time. Keeping all raw entries costs space
even if no query visits them. Charge work wherever it occurs.

## Recheck the published scores

The [archive checksums](/home/user/data/research/2026-12-29-tree/archives.sha256)
cover 853 files from the 36 studies. Verify them from
`~/data/research` with `sha256sum -c 2026-12-29-tree/archives.sha256`.
The offline ZIP has its own checksums and includes the linked
results and videos. The checkpoints live in the experiment archives.

For F214 we extracted `exp/00214` into a fresh directory on the
same machine and [restored all five checkpoints](/home/user/data/research/llm-fundamentals/exp_00214/checks-F214/rescore/restore.log). The ten new
score and distance files and the final decision matched the
archived JSON byte for byte. This checks evaluation with the same
environment and weights. Training from initialization would be
a separate check.

<details>
<summary>Repeat the F214 check without training</summary>

Run in Bash from the repository root. Set `CACHE` to the absolute
path of the [F146](llm-fundamentals/00146-story-depth/README.md#reproduce)
streams. The cache alone is insufficient. The paired-name checks
also read the original TinyStories `data01.json` in the location
below and verify its hash. The command uses the existing Python
environment and archived dependencies. PCI index 1 was the 4090
here. Only the temporary directory receives new scores.

```bash
set -euo pipefail
: "${CACHE:?Set CACHE to the absolute path of the F146 streams}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
unset PYTHONPATH
repo="$PWD"
work=$(mktemp -d)
model=llm-fundamentals/00214-bridge-long
data="$HOME/data/research/llm-fundamentals/exp_00214"
raw=llm-fundamentals/dev/data/tinystories/TinyStories_all_data/data01.json
test -f "$repo/$raw"
git archive exp/00214 llm-fundamentals/dev llm-fundamentals/tasks "$model" | tar xf - -C "$work"
(cd "$work" && sha256sum --quiet -c "$data/checks-F214/source.sha256")
mkdir -p "$(dirname "$work/$raw")"
ln -s "$repo/$raw" "$work/$raw"
rsync -r --exclude='*verified.json' "$data/001_bridge/" "$work/out/"
export PYTHON="$repo/llm-fundamentals/dev/venv/bin/python" OUT="$work/out" CACHE
cd "$work/$model"
make test
for id in Bridge-1461 Bridge-1462 Narrow-1461 Narrow-1462 Local4-1461
do
    make verify ARM="${id%-*}" SEED="${id#*-}"
    for suffix in verified scope-verified
    do
        cmp "$OUT/$id-$suffix.json" "$data/001_bridge/$id-$suffix.json"
    done
done
make summarize
cmp "$OUT/verified.json" "$data/001_bridge/verified.json"
```

</details>

## Results as verified

* [F195](llm-fundamentals/00195-tree-recall/README.md) · 8K Tree kept 13 and 3 of 128 changed names at 256–511 bytes. Dense kept 95 and 98. Erased Tree gave 14 and 3.

* [F196](llm-fundamentals/00196-branch-cost/README.md) · Key reached 3.81% relative update mismatch, over the 2% gate. Dense also failed at 8K. No timing.

* [F197](llm-fundamentals/00197-summary-readout/README.md) · On restored states the new probe read 935/1,024 instances of `big cat.` and 344 of `new dog.` On the original states it got both right all 1,024 times.

* [F198](llm-fundamentals/00198-summary-recursive/README.md) · Ordered recovered 67.37% of bytes versus 24.46% for Set, with no intact 64-byte groups. Children kept 99.50%.

* [F199](llm-fundamentals/00199-branch-replay/README.md) · Deterministic Key trained at 1.68× and 1.69× Dense throughput at 8K, 3.09× at 32K. The ordinary eager control varied.

* [F200](llm-fundamentals/00200-summary-history/README.md) · Raw older states controlled 94/128 name pairs, Children 64, Ordered zero. Adding four known states gave 92 versus random zero.

* [F201](llm-fundamentals/00201-branch-pilot/README.md) · At 6k Key reached 1.249 validation bits at 1.68× Dense speed. TreeRandom got 1.313, Dense 1.821.

* [V486](visual-motor-agent/00486-cursor-memory/README.md) · The full paired vision path lost the cursor on all 572 overlap pairs per alignment when moving away without a click. Compression scores withheld.

* [V487](visual-motor-agent/00487-cursor-patches/README.md) · Adaptive six-slot memory kept both orders on 288/288 mazes, fixed 144. Full unpadded messages also fit the reserved bytes. [Viewer](/home/user/data/research/visual-motor-agent/exp_00487/comparison.html).

* [F203](llm-fundamentals/00203-attention-idle/README.md) · Idle refinement moved 33.75% of modeled foreground work at 1.72× peak bytes. Plain means won on late queries.

* [F205](llm-fundamentals/00205-exception-budget/README.md) · QueryPool recovered all 64 distractor pairs versus fixed zero. Text gains were below 0.5% and Time16 won.

* [F206](llm-fundamentals/00206-attention-credit/README.md) · Disagreement met the causal allowance but raised RMS by 3.24% and 3.29%. Even the limited oracle missed steady Time8 overall.

* [F207](llm-fundamentals/00207-attention-content/README.md) · Key grouping lowered the tail. Its late aggregate error rose 1.51% and 0.44% versus chronological means.

* [V488](visual-motor-agent/00488-cursor-flash/README.md) · Median selection kept 288/288 mazes with single-frame flashes versus raw 2. Both kept zero with paired flashes. [Viewer](/home/user/data/research/visual-motor-agent/exp_00488/comparison.html).

* [F208](llm-fundamentals/00208-attention-menu/README.md) · Tuned cut head output error 3.52% and 3.38% versus Time8 at equal charged cost. Its lead over width alone was below 1%.

* [F209](llm-fundamentals/00209-attention-moments/README.md) · Two directions cut late error 3.05% and 3.10% against Time16. Even Time32 gave lower pooled error.

* [F210](llm-fundamentals/00210-span-probe/README.md) · Widening only the last layer recovered 92 and 90 pairs versus Dense 95 and 98. Ordinary loss more than tripled, with zero long pairs.

* [F212](llm-fundamentals/00212-prompt-retry/README.md) · Exact reads raised Search from 91 and 93 to 95 and 99 medium pairs. Local went from zero to 97 and 99. The request time was given.

* [F213](llm-fundamentals/00213-branch-bridge/README.md) · Bridge reached 1.1681 bits per byte at 1.69× Dense. Narrow scored 1.2811 and Local4 1.1744 at 6,000 updates.

* [F211](llm-fundamentals/00211-menu-transfer/README.md) · Giving short intervals more detail in the first two layers lost to Time8. Transferred head-specific widths gained 0.0040 and 0.0067 bits per byte.

* [F204](llm-fundamentals/00204-summary-query/README.md) · Rise recovered 16/128 with four states. Opening the first 64 states gave 87 versus Rise 40 because 120 names were on page one.

* [F215](llm-fundamentals/00215-remote-votes/README.md) · Eight count-weighted averages restored 92.92% and 89.42% of the text loss gap. Medium names survived, but just one far pair per start did.

* [F216](llm-fundamentals/00216-prompt-auto/README.md) · After an observed capital, three exact reads raised Local from zero to 88 and 93 medium pairs. Ordinary loss rose 0.024 and 0.030 bits per byte.

* [F217](llm-fundamentals/00217-prompt-shift/README.md) · With the same gaps after 6,144 extra bytes, Local Ask fell from 97 and 99 medium pairs to 11 and 23. Search alone kept 119 and 118.

* [V489](visual-motor-agent/00489-cursor-index/README.md) · All pixels survived. Paired clips used 3,845.5 bytes on average, with 26.8 logical bytes per random 4×4 patch lookup. Most reads tied Full. [Viewer](/home/user/data/research/visual-motor-agent/exp_00489/comparison.html).

* [F218](llm-fundamentals/00218-summary-detail/README.md) · Decoding the eight children to pick four states raised strict recall from 16 to 26. A raw scan also got 26. Knowing the address gave 92.

* [F220](llm-fundamentals/00220-fold-votes/README.md) · Fold32 improved by 0.01031 and 0.00878 bits per byte versus uniform means at identical slots. It read prompts at 2.24× Dense speed and missed the quality target.

* [F219](llm-fundamentals/00219-native-retry/README.md) · Native Key recovered 13 and 14 medium pairs. Four requested full reads reached 90 and 89 in all layers or 110 and 107 just in the last layer.

* [F221](llm-fundamentals/00221-name-place/README.md) · Dense kept 41 and 42 far pairs early, 6 and 8 with the later position codes alone, and 107 and 105 after real prefixes. Late Key kept 7 and 2.

* [F222](llm-fundamentals/00222-summary-budget/README.md) · Four disjoint spans recovered 67 of 128 crossed pairs versus 23 for the first 16 states, 26 for borrowed addresses and 29 for a single span. Eight spans got 77.

* [F224](llm-fundamentals/00224-last-retry/README.md) · After a 6,144-byte prefix the requested final layer fell from 110 and 107 medium pairs to 13 and 17. A 640-key request kept 68 and 85.

* [F202](llm-fundamentals/00202-branch-long/README.md) · Key trained at 1.68× and 1.71× Dense throughput with lower loss. It recovered 13 and 14 medium pairs versus random 4 and 4, Dense 97 and 95.

* [F223](llm-fundamentals/00223-fold-front/README.md) · Front64 improved over Fold64 by 0.01919 and 0.01959 bits per byte at 1.72× Dense prompt speed. Fold128 kept 30 and 38 far pairs against 33 and 41.

* [F225](llm-fundamentals/00225-bridge-retry/README.md) · Late Bridge got 125 and 121 medium pairs, zero far. Four full reads gave 27 and 25 medium, 36 and 25 far against Dense 107 and 105 far.

* [F226](llm-fundamentals/00226-bridge-blend/README.md) · A 10% full-read share preserved 121 and 119 medium answers, recovering only 2 and 1 far pairs. Even the swapped control lowered correct far cost.

* [F214](llm-fundamentals/00214-bridge-long/README.md) · Bridge trained at 1.70× Dense speed on the first start with 112 medium pairs versus Narrow 4. The second Bridge got 107 versus Narrow 2. Neither Bridge recovered a far pair.

## Future work outside this study

* [Versioned readers and protected specialists](LEARNED_SUMMARIES.md#reading-old-memories-after-the-model-changes)
  could keep old memories usable while models continue to learn.
* [One Transformer per level](LEARNED_SUMMARIES.md#a-separate-transformer-at-each-time-scale)
  could predict larger events without seeing individual leaves.
  Also compare [coarse-to-fine generation and parallel refinement](LEARNED_SUMMARIES.md#generation-and-cooperation-between-levels).
