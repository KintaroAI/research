# Can a small language model keep an addressable past?

**30 December 2026 · Six hours, 16:02–22:02 Chicago** · [Prior work](TREE_MEMORY_STUDY.md) · [Resume](REUSABLE_PREDICTORS.md#where-to-resume)

The [RecSA paper](https://arxiv.org/html/2611.07232v1) builds a chronological
tree inside attention. Each query decides which branches to open. Unopened
branches still contribute a summary. [Latent Sparse Attention](https://arxiv.org/html/2610.42147v2)
motivates a different question about grouping by content. Our earlier
[F386](llm-fundamentals/00386-subword-confirm/README.md) looks up whole
passages outside the reader. Keep these two levels of comparison distinct.

## Questions for this session

1. Replace dense attention in the small [F258](llm-fundamentals/00258-subword-dense/README.md)
   Transformer. Test ordinary text and paired edits to earlier names. Check
   whether learning to summarize helps more than averaging.
2. At matched search work, which evidence do trees ordered by time and by
   similarity actually find?
3. Can one query divide its budget across both trees and predict text better
   than either alone? Count duplicate work, index space and maintenance.
4. As the writer learns, can current queries still find old records, and can
   the current reader use them? Cross writing dates with reading dates.
5. Can a second Transformer use messages from a first one to predict
   unseen text? Compare reconstruction and predictive training, broken
   messages and literal text. Useful communication alone cannot establish
   the emergence of a shared language.

Use the open TinyStories material only. Each experiment has its own plan
and admission tests. Treat overlapping panels as development evidence.
[Future work on maintaining meaning](LEARNED_SUMMARIES.md#keeping-old-summaries-useful-as-the-model-learns)
includes stable IDs with trainable embeddings.

## Findings by question

[Interactive notebook](/home/user/data/research/2026-12-30-recsa/index.html) ·
[Offline bundle](/home/user/data/research/2026-12-30-recsa/notebook.zip) ·
[Build and check the guide](llm-fundamentals/dev/recsa_browser/README.md) ·
[Replay frozen attention on CPU](ATTENTION_REPLAY.md)

**Keep three measurements separate.** Can the reader still predict ordinary
text? Can it find the one earlier group whose contents change the answer?
When that group is available, can it use the words inside? The strongest
control in this study changes the earlier name while leaving the rest
of the prompt unchanged. A pair passes only if the reader prefers the
appropriate name in **both** versions. Only the stricter vocabulary test
requires each name to beat every other token.

### 1. A practical way to replace attention at 4K

We implemented a small RecSA-style reader on the four-layer
TinyStories Transformer. In [F415](llm-fundamentals/00415-recsa-pool/README.md)
at 1K, averaging keys solved 261 of 512 paired edits and learning
the summaries solved 285, against 371 with dense attention. After
800 matched updates [F420](llm-fundamentals/00420-recsa-adapt/README.md)
reached 377 for both, with only 329 wins in common. Ordinary prediction
still cost .09720 extra bits per subword. This motivated the later
frozen tests on a 4K-trained reader with different routing and positions.

Use [F508](llm-fundamentals/00508-recsa-width/README.md) as the
frozen replacement reference. Preserve the original rotary positions,
pool rotated keys and unrotated values, and weight intact summaries
by the number of positions represented. Each head opens the current
branch and fills the remaining places by score at each level.
[F499](llm-fundamentals/00499-recsa-swap/README.md) shows why the
position choice and the weights must be tested together.

| Frozen 4K reader | Ordinary bits per subword ↓ | Strict wins /384 | Same dense wins /275 |
|---|---:|---:|---:|
| Full attention | 2.05250 | 275 | 275 |
| Search, width 8 | 2.09750 | 261 | 238 |
| Search, width 16 | 2.06186 | 278 | 256 |
| Latest 16 groups | 2.08835 | 96 | 90 |
| Another story's width-16 openings | 2.20305 | 70 | 67 |

The width-16 method cost .00936 extra bits over dense on 262,144 subword
predictions and kept 93.09% of the original successes. The stronger
confidence requirement for overlap was inconclusive. It opened the
right earlier word on both edits in 368 stories but used it successfully
in only 278. It had 320 padded scores per query per head versus 192 at
width eight. [F513](llm-fundamentals/00513-recsa-exchange/README.md)
gave each reader the groups opened by an unrelated input while keeping
its own states and recomputing its own scores and probabilities.
Choosing its own groups gained **208 [189, 226]** pairs. The largest
cue distance in this test was just 433 subwords.

### 2. A longer input and a distant clue are different tests

At 65K the earlier tree solved **76/128** when filler preceded the story
and **0/128** when the same filler separated the mentions
([F431](llm-fundamentals/00431-recsa-distance/README.md)).
A shorter local reader can even improve ordinary prediction. Compare
[F492](llm-fundamentals/00492-recsa-tail/README.md) on identical targets.
In [F506](llm-fundamentals/00506-recsa-aging/README.md), limiting the
total prior weight of each older scale to 128 subwords helped keep the
reader stable. [F509](llm-fundamentals/00509-recsa-donor/README.md)
then swapped older summaries between unrelated histories. With four
recent exact blocks, the entire 95% interval for the difference on
43,008 targets lay inside ±.002 bits. That small improvement over
local alone provides little evidence for recalling the right past.

At 16K the fixed reader can see individual words in recent blocks and
averages over older ones. Open one group of eight at the final question.
[F510](llm-fundamentals/00510-recsa-reopen/README.md) gave it the correct
group and got zero at the actual positions. Moving only those keys closer
by the known interruption length gave 70 of 128. An unrelated group gave
zero at either placement. [F511](llm-fundamentals/00511-recsa-fixedage/README.md)
tried a fixed apparent distance without knowledge of the break length.
The original 256-position choice missed the retention requirement twice.
The exploratory 128-position choice transferred to the other stories in
[F514](llm-fundamentals/00514-recsa-confirmage/README.md).

| Access to the earlier group at 16K | First 128 | Other 384 |
|---|---:|---:|
| Ordinary Age4, no reopening | 0 | 0 |
| Supplied location, restore the original distance | 70 | 238 |
| Supplied location, fixed distance 256 | 39 | 153 |
| Supplied location, fixed distance 128 | 90 | 297 |
| Wrong location, fixed distance 128 | 0 | 0 |
| Learned content tree, fixed distance 128 | 19 | 88 |
| Learned exhaustive scan, fixed distance 128 | 27 | 103 |

The supplied-location result is diagnostic. Moving the correct group
to 128 positions back retained 231 of 238 previous wins and gained
59 net. Just 120 of 384 pairs also won against the whole vocabulary.
The group can overlap local keys in apparent position. Other members
of the corresponding pooled summary drop out for that query. Without the
location hint, address selection is the biggest remaining limitation.

### 3. When to combine time with resemblance

[F416](llm-fundamentals/00416-subword-twotrees/README.md) split a
fixed passage-search budget between chronological and similarity trees.
It lost 620 correct finalists and gained 189 against similarity alone.
The more useful combination was to **search by content and follow the
temporal link from a match**. In [F421](llm-fundamentals/00421-subword-timeread/README.md)
this solved 71/384 older pairs against five with unrelated predecessors.
Adding the second search reached only 74.

In the learned mention search at 16K, [F512](llm-fundamentals/00512-recsa-relocate/README.md)
and [F515](llm-fundamentals/00515-recsa-closer/README.md) kept the
same proposals. Moving them from 256 to 128 positions back improved
strict recall from 8 to 19 of 128. A shuffled index also scored 19.
Scoring by content beat always selecting recent groups **inside**
attention at 4K. Evidence for its particular grouping in the **external**
index at 16K is weaker.

[F516](llm-fundamentals/00516-recsa-transferage/README.md) replicated
the short apparent distance on the other 384. Search found 112 of 384
groups. All these hits reproduced the supplied-address reader exactly.
It used 88 successfully and kept 274 of 295 intact wins. The same
proposals at their true positions solved **zero**. Just 31 of the 88
also won both first choices in the full vocabulary. The tree used
46,194 remote comparisons against 245,130 for exhaustive search and
retained 79/103 of its strict wins, below the 80% target. Neither
count includes key formation or index construction. An earlier
49-subword reread with a different reader in [F452](llm-fundamentals/00452-recsa-unseen/README.md)
got 98 interrupted and 264 intact against 88 and 277 here.

[Inspect the first choices](/home/user/data/research/2026-12-30-recsa/index.html#trace)
for all 384 stories. In row 7 the question ends with “Lila and”.
The unmodified reader and GroupOld predict Ben for either edit.
At a fixed virtual distance of 128, Group predicts Tom if the
earlier name was Tom and Sam if it was Sam. This illustration
was selected from the 31 successes against the full vocabulary.
The same view includes 24 failures after successful location.

[F517](llm-fundamentals/00517-recsa-permission/README.md) used the
locator's best nearby match to decide whether to trust remote text.
Blending kept 285 of 295 intact wins and 87 of 88 interrupted wins.
Equal mixing lost just one additional answer against Blend. Swapping
the weights between stories matched Blend's total. Keep Equal as a
cheap implementation baseline when both forecasts are already available.

Hard selection scored 370 combined wins against 357 with one
half-panel rotation. That rotation exchanged story types. In
[F518](llm-fundamentals/00518-recsa-stratify/README.md), 951 of
10,000 random assignments within the same types matched or beat
the real choices. The advantage over their exact expectation of
364.974 was inconclusive. The intact and interrupted retention
results still hold.

### 4. A changing writer needs two kinds of protection

Practice the original writer's format on **new** text. After another
18,000 updates [F442](llm-fundamentals/00442-subword-lifespan/README.md)
preserved 1,948/2,048 exact reads this way. Practicing just the latest
writer left **11** despite getting 93.59% of individual subwords right.
Keeping the first and the immediately preceding formats also protected
intermediate versions. This is evidence for maintaining a shared
interface across updates.

A reader can still understand the old message after its index fails.
In [F457](llm-fundamentals/00457-subword-reindex/README.md) the same
reader could recover 1,476/1,536 originals given the address. Old
keys located one in the top eight. Rebuilding from stored summaries
located 425 and rare subwords located 913. Keep an independent index
when exact terms are available. Test previously unseen paraphrases
separately. The proposed comparison between refreshing tree summaries
and training embeddings for fixed IDs remains [future work](LEARNED_SUMMARIES.md#keeping-old-summaries-useful-as-the-model-learns).

At 524,288 records [F481](llm-fundamentals/00481-subword-pairpost/README.md)
preserved all 221 exhaustive hits by indexing pairs of rare tags. It
found one additional source and cost 3.76 times the address bytes of
the single-tag index. [F488](llm-fundamentals/00488-subword-pairread/README.md)
kept the prediction benefit at .02691 bits saved per subword. Providing
the right address saved .28329. Permission rules that worked at small
sizes still struggled to decide when to ignore a bad match.

### 5. A second predictor can use a compact message

[F463](llm-fundamentals/00463-subword-envelope/README.md) sent 28 bits
about 48 earlier subwords with 14 recent literal IDs. A second Transformer
saved .06114 and .08023 bits per predicted subword against sending 16
literal IDs at the same 28 bytes and 16 positions. Even exchanging messages
between examples with matching keywords hurt in
[F466](llm-fundamentals/00466-subword-keypairs/README.md). More positions
can reverse the comparison with ordinary compression. A useful message
does not establish a stable shared language.

In [F491](llm-fundamentals/00491-subword-edgemix/README.md) one shared
merge handled two and four passages after practicing the short case
a quarter of the time. It failed on three. Practicing one grouping
([F501](llm-fundamentals/00501-subword-edgepractice/README.md)) and
encoding both child sizes ([F507](llm-fundamentals/00507-subword-edgecount/README.md))
failed to resolve the tradeoff between overall accuracy and earlier
details. First measure a direct reader of three separate messages to
learn whether the inputs still contain the needed detail.

## Limits on speed and evidence

* **Cost.** Fixed branching and opening budgets let a query visit
  O(log n) groups, or O(n log n) attention scores for a sequence.
  Index construction, projection, pooling, memory traffic and the
  vocabulary layer also matter. The specialized earlier implementation
  lost to dense prefill at 32K, then led 1.31× at 65K and about 4.48×
  at 262K ([F429](llm-fundamentals/00429-recsa-scale/README.md)).
  With prepared graphs, sampled decoding at 262K took .372 versus
  1.742 ms per token. First setup plus generation took 27.57 versus
  5.04 seconds ([F473](llm-fundamentals/00473-recsa-sampled/README.md)).
  Those measurements used a different reader from the quality leaders.
  There is no demonstrated joint speed and quality win yet.
* **Cheap screening.** Frozen attention replay predicted all ten
  pairwise rankings for imitating dense probabilities, seven for
  actual next words and three in the last quarter of the windows
  ([F498](llm-fundamentals/00498-subword-fidelity/README.md)).
  Check the top candidates with full forward passes.
* **Corrections.** I set a five-win criterion outside local reach
  in [F480](llm-fundamentals/00480-recsa-layerwise/README.md) when
  none of the 512 original examples was outside it. That criterion
  was impossible. F499 compared counts where the wording could
  require the same identities. It kept 36 of 41 and missed that
  stricter threshold. Later replacement tests used intersections.
  [F495](llm-fundamentals/00495-recsa-storytime/README.md) and
  [F500](llm-fundamentals/00500-recsa-linebreak/README.md) stopped
  after the dense short control failed, before testing distance.
* **Scope.** These are overlapping open TinyStories experiments on
  small models. The intervals quantify panel variation under fixed
  models. They do not account for all the successive choices of
  architecture, positions or thresholds. No closed exam was scored
  or used for selection. [F478](llm-fundamentals/00478-subword-lexbank/README.md)
  inherited a duplicate-exclusion hash pass that included the reserved
  raw shard. Only shards 41 and 45 supplied its stories.

## What to do next

1. **Spend a fixed search budget on finding more usable groups.**
   In F515 the content and shuffled trees each solved 19 of 128
   interruptions but shared only ten wins. Compare two independent
   searches with one wider beam at equal total score count. Select
   one group by the same locator score. Start with 128 cases. Report
   the union of hits as an upper bound and measure which candidate
   the deployed rule actually picks. Check how many targets the
   exhaustive locator already misses before optimizing the tree.
2. **Take away the announcement of the question.** Include ordinary
   text and absent or misleading sources. Use an equal mixture as a
   control whenever two passes are allowed. Compare against a recent
   reader and a single pass at a matched cost. A successful result
   needs both intact identities and first choices in the whole
   vocabulary. Check the easy reading control before spending time
   on longer distances.
3. **Measure time on that same reader.** Account for key creation,
   index maintenance, all model passes, first-call setup and steady
   decoding separately. Remeasure quality if fusing operations changes
   precision. Count simultaneous stored states as well as scores.

## Reading the evidence

The six-hour session covered F415–F518. The 104 entries include
44 primary passes, 54 negative outcomes, four inconclusive results
and two blocked tests in the notebook's classification.
Individual reports separate the primary outcome from secondary gains.
Several tests reuse the same models and stories. Read the results as linked
investigations with overlapping evidence.

## Experiments

* [F415](llm-fundamentals/00415-recsa-pool/README.md) · Frozen F258, 800 pooler updates. Learned keys saved .13957 bits per subword over mean keys but trailed Dense by 86 of 512 name pairs.

* [F416](llm-fundamentals/00416-subword-twotrees/README.md) · Of 11,520 source-present queries, splitting search by time and similarity lost 620 true finalists and gained 189 against similarity alone. The scrambled second tree gave a similar result.

* [F417](llm-fundamentals/00417-subword-vintages/README.md) · After two changes, Pair found zero of 8,192 original targets when both dates competed. Refreshing all keys from old roots restored 45.02% against 45.14% from original text.

* [F418](llm-fundamentals/00418-subword-bridge/README.md) · Seven adapters on 8,192 open stories. Sibling saved .1673 bits over copying and .2829 over an exchanged message with the same two final IDs. Both predictive writers lost to pooling.

* [F419](llm-fundamentals/00419-subword-datecal/README.md) · Calibrating by writing date restored 833 original hits and lost 913 intermediate ones. Perfect date selection could reach only 15.00% on original targets, versus 45.02% after a rebuild.

* [F420](llm-fundamentals/00420-recsa-adapt/README.md) · At 800 matched updates Learned went from 285 to 377 paired wins against 377 dense. Its .0972 extra bits per token exceeded the .02 limit. Latest solved five.

* [F421](llm-fundamentals/00421-subword-timeread/README.md) · On F407 and F413, Grouped Walk won 71/384 older pairs. The time index added three wins net and missed its twelve-win target. Replacing predecessors with unrelated context cost 66 wins.

* [F422](llm-fundamentals/00422-subword-openquota/README.md) · Four refreshed candidates per date reached 1,989 original hits against 3,688 with a full rebuild. Even picking perfectly could reach only 2,630. Reopening 128 cost a full rebuild every eight queries.

* [F423](llm-fundamentals/00423-recsa-kernel/README.md) · F415 frozen keys. Median 1K prefill fell from 82.82 to 7.07 ms. Dense took 3.00. Both 32K timings favored Dense. No long accuracy measurement.

* [F424](llm-fundamentals/00424-subword-anchor/README.md) · Ten adapters on 8,192 stories. Permuting the reader’s axes stayed within .02 bits. Separating the first ID instead of the last cost .4229. Tree with the last ID lost .2978 to pooling.

* [F425](llm-fundamentals/00425-subword-indirect/README.md) · For later passages with no four-ID source overlap, reindexing gave 124 of 531 original targets among eight from zero. Using the winner cost .11590 bits over Recent. Lexical found 320 and saved .08964.

* [F426](llm-fundamentals/00426-subword-indexbatch/README.md) · Batched splits by depth reproduced all F421 probabilities and gave a 24.1× build speedup, 4.60× overall. Two projections saved only 10.49% over five and changed 235 paired results.

* [F427](llm-fundamentals/00427-recsa-local/README.md) · Near4 saved .01996 bits per subword and fell from 377 to 352 paired wins. Near2 saved .01352 and kept 366. Neither cleared both requirements.

* [F428](llm-fundamentals/00428-subword-peer/README.md) · Two TinyStories listeners, 48,421 updates each. Changing writers cost 1.55 and 1.46 bits per target frozen. Fitting six adapters cut peer penalties to .0063 and .0170. One upper bound reached .0223.

* [F429](llm-fundamentals/00429-recsa-scale/README.md) · The fused tree beat dense prefill by 1.31× at 65,536 and 4.47–4.49× at 262,144 after losing at 32,768. It used 22% more temporary memory on a 3090.

* [F430](llm-fundamentals/00430-subword-trust/README.md) · Compared with Recent, gating six lexical plus two learned candidates saved .15710 bits per predicted subword on adjacent continuations. Missing cost .00685, over .005. Gated lexical alone saved .16069.

* [F431](llm-fundamentals/00431-recsa-distance/README.md) · At 65,536 the tree won 76/128 when the extra stories preceded the name and zero when they interrupted the passage. Dense scored one and zero. The tree never opened the distant name in Gap.

* [F432](llm-fundamentals/00432-subword-neighbor/README.md) · Back saved .031568 bits per new subword against .029514 for Wide and .031054 for a margin switch. Checking predecessors costs 6 MiB extra per bank. A broken supplied reference stopped the first attempt.

* [F433](llm-fundamentals/00433-recsa-backward/README.md) · Fused differentiation reduced 800 updates from 187.53 to 20.66–20.82 seconds, with .79 GiB peak against 8.80. Dense still led at 9.56 seconds.

* [F434](llm-fundamentals/00434-subword-lexmap/README.md) · A ridge fit on 2,048 aligned words removed 64.39% and 70.27% of the frozen penalty. Orthogonal identified 17.66% and 18.20% of held-out words but missed 80% recovery. Blind matching lost to a constant.

* [F435](llm-fundamentals/00435-recsa-length/README.md) · Dense recovered 52 intact 4K pairs with longer training but solved zero across a break. The 4K-trained tree solved one interrupted pair and lost nine intact wins.

* [F436](llm-fundamentals/00436-subword-backoff/README.md) · Strict refusal retained 94.50–94.57% of savings, harming only 4–6 of 2,048 missing cases. Causal blending kept 99.96–101.36%, with more small losses and a two-bit cap. Same F430 stories.

* [F437](llm-fundamentals/00437-subword-backtest/README.md) · Both blends confirmed on 1,536 different stories without recalibration. Updating weights retained 100.07–102.49% of present savings. Strict missed the retention bound on Mixed.

* [F438](llm-fundamentals/00438-recsa-force/README.md) · The correct address raised 4K interrupted wins from 1 to 55, versus 15 for a neighboring group. At 16K the counts were 1, 45 and 5. This intervention needs a supplied address.

* [F439](llm-fundamentals/00439-subword-timefold/README.md) · Regroup used one summed key and chose 3,212 of 7,680 sources versus 2,565 with anchor keys. It saved .036267 bits per subword over recent input on the two F432 banks.

* [F440](llm-fundamentals/00440-subword-courier/README.md) · On two panels a second language model reading Joint saved .1988 and .2028 bits over a recency-weighted mean. Predict gained .0123 and .0111 more but lost about 30 points of ordered readback.

* [F441](llm-fundamentals/00441-recsa-locate/README.md) · Learned retrieval raised interrupted wins from 1 to 26 at 4K and from 1 to 17 at 16K. It cost eight and five intact stories. Even correct first addresses still failed often.

* [F442](llm-fundamentals/00442-subword-lifespan/README.md) · After three more changes First, Bookends and Rotate preserved all six formats. Latest kept only 11 perfect original reads despite 93.59% of subwords correct.

* [F443](llm-fundamentals/00443-subword-repfold/README.md) · Regroup saved an extra .004894 bits at gaps 0 and 32 on F376. Its .004742 advantage at gap 96 passed, but dropping 39 partial-batch stories moved the missing-source lower bound to −.001032.

* [F444](llm-fundamentals/00444-recsa-index/README.md) · The 16K content index solved 12/128 interrupted pairs for 18.83% of scan comparisons versus 17 with a scan. Time solved eight and shuffled grouping ten.

* [F445](llm-fundamentals/00445-recsa-reread/README.md) · Reading the 49-token passage raised 4K interrupted recall from 26 to 60 and 16K from 17 to 38. At 4K intact recall fell from 85 with recent text to 62, missing retention.

* [F446](llm-fundamentals/00446-recsa-resume/README.md) · At 4K, Dense gained 32 interrupted wins but lost 34 intact versus matched intact practice. Tree gained seven and lost 37. Both solved zero interrupted pairs at 16K.

* [F447](llm-fundamentals/00447-subword-padfold/README.md) · Full batches on all 1,396 stories left all source choices unchanged. Regroup gained .004822 bits at gap 96. The missing-source lower bound stayed above −.001 at −.000943.

* [F448](llm-fundamentals/00448-recsa-accept/README.md) · The adaptive gate put just 13.58% mean weight on retrieval at interrupted 4K queries. It solved 85 intact and 16 interrupted pairs against 82 and 48 for a fixed blend.

* [F449](llm-fundamentals/00449-subword-chain/README.md) · Four Joint messages cost .2126 and .3254 extra bits over one but saved .8500 and 1.0610 on early repeats over two. Three MeanB messages followed by 16 literals saved .03949 and .02646 bits over the latest 22 IDs.

* [F450](llm-fundamentals/00450-recsa-near/README.md) · Relative blending retained 90% of each stronger view across all four settings. Its 4K gain over averaging was five combined pairs [−2, 12]. The primary hard rule missed at 16K.

* [F451](llm-fundamentals/00451-subword-runs/README.md) · Log kept 86.58% of Static savings. Linear merges kept 68.17%, below fixed chunks at 84.41%. Log chose 263 of the oldest 700 correctly, matching Static, but lost 50 wins in the newer half.

* [F452](llm-fundamentals/00452-recsa-unseen/README.md) · On 384 other stories Relative solved 270 intact and 170 interrupted at 4K. Its 24-win advantage over averaging shrank to nine over shifted weights. Bounded fell to 98 versus 118 interrupted wins at 16K.

* [F453](llm-fundamentals/00453-subword-rehearse/README.md) · Joint Blend saved .2841 and .3690 bits when reading four messages over matched one-message training but cost .0770 and .0711 more when reading one. Three older MeanB messages plus 16 literals saved .0886 and .0790 over 22 literals.

* [F454](llm-fundamentals/00454-recsa-varied/README.md) · Mixing half intact and half interrupted examples recovered 11–16 intact pairs versus all interruptions. Every arm solved at most one interruption in 128 at 4K and zero at 16K.

* [F455](llm-fundamentals/00455-subword-runfair/README.md) · Fair doubled slots for recent records but won only three more. Pages kept 92.24% of Static savings within O(N log N) total work. A half-finished page left the newest records unvisited in 27% of trials.

* [F456](llm-fundamentals/00456-recsa-append/README.md) · Append one token at a time. At 65K a tree preserves 99.51% of full tree choices with immutable completed nodes. KV uses 439 MiB versus 256 dense. Rare loss shifts reach 3.06 bits at 4K.

* [F457](llm-fundamentals/00457-subword-reindex/README.md) · Saved keys recovered 1 of 1,536 original passages. Rebuilding from intact roots recovered 425 and lexical search 913. Lexical preserved at least 99.40% of literal savings.

* [F458](llm-fundamentals/00458-recsa-latency/README.md) · At 262,144 a fixed CUDA graph added known tokens in .349 ms for the tree versus 1.719 dense. Python dispatch gave 1.19 times throughput. Tree KV cost 1.71 times dense.

* [F459](llm-fundamentals/00459-recsa-ordinary/README.md) · On 15,360 ordinary positions, Relative cost .1838 bits. Protecting every ID outside 404 name-like types cut cost to .02364 but left .61756 extra bits per actual name-like token.

* [F460](llm-fundamentals/00460-subword-pageclose/README.md) · Closing a half page lifted selections from 39 to 75 of 238. Earlier losses cancelled the forecast gain overall. Cap matched eager retrieval at full size with 29.8% fewer projections and kept 93.17% of static savings.

* [F461](llm-fundamentals/00461-recsa-address/README.md) · 4K interrupted wins rose from seven to 34 versus 13 for displaced labels. Training the whole reader lost 25 intact wins and added .08493 bits on ordinary 4K targets against the start.

* [F462](llm-fundamentals/00462-recsa-limit/README.md) · A .04-bit cap raised interrupted 4K name probability about fourfold and top-ten accuracy from 216 to 360 of 768. First choices stayed at 40. No fixed cap kept both recall and ordinary language.

* [F463](llm-fundamentals/00463-subword-envelope/README.md) · JointBit and 14 literals saved .06114 and .08023 bits per subword over 16 literals at equal bytes and reader positions. Huffman saved .16072 and .16785 more with about 25 positions at those bytes.

* [F464](llm-fundamentals/00464-recsa-compact/README.md) · Storing live tree keys in BF16 preserved at least 99% of first choices at four lengths while reducing cache size by a third. At 65K only 814 of 2,048 queries kept all head paths.

* [F465](llm-fundamentals/00465-recsa-permit/README.md) · The learned permission restored first choices after interruption, from 40 to 122 of 768 at 4K. Its ordinary cost was .00648 bits per token against .002 allowed.

* [F466](llm-fundamentals/00466-subword-keypairs/README.md) · JointBit saved .08555 bits over 16 literals in 8,192 fresh cases. Swapping learned signs within 2,048 pairs with identical keywords cost .24930 bits overall and .19835 on new targets.

* [F467](llm-fundamentals/00467-subword-depthbudget/README.md) · Keep the flat beam. Moving comparisons earlier cost 14 and five correct choices. Moving them later gained nine and lost 15. The flat beam reached 487 and 359 true records that final ranking discarded.

* [F468](llm-fundamentals/00468-recsa-rolling/README.md) · With a graph per carry depth the compact tree reproduced every eager logit in 10,240 generated steps. Switching key precision changed 31 of 32 stories by step 256.

* [F469](llm-fundamentals/00469-subword-bitmerge/README.md) · At 28 bytes and 16 positions Direct saved .03546 / .03869 bits over recency. The binary tree missed its matched controls. Reusing the merge on four leaves raised costs.

* [F470](llm-fundamentals/00470-recsa-strength/README.md) · Absolute evidence and interruption classification both missed 162 paired wins at 4K. Ordinary loss increased by at least .00529 bits over Recent in every variant.

* [F471](llm-fundamentals/00471-subword-tags/README.md) · 16 rare IDs plus one shared rarity table found 993 of 1,536. Rebuilding from G5 retained 99.78–100.24% of the gain. Eight IDs led on this panel.

* [F472](llm-fundamentals/00472-subword-lexvote/README.md) · Reranking only the second finalist lifted correct selections by 74 and 56 on two reused panels. Literal alone gained 139 and 119 but narrowly missed the missing-source lower margin on one.

* [F473](llm-fundamentals/00473-recsa-sampled/README.md) · Generating 256 actual samples at 262,144 gave 4.68× steady throughput in both sweeps. Tree first use took 27.57 seconds then .85 versus 5.04 then 5.03 for Dense.

* [F474](llm-fundamentals/00474-subword-keychain/README.md) · Mapping new queries to older keys raised the oldest coverage from 1 to 325 of 1,536 but reduced the newest from 503 to 41. Neither chain balanced six dates.

* [F475](llm-fundamentals/00475-recsa-nominate/README.md) · Single-name votes lost information. With the same evidence a broad correction reached 133 of 768 interrupted first choices, versus 109 from one name. Neither protected ordinary text.

* [F476](llm-fundamentals/00476-subword-tagtest/README.md) · Eight IDs beat sixteen by 77 hits and 0.00781 bits on 3,072 new questions. High weights went to wrong records 6.54% of the time with the source absent.

* [F477](llm-fundamentals/00477-subword-edgewidth/README.md) · Two 28-value FP16 children came within .00131 / .00231 bits of Direct at a fixed hard root. The 112-bit tree missed .01 tolerance. Earlier evidence helped in both.

* [F478](llm-fundamentals/00478-subword-lexbank/README.md) · Keeping the learned first and voting by literal overlap on the second improved 819 to 956. Retrieving by rare terms first and using keys second found 988.

* [F479](llm-fundamentals/00479-subword-budgetpost/README.md) · Rescoring eight tags at 65,536 recovered 402 of 1,536 versus 408 exhaustive while reading 4.35× fewer postings. At 524,288 the same rule reached 136 versus 221.

* [F480](llm-fundamentals/00480-recsa-layerwise/README.md) · Four exact local layers beat Dense by .02452 bits at 4K. They solved 66 intact pairs at 16K against 63 for the tree. All original questions fit in local reach.

* [F481](llm-fundamentals/00481-subword-pairpost/README.md) · Indexing pairs of eight tags retained every Full hit at 524,288 records but lost 417 at 1,024 where single matches still mattered.

* [F482](llm-fundamentals/00482-subword-keymetric/README.md) · The first writer found only 93 of 1,536 original records using its own queries. Current queries with old keys found 117 and rebuilding found 447. Both metric changes failed.

* [F483](llm-fundamentals/00483-subword-silence/README.md) · The new cutoff gave high weight to 31 wrong passages versus 201. Skipping the rest hurt 25 missing queries versus 2,654 but kept only 89.39% of the gain.

* [F484](llm-fundamentals/00484-subword-edgepack/README.md) · Two 14-byte messages preserved useful prediction on three panels. At the same storage, rounding Soft28 beat the trained 112-sign model by .00846 / .00679 / .00881 bits.

* [F485](llm-fundamentals/00485-recsa-onehead/README.md) · Changing 0.4844% of the Transformer taught a head to find 165 of 256 earlier mentions. Interrupted wins rose to 27 versus 12 displaced. Intact wins fell from 69 to 31.

* [F486](llm-fundamentals/00486-subword-delayread/README.md) · With 96 hidden subwords, the true record won 2,328 of 3,150 times offered. Selective used 298 of those wins. Supplying it still saved 0.206 and 0.207 bits per subword.

* [F487](llm-fundamentals/00487-subword-edgelevel/README.md) · Practicing a shared Q4 parent on four leaves saved .01071 to .01214 bits over matched short practice. Frozen transfer missed. Earlier repeats improved. New targets showed no clear gain.

* [F488](llm-fundamentals/00488-subword-pairread/README.md) · The pair index preserved Full forecast utility at 65,536 and 524,288. At the latter size, stricter permissions retained 76.02% of original gain but cut missing-source harm from 1,192 to 7.

* [F489](llm-fundamentals/00489-recsa-relay/README.md) · At 4K the trained head sent the right group on both edits for 34 pairs. A second reader solved 25 interrupted pairs versus one alone, keeping 84 intact. At 16K it solved eight interrupted.

* [F490](llm-fundamentals/00490-subword-lateaccess/README.md) · A single late opportunity improved on permanent silence at both large sizes but did not meet the joint transfer guard. At a gap of 96 it more than doubled Selective savings while retaining only about a third of Soft.

* [F491](llm-fundamentals/00491-subword-edgemix/README.md) · Quarter short practice kept two- and four-leaf gains within the original margins. No three-leaf bracket passed. The earlier pair helped older repeats and the later pair helped overall.

* [F492](llm-fundamentals/00492-recsa-tail/README.md) · Tree then local and Local beat a 4K dense reset at both 16K and 65K. Replacing 61K earlier positions changed 154 tree-then-local choices with no clear average gain from the original past.

* [F493](llm-fundamentals/00493-subword-visible/README.md) · Visible candidate savings over Recent helped more than rotating the same permissions. The gap panels improved on the original lead by .00330 and .00268 bits, with only the first interval clear. At 524,288, 75 of 1,536 missing cases were harmed.

* [F494](llm-fundamentals/00494-recsa-delegate/README.md) · On 384 other pairs Relay solved 87 interruptions versus two unassisted and 30 for either control. It gained 59 paired wins over Sender across placements. Name-like costs remained uncertain.

* [F495](llm-fundamentals/00495-recsa-storytime/README.md) · Five readers solved 46–58 of 64 nearby pairs. Even Dense solved zero with a short story in between. The test stopped before evaluating distant attention.

* [F496](llm-fundamentals/00496-subword-replay/README.md) · One frozen subword capture ranked candidates by head error. It got six of ten forecast comparisons right, and two in the last quarter. Time8 best imitated Dense. Recent had the smallest overall loss among alternatives.

* [F497](llm-fundamentals/00497-subword-edgefill/README.md) · No frozen three-passage arrangement passed both gates. Repeating a passage favored its own repeats at a cost elsewhere. The new open shard confirmed the tradeoff.

* [F498](llm-fundamentals/00498-subword-fidelity/README.md) · F498 on 262,144 targets confirmed an imitation advantage of three pairs [3, 3]. Validation loss using 16 other rows ranked all ten pairs correctly on actual cost. All five replacements met the practical margins.

* [F499](llm-fundamentals/00499-recsa-swap/README.md) · In frozen DenseLong the eight-way tree rose from 41 to 78 pairs with original rotary positions and group size. It kept 65 of the same 78 dense pairs. Ordinary costs missed parity.

* [F500](llm-fundamentals/00500-recsa-linebreak/README.md) · Removing two newline IDs raised Dense from zero to five short wins of 64. LLTT got one. The control still failed before any distant test.

* [F501](llm-fundamentals/00501-subword-edgepractice/README.md) · One eighth three-leaf practice retained the original tasks. Both the trained and unseen groupings missed. Right favored average cost and Left favored older repeats, under either schedule.

* [F502](llm-fundamentals/00502-subword-namecheck/README.md) · F502 head fidelity ranked seven of ten pairs [7, 7] by retained name decisions. Recent preserved all 78 Full wins. Local lost 13 and added 11, masking a failure on all 24 cues just outside its direct window. The interrupted panel lacked a usable dense baseline.

* [F503](llm-fundamentals/00503-recsa-position/README.md) · The 16K dense deficit remained after three rotary adjustments. Graded recovered 7.30% of the ordinary excess. Bands solved eight intact pairs against 17 unscaled and 78 at 4K.

* [F504](llm-fundamentals/00504-recsa-nearest/README.md) · Search16 kept 73 of 78 dense wins and passed the .02-bit and .005-error guards at 4K. Padded scores grew from 192 to 320. Forced recent reservations missed at both widths.

* [F505](llm-fundamentals/00505-recsa-frontier/README.md) · At 16K a chronological frontier with 16 keys per active scale cost 4.25257 bits. Capping old mass and age cut this to 2.22352. Local alone cost 2.14304 and answered nine more pairs.

* [F506](llm-fundamentals/00506-recsa-aging/README.md) · Giving every occupied scale a fixed weight helped at both exact widths. Age4 preserved 77/78 original answers. Local4 alone solved one more story and both missed all interrupted pairs.

* [F507](llm-fundamentals/00507-subword-edgecount/README.md) · Explicit child sizes left the three-leaf tradeoff intact. Correct counts had no consistent advantage over flipped or erased counts. All overall comparisons with F501 included zero.

* [F508](llm-fundamentals/00508-recsa-width/README.md) · Search16 kept 256/275 dense identities and cost .00936 extra bits. It solved 278 pairs to Recent16’s 96 with the same opening budget. The strict overlap margin crossed zero.

* [F509](llm-fundamentals/00509-recsa-donor/README.md) · Swapping older summaries at four blocks changed 340 first choices. The .002122 gain over Local was fully matched by an unrelated history. One block gave a small .001692 advantage over Donor.

* [F510](llm-fundamentals/00510-recsa-reopen/README.md) · The right eight items solved 70/128 after shifting keys closer and zero at their actual distance. The wrong group solved zero at both distances.

* [F511](llm-fundamentals/00511-recsa-fixedage/README.md) · Fixed age 256 solved 39/128 and 153/384 but kept only 38/70 and 145/238 original-distance wins. Age 128 was stronger on the first panel.

* [F512](llm-fundamentals/00512-recsa-relocate/README.md) · F512 at 16K recovered eight interrupted pairs [3, 14] over both controls with learned addresses at age 256. The target was ten. Group retained 81 of 83 intact wins but showed no advantage over shuffling.

* [F513](llm-fundamentals/00513-recsa-exchange/README.md) · Exchange solved 70 to Search16’s 278 and Recent16’s 96. Keeping the reader’s own opening schedule saved .14120 bits [.13563, .14702] over the swap.

* [F514](llm-fundamentals/00514-recsa-confirmage/README.md) · With a supplied address age 128 solved 297/384 versus 153 at age 256 and zero with displaced groups. It kept 231/238 original-distance wins.

* [F515](llm-fundamentals/00515-recsa-closer/README.md) · F515 placed the same learned-address keys at age 128 and kept all eight Gap wins from 256, adding 11 [5, 17]. It retained 76 of 83 intact Age4 wins. Group tied Shuffle at 19 interrupted wins and Scan got 27.

* [F516](llm-fundamentals/00516-recsa-transferage/README.md) · At 16K the tree found 112/384 addresses and used 88 successfully. It kept 274/295 intact wins. At true positions the same groups solved zero. Scan solved 103.

* [F517](llm-fundamentals/00517-recsa-permission/README.md) · Choose and Blend kept 285/295 intact wins and 83/88 or 87/88 recovered interruptions. Both missed ten extra wins. A rotation matched the mixed total.

* [F518](llm-fundamentals/00518-recsa-stratify/README.md) · Hard choices gained 5.026 wins against within-stratum reassignment, p=.0952. Attribution remains uncertain.
