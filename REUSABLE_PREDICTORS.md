# A network of reusable predictors

**Research plan · 29 December 2026** · [Toolbox](TOOLBOX.md) · [Branching](BRANCHING.md) · [Earlier routed prediction plan](RESEARCH_PLAN.md)

> Can a network of predictors learn continuously if each predictor can decide when to participate,
> when to learn, when to preserve an existing computation and which other predictors to connect to?

**The goal is cumulative learning.** Given a continuous stream of experience, the network should discover
useful computations, keep them available and combine them to solve unfamiliar problems. It should add capacity
when sharing causes damage and release capacity when the extra computation stops helping. Ultimately it should
do this without task names, announced switches or a human specifying how to divide up the problem.

## Where to resume

<!-- S4 begin -->

**2 January 2027 · [S4 expansion](S4_EXPANSION.md) · Two-hour study** · [F679](llm-fundamentals/00679-s4-objectives/README.md)
With S2 hidden, ordered reconstruction plus masking recovered 4,095/4,096 complete triples and 97.71% of familiar transfers. Rewriting through text recovered every triple and transfer. Agreement alone reduced missing-middle triple recovery from 93.53% to 83.57%. All 141 role errors after masking involved Billy despite perfect transfer text.

**Next in this study** · Repeat the role readout with independent seeds. Replace one slot at a time and compare matched random perturbations to the systematic errors. See `./lab queue memory-expansion`. The event priority below resumes after this study. Keep the closed exam sealed.

<!-- S4 end -->

**2 January 2027 · [Event summaries](EVENT_SUMMARIES.md)** · [F677](llm-fundamentals/00677-event-spacing/README.md)
At ten pieces, both correct events were proposed in all 13,824 cases. Sentence-guided overlap kept 12,648 pairs versus 5,356 using every window. Only lengths eight and nine met the per-stream floor. At eleven the required span exceeded one leaf. No schedule passed every length.

**Next** · Test a same-position role check against a learned score for complete clauses on identical candidates. Include valid self-transfers. Keep nine-position spans separate for a wider or compositional writer. F675–F677 are complete. Keep the frozen F674 record, overlap at each level and source-based duplicate handling as references. See `./lab queue memory-equivalence`. Keep the closed exam sealed.

**Recursive design** · [Child summaries form the next passage](RECURSIVE_SUMMARIES.md#child-summaries-form-the-next-passage). Once multiple kinds are available, every parent encoder reads all kinds from each child in order and produces its own kind. Restricting inputs to one kind is a control.

**Integration still open** · Test bounded retrieval plus verification on larger natural archives with absent or conflicting facts. Measure source coverage before judging the reader. See [the campaign](MEMORY_SIX_HOURS.md) and `./lab queue memory-lexical`.

**Earlier six-hour window complete** · [45 studies and synthesis](MEMORY_SIX_HOURS.md) · [Searchable offline notebook](/home/user/data/research/llm-fundamentals/2027-01-02-memory/index.html). The [bounded graph](llm-fundamentals/00663-e5-six/README.md) and the cue checks have been evaluated on separate tasks. Their combination remains untested.

**Also open** · [Continuous notebook](CONTINUOUS_MEMORY.md) · [F610](llm-fundamentals/00610-memory-pickup/README.md) recovered 339/384 stories with a supplied book and 115 globally. The hint and search both changed. Test clarification versus reopening a fifth original at matched cost. [Live checks](llm-fundamentals/dev/continuous_checks/README.md) preserved the original cutoff for all 16 names.

**Design to revisit** · [Continuous recall in one stream](CONTINUOUS_MEMORY.md#continuous-recall-in-one-stream). Let reasoning steer ongoing recall alongside sensory input. The [rolling cache](CONTINUOUS_MEMORY.md#a-rolling-attention-cache-for-the-continuous-stream) with summaries appended at the current time is for later. [Rewind a draft](CONTINUOUS_MEMORY.md#rewind-a-draft-and-restart-with-a-cue) to retry with a short cue while keeping new external events. Whether to keep the recall itself is open. Compare no recall tokens, a few high-level tokens and a full copy. Keep source identity separate from recall history.

**Next major project** Once the first context implementation is comfortable to use, [train a small reasoning model from scratch](#a-small-reasoning-model-from-scratch). Keep the memory implementation first.

## Previous frozen reader study

[Thirteen comparisons](FROZEN_MEMORY.md) · [Explore eight demonstrations](/home/user/data/research/2026-12-31-frozen/study.html). [F602](llm-fundamentals/00602-memory-transfer-roles/README.md) preserved both roles in 120/128 panels per vocabulary. A grammar rule solved all 128.

## Previous retrieval study

**31 December 2026 · [Memory retrieval study](RETRIEVAL_STUDY.md) complete, F519–F589.**
[Browse all 71 reports and replay a lookup](/home/user/data/research/2026-12-31-retrieval/index.html).
[F589](llm-fundamentals/00589-recsa-topicjoin/README.md) held 768 sources
and targets fixed. Shifting the recent background into another story
raised the gain from reading the source from .00657 to .04315 bits
per subword, yet prediction cost .41781 more. Preserve both this
case and [the missing middle](llm-fundamentals/00588-recsa-wholejoin/README.md).
[F587](llm-fundamentals/00587-recsa-bucket/README.md) met the hard
quarter budget with rare returns and missed the retention goal with
frequent ones. [F585](llm-fundamentals/00585-recsa-changeclock/README.md)
measured a 10% saving on intact batches with the index ready.

**Deferred during reader tests** · compare a second read of a linked introduction with an
equally long unrelated read and one wider read. Start with supplied
addresses before adding selection. Keep the strong local and copying
controls, score absolute cost and source-specific gain, and charge all
requests. This remains untested. Keep the closed
exam sealed.

## Previous recursive attention study

**30 December · [Recursive attention study complete](RECSA_STUDY.md) ·
[Browse the evidence](/home/user/data/research/2026-12-30-recsa/index.html#locate)**

[F508](llm-fundamentals/00508-recsa-width/README.md) kept 256/275 dense
wins at 4K with .00936 extra bits per subword. Exchanging opening schedules
lost [208 wins](llm-fundamentals/00513-recsa-exchange/README.md). The
longest clue there was only 433 subwords away.

At 16K [F516](llm-fundamentals/00516-recsa-transferage/README.md) found
112/384 distant groups. Giving their keys a fixed apparent distance of
128 recovered 88 pairs against zero at real positions, with 274/295
intact answers preserved. [Supplying the group](llm-fundamentals/00514-recsa-confirmage/README.md)
gave 297. [F517](llm-fundamentals/00517-recsa-permission/README.md) protected
285/295 intact and 87/88 interrupted wins with two passes. [F518](llm-fundamentals/00518-recsa-stratify/README.md)
left the benefit of assigning individual permissions uncertain.

**Next test** · Compare two differently grouped searches with one wider
search at equal cost, opening only the best proposal. Start on
[F515](llm-fundamentals/00515-recsa-closer/README.md)'s 128 cases.
Its two groupings won 19 each with only ten in common. Count actual
selection, missed clues and harm separately. Then test without a supplied
question time on ordinary text and misleading or absent clues.
[Details](RECSA_STUDY.md#what-to-do-next) · Keep the closed exam sealed.

## Earlier tree memory results

**30 December · [Tree memory study complete](TREE_MEMORY_STUDY.md) ·
[Browse results](/home/user/data/research/2026-12-30-tree/index.html)**

* [F414](llm-fundamentals/00414-subword-indexbits/README.md) kept exact
  text, rounded search keys and internal summaries to four bits and
  saved 63.18% of index and text bytes. It passed the 80% prediction
  benefit test on fixed banks. Speed remains unmeasured.
* [F388](llm-fundamentals/00388-subword-transferread/README.md)
  raised exact ordering of touching pieces from 37.34% to 61.22%
  with hidden prediction. It barely helped when words were missing.
* [F411](llm-fundamentals/00411-subword-pairpractice/README.md)
  preserved 1,942 original and 1,931 intermediate reads of 2,048 each
  by splitting current examples between two frozen writers.
  [F406](llm-fundamentals/00406-subword-keydrift/README.md) shows why
  the old search index needs its own check.

**Next test** · Repeat [F389](llm-fundamentals/00389-subword-streambank/README.md)
on the rolling bank with full versus four-bit keys, preserving
the same words and reader. Then change only how the index is built.
Charge writes, refresh, query, both reader views and bytes. Compare
literal search and recent text at matched time. See the
[decision gates](TREE_MEMORY_STUDY.md#what-would-justify-the-next-step).
Keep the closed exam sealed. No study is running.

## Earlier subword results

**30 December · [Subword study complete](SUBWORD_STUDY.md)** ·
[Explore messages](/home/user/data/research/2026-12-30-subword/index.html)
· [Offline guide with code](/home/user/data/research/2026-12-30-subword.zip)

* [F321](llm-fundamentals/00321-subword-repeat/README.md) repeated
  the copying gain. Eight random replacements per 64 training IDs,
  copied exactly, raised clean whole-passage reads from 55.37% to 91.02%.
  Two FP16 vectors cost 1,024 bytes versus 112 for packed text.
* [F322](llm-fundamentals/00322-subword-backread/README.md) recovered
  8,733 of 8,747 old eight-ID phrases absent from the original training
  stream after practicing an old writer on current inputs. The reverse failed.
* [F323](llm-fundamentals/00323-subword-deploy/README.md) reopened all
  eight improved roots and followed 372/512 name changes versus 374 with
  full text. Searching for two gave 146 and hurt ordinary loss. Providing
  the location gave 414. Even exact text at the searched locations gave 149.

**F323 follow-up completed.** [F325](llm-fundamentals/00325-subword-suffix/README.md)
lost at equal final context length. [F413](llm-fundamentals/00413-subword-freshnames/README.md)
kept the recent view alongside retrieved evidence and reached 82/192
versus 59 for recent alone. It used 1,368 logical reader positions
against 160. The difference from literal search at 75/192 remains
uncertain.

## Context for the subword study

**29 December · [Fold and tree study complete](FOLD_STUDY.md)** · [Explore the paths](/home/user/data/research/2026-12-29-fold/index.html)
· [Recheck the saved results](FOLD_STUDY.md#reproduction).
[F248](llm-fundamentals/00248-path-deploy/README.md) is the 8K reference.
Opening four paths per head in the final layer recovered 121 and 132
additional name pairs over the same trained tree at 1.26× Flash Dense
prompt throughput. [F256](llm-fundamentals/00256-path-detail/README.md)
preserved all paired decisions on the original frozen starts with 13.28%
of archived value bytes and exact keys. Streaming savings remain untested.

**Next text model** · The [subword baseline](llm-fundamentals/00258-subword-dense/README.md)
and [first learned tree](SUBWORD_STUDY.md) are complete. The byte tree
retained child addresses, while the subword reconstruction tests
hid those children. Their context lengths and speed numbers do not
transfer directly.

**Byte-model follow-up** · [F254](llm-fundamentals/00254-path-learn/README.md) recovered
only 3 and 6 of 128 names at 16K and hurt 8K loss. Freeze F248's original
Dense reader. Learn a position correction only from index 8,192 on.
Verify unchanged 8K logits and reapply the 16K Dense admission criteria
before testing Key4. Separately try F256's differences in the
[F247 online cache](llm-fundamentals/00247-path-stream/README.md).
Use open prompts, keep duplicate occurrences and leave the closed exam sealed.

The [visual summary proposal](LEARNED_SUMMARIES.md#can-objects-emerge-from-a-tree-of-neighboring-patches)
uses neighboring patches and measures cat-to-cat and dog-to-dog retrieval
separately. It and the [RAG indexing idea](OPEN_QUESTIONS.md#can-rag-index-and-retrieve-a-growing-stream-in-on-log-n-total-work)
remain future work.

## Earlier evidence and lab notes

**29 December · [Five-priority study complete](TREE_RESEARCH.md).**
[Interactive results](/home/user/data/research/2026-12-29-tree/index.html)
· [Offline copy](/home/user/data/research/2026-12-29-tree.zip)
· [Verified F214 restore](TREE_RESEARCH.md#recheck-the-published-scores).
[F214](llm-fundamentals/00214-bridge-long/README.md) trained Bridge
at 1.70× Dense throughput on the first start. It got 112 and 107
medium pairs against Narrow’s 4 and 2. Neither Bridge got any
far pairs on the original placements. [F225](llm-fundamentals/00225-bridge-retry/README.md)
gained far answers by opening the full last layer but damaged
most medium answers. [F226](llm-fundamentals/00226-bridge-blend/README.md)
kept most medium answers with a 10% full-read share, recovering
only two and one of 128 far pairs.

[Earlier search guide](/home/user/data/research/2026-12-29-search/index.html) · [Learned summaries](LEARNED_SUMMARIES.md)
· [Budgeted attention](ATTENTION_BUDGETS.md) · [Replay](ATTENTION_REPLAY.md)
· [Previous result on ordinary text](llm-fundamentals/00189-search-transfer/README.md).

[December 28 interactive guide](/home/user/data/research/2026-12-28/morning.html) · [All 90 reports, plans and demos](/home/user/data/research/2026-12-28/reports.html) · [Offline ZIP](/home/user/data/research/2026-12-28.zip)

[December 29 results and curves](/home/user/data/research/2026-12-29/index.html) · [Offline ZIP](/home/user/data/research/2026-12-29.zip) · [All 96 story continuations](/home/user/data/research/llm-fundamentals/exp_00161/001_stories/tree.html)

**Earlier December 29 context study.** [F161](llm-fundamentals/00161-tree-long/README.md)
trained two 3.22M-parameter Tree models for 100k updates at 8,192 bytes.
Full projections and pooled history beat Dense by 0.05717 and 0.05059
bits/byte. [F159](llm-fundamentals/00159-normalized-cost/README.md) found
1.50× throughput on one 4090 at 8k and a tie at 2k. Use that benchmark
for speed because the long fits used different GPUs. Keep
[F151 normalization](llm-fundamentals/00151-qk-scale/README.md)
and the [F157 readout audit](llm-fundamentals/00157-story-normalized-long/README.md).
The plain F153 comparison was deferred. No jobs remain in this batch.

**Original recall check completed.** [F195](llm-fundamentals/00195-tree-recall/README.md)
qualified both Dense controls and found no consistent effect of
erasing Tree summaries on the medium pairs. [F156](llm-fundamentals/00156-story-normalized/README.md)
Tree led on 2k loss yet scored 0/128 far pairs on each start. The
8k Tree lost under 0.0007 bits/byte when its summaries were erased
and still beat Dense in all 128 blocks. Neither 8k reader produced
a consistent story in a masked review of 16 samples per reader.

**Separate capital-priority proposal.** See
`./lab queue tree-landmarks`. [F162](llm-fundamentals/00162-name-landmarks/README.md)
kept 106 and 112 medium pairs with exact positions around capitals
versus 1 and 9 for random priority. Ordinary validation loss rose
sharply. [F163](llm-fundamentals/00163-prefix-keys/README.md) found
that some reserved positions contained the answer. [F164](llm-fundamentals/00164-sparse-layers/README.md)
needed three full layers to protect ordinary prediction in frozen Dense.
Train with the new rule and time complete updates. Test unrelated
summaries as well as zeros as in [F160](llm-fundamentals/00160-summary-content/README.md).
For cue training, see [F155](llm-fundamentals/00155-cue-order/README.md).

**Image result.** [C116](column/00116-recursive-reuse/README.md)
combined two frozen visual comparisons. Both starts solved all held
answers by 48 updates. Relearning caught up by 240. Joint updates
lost one start. [Try both boards](/home/user/data/research/column/exp_00116/001_recursive_reuse/comparison.html).
[C117](column/00117-release-selector/README.md) delayed selector updates
for 48 steps. All four finished perfectly but lost addresses for 7–12
updates. [C118](column/00118-selector-rate/README.md) preserved all
addresses at 0.0005 with nonzero updates throughout. [C119](column/00119-selector-swap/README.md)
failed to adapt at both rates. A frozen reader with a new permutation
worked on all four starts from one 256-label table. [C120](column/00120-selector-online/README.md)
recovered all 276 hidden changes in 2–11 noiseless single answers.
Waiting protected the addresses but gave 173 answers ruled out by
all surviving maps. [C121](column/00121-selector-noise/README.md)
retained a distribution over 24 mappings with known 5% noisy feedback.
It recovered stably by 24 on all 1,104 changes. Restart found every
map but held only 214 from then on. One posterior mistake affected
two unchanged symbols. Next test returning mappings under
`./lab queue selector-recurrence`.

**Earlier access work.** [F142](llm-fundamentals/00142-reentry/README.md)
passed both seeds on archived predictions with a 90/10 reentry.
Fresh timing and sufficient genuine reentries remain open under
`./lab queue fresh-reentry`.

**Lab handoff.** Start with [LAB.md](LAB.md), the [offline queue](/home/user/data/research/lab/index.html) and `./lab check`.
For autonomous work, verify the entire input path on the
planned distribution before committing compute. In [V450](visual-motor-agent/00450-paired-vision/README.md)
perfect command readings hid zero intact shifted pairs.
Recheck after any representation or timing change.

## Memory as communication · December 29

[Can a memory become a language?](LEARNED_SUMMARIES.md) proposes
learning a few summary tokens for an event, restoring the original
latents and passing the message to another predictor. Try text
before video. Test event order, rare changes and reuse by a new
recipient separately.

## Attention budgets and video memory · December 29

[Design note](ATTENTION_BUDGETS.md) on increasing search effort through dense recovery,
sharing storage and preserving the option to ask a different question later.

[Merge still scenes and preserve rare changes](LONG_CONTEXT.md#still-scenes-and-rare-changes).
Test a white ceiling with a brief moving spot. Keep counts and timing
when similar leaves share a representation. Compare retaining a route
back to every leaf with permanent pruning at matched storage.

## Other leads from December 28

[F134](llm-fundamentals/00134-partial-twice/README.md) shared the
attention layers and let two private copies compete on
the [F132](llm-fundamentals/00132-first-gradual/README.md)
schedule. Both starts passed and exchanged roles. This saved
29.4% of storage for weights and moments after splitting,
with the same number of forecasts. Test against full copies
on the new schedules before adopting.
[Compare the private copies](/home/user/data/research/llm-fundamentals/exp_00134/001_partial/comparison.html).

[C108](column/00108-provisional-wires/README.md) cut mistakes
from 295 to 43 when redraws changed to walks by choosing
again eight scenes later. Requiring the first proof prevented
seven more and lost 304 correct choices. Compare a deadline
around 32 at equal cost and let changes come later as well.
[See a proof fail on a good connection](/home/user/data/research/column/exp_00108/001_provisional_wires/comparison.html).

[C100](column/00100-rule-return/README.md) restored 56/56
returns. On new replacements, rejecting a wrong memory
sometimes cost errors. [C104](column/00104-fixed-start/README.md)
isolated practice timing. Its effect reversed on a fresh walk.
Keep the memory and compare release on distinct evidence
across walks before choosing a delay.
[Compare practice histories](/home/user/data/research/column/exp_00104/001_fixed_start/comparison.html).

[C109](column/00109-recombine-detectors/README.md) combined
[C107](column/00107-context-bits/README.md)'s frozen detectors
in unfamiliar pairs. With 32 reports, 7,956/9,216 solved
versus 6,760 relearned and 424 shuffled. At 64 relearning
led. [C110](column/00110-request-examples/README.md) asked for
examples on which leading predictions disagreed. Four
chosen answers fixed 1,015 wrong ties versus 292 random.
[C111](column/00111-request-input/README.md) reduced held
errors from 4,146 to 1,486 by requesting raw history after
all candidates failed. Switching empty cost 6,298.
[C112](column/00112-recent-history/README.md) used the first
21 records and let the reader pick its remaining questions.
That solved 207 of 228 requests versus 159 with fixed
questions and 224 with full memory. Test the smaller buffer
on new layouts with controlled detector failures.
[Try different memory budgets](/home/user/data/research/column/exp_00112/001_recent_history/comparison.html).

[C94](column/00094-asking-once/README.md) found that asking
by disagreement hurt when all routes lacked the distinction.
[C99](column/00099-borrowed-pair/README.md) borrowed an extra
message, reducing error there from 35.02% to 24.46%. Early
access reached 8.85%. Try learning which signal to request.
[Inspect borrowed messages](/home/user/data/research/column/exp_00099/001_borrowed_pair/comparison.html).

[F117](llm-fundamentals/00117-shared-spelling/README.md) learned
a 27-index i/o exchange after a [change alarm](llm-fundamentals/00113-protect-return/README.md).
Reading one learner both ways beat [two learners](llm-fundamentals/00115-wake-parent/README.md)
on both final spellings in four related streams. Raw weights
still forgot. Keep full mixing. The [F116](llm-fundamentals/00116-prefix-agreement/README.md)
shortcut missed twice with three readers.
[See the readings trade places](/home/user/data/research/llm-fundamentals/exp_00117/001_spelling/comparison.html).

[F118](llm-fundamentals/00118-frozen-alarms/README.md) detected all
96 changes within 32 passages with two alarms. Winner identity
missed every r/s swap. Rising loss missed every i/o swap.
Neither detected the r/s return.
[F119](llm-fundamentals/00119-own-progress/README.md) used the learner's
progress to detect all eight spelling changes. Word reversal
passed. The saved reader kept ordinary text about equally
well after both changes, yet Always did better after r/s.
Test whether a shared reversible interface can recover that
advantage while retaining the new spelling.
[Compare the controls](/home/user/data/research/llm-fundamentals/exp_00119/001_progress/comparison.html).

The [decision history](DECISIONS.md) records paused tests,
including [Shakespeare parent messages](DECISIONS.md#pause-shakespeare-parent-messages).
Keep the closed exam sealed.

## A small reasoning model from scratch

**Planned after the first usable context implementation.** How small can a Transformer be and still
combine familiar facts to solve an unfamiliar problem? We want a model we can retrain locally and
inspect at every step. Keep Qwen2.5-3B-Instruct frozen as a reference and optional teacher.

A practical sign that we are ready is being able to replay one stream of interleaved activities,
return after an interruption and inspect which version of a fact reached the model. We should be
able to compare the same question with retrieved evidence, correct evidence supplied directly and
memory switched off. That will help separate a missed lookup from a reasoning mistake.

### First comparison

Start with a conventional dense Transformer and a shared subword tokenizer. Compare **1M, 5M, 10M,
30M and 100M parameters** as a proposed size range. Begin with one small pilot, measure actual
throughput and memory use, then budget the sweep. Keep training examples, token budgets and open
evaluation cases matched. Find the smallest model that generalizes before adding architecture changes.

1. Learn simple English from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).
2. Learn relationships from [bAbI](https://github.com/facebookarchive/bAbI-tasks) and generated
   transfers. The simulator can verify who held each object at every step.
3. Combine facts across events. Hold out verbs, combinations of actors and objects, and longer
   chains. Later, try [HotpotQA](https://hotpotqa.github.io/) for questions grounded in several passages.
4. Connect the same model to our context implementation. Test when to write a summary, retrieve
   another fact or ask for evidence. Compare reasoning directly over summary vectors with reading text.
5. Continue learning during interruptions and measure acquisition, retention and recovery separately.

**A test worth keeping.** If John gives Mary a box, Mary goes to the kitchen and gives the box
to Peter there, who had it before Peter, and where did the handoff happen? Swap two actors, change
the location, insert an unrelated transfer or remove the location clue. Score each intermediate
fact and require the answer to change only when the evidence warrants it.
[F600](llm-fundamentals/00600-memory-width/README.md) showed how two wrong choices can cancel.
[F602](llm-fundamentals/00602-memory-transfer-roles/README.md) showed why an exact grammar rule
is a useful control. Keep both tests when comparing model sizes.

Once we have a reproducible baseline, use it to test Butterfly or Cycle projections, hierarchical
memory, competing predictors and fast or slow updates one change at a time.

## Research priorities

| In order | Decision to learn | What would count as progress |
|---|---|---|
| [1. Temporary branching](#1-temporary-branching) | When is a skill worth protecting? | Keep useful parents, learn the new stream and release unnecessary copies. |
| [2. Smallest necessary branch](#2-smallest-necessary-branch) | How much has to change? | Match a full copy's acquisition and retention with fewer private parameters. |
| [3. Learned connections](#3-learned-connections) | Who should exchange information? | Improve downstream predictions over fixed and shuffled wiring at equal cost. |
| [4. Recursive composition](#4-recursive-composition) | Can a learned combination become a reusable skill? | Solve unfamiliar combinations while the constituent skills stay frozen. |

## Independent decisions inside a predictor

A predictor might be a local cell, a layer, a whole Transformer or a group of predictors with a common
interface. Start with the smallest unit on which a question can be answered. A predictor should be able to
give a good answer without changing its weights. An idle predictor should occasionally get to try a forecast
without having to win a training update first.

| Decision | Question for the predictor | Evidence to try |
|---|---|---|
| Activation | Is this input relevant to me? | Similarity, cue order, recent activity in neighbors |
| Prediction | What do I expect next? | Local history and messages from active neighbors |
| Competition | Does my answer help the group? | Error with and without my contribution, compared with a cheap fallback |
| Plasticity | Should I learn from this observation? | Whether an update improves predictions on later observations |
| Protection | Would that update damage a useful computation? | A short trial and a self-generated examination |
| Branching | Can a small variation handle the conflict? | Gain from a private change compared with continued sharing |
| Connectivity | Whose information helps me predict? | Improvement beyond common background activity |
| Resources | Am I still worth keeping active or in memory? | Benefit on returns, redundant predictions, bytes and time |

For example, a familiar input can activate a confident predictor that learns very little. During a conflict
the same predictor could keep answering while a copy learns. A neighbor might learn from those answers while
the source stays fixed. Measure who predicted, who influenced the answer and who changed on each trial.
Start with explicit controls for these choices. Then test which choices predictors can make from local
evidence under a shared resource budget.

## 1. Temporary branching

[F85](llm-fundamentals/00085-second-window/README.md) found that a copy could follow the original learning
trajectory while a parent remained available. In [F87](llm-fundamentals/00087-smaller-shifts/README.md)
swapping **i** and **o** damaged old story predictions in both training orders without triggering the alarm
in 512 updates. [F94](llm-fundamentals/00094-dream-check/README.md) caught all eight large losses with
generated passages at 512 updates, but flagged every case at the smaller cutoff.
[F95](llm-fundamentals/00095-dream-order/README.md) missed all eight after shuffling the same letters.
[F96](llm-fundamentals/00096-early-branch/README.md) tested the first four
clocks below and acted at 128. The decision at 64 identified nine of ten useful parents with
no false alarms. Starting a backup in time was critical.
[F98](llm-fundamentals/00098-rolling-backup/README.md) tested the simpler signal
on 32 returns per skill. At the first decision it missed two useful parents and kept
four others. Repeating the trial protected both missed swaps. The generated exam lost
both swaps in one order. Preserve the early checkpoint when testing later decisions.
[F100](llm-fundamentals/00100-backup-access/README.md) found that the backup voted
on 499 of 512 i/o returns across phases and later stopped voting on 226. Separate delay
in first activation from time spent asleep after it has joined.
[F105](llm-fundamentals/00105-backup-patience/README.md) reduced the second
cost to 0.00354 by waiting for two failures. The first still cost 0.02878.
The additional votes broke the budget on eight streams.
[F106](llm-fundamentals/00106-earlier-checks/README.md) used half the backup
forecasts on every visit as well as stream H. Advancing checks after recent errors
helped the first vote arrive sooner. Later gaps while eligible to vote
cost 0.10160 of the 0.13732 excess bits per character after a spelling swap.
[F108](llm-fundamentals/00108-every-vote/README.md) allowed every
paid call to vote. All six schedules still missed all four spelling
cases. Only an answer-aware choice tailored to each visit reached
the margin with two votes in every four blocks.

[F101](llm-fundamentals/00101-frozen-tree/README.md) used preserved parents as
detectors for finer competition. All four sibling pairs beat both shuffled routes
and each parent's best single child. The tree lost to direct competition. Separate
the value of the new predictors from the value of restricting access to them.
[F102](llm-fundamentals/00102-flexible-routing/README.md) recovered access with
a cheap selector and extra competition on uncertain inputs.
[F107](llm-fundamentals/00107-learning-routes/README.md) passed during
mixed practice too. [F109](llm-fundamentals/00109-long-absence/README.md)
lost four old tests in each order during a long absence. The
damage persisted even when keeping the old winners.
[F111](llm-fundamentals/00111-one-learner/README.md) preserved the
originals and let a single copy learn. Acquisition improved over
competition. Letting the new copy answer caused the remaining losses.

### First comparison and replication controls

Use the same pretrained pairs and incoming excerpts across conditions. Include a familiar Shakespeare return,
ordinary new stories, the previously detected **a/e** exchange and the missed **i/o** exchange. Start small
and repeat promising comparisons in the reverse training order and on fresh documents by another author.

| Condition | What it tells us |
|---|---|
| Continue sharing | How much damage and acquisition occur without extra capacity? |
| Keep a permanent copy at the alarm | What does keeping every proposed branch cost? |
| Try a temporary copy at the alarm | Can an examination reject unnecessary branches? |
| Try a temporary copy periodically | How much does requiring surprise cause us to miss? |

Give temporary policies the same allowance for trial starts and one spare at a time. Set the periodic schedule
in advance, vary its phase and keep it independent of source changes. Carry routing and alarm history across
switches. Report actual trials, missed changes and delay from each change as well as time since the fork.

1. At a fork, select the parent by recent prediction error as in [F82](llm-fundamentals/00082-copy-window/README.md).
   Preserve the parent and copy its weights and optimizer state. Have the pre-fork learners generate a fixed
   examination following F94. Use these passages only for scoring. Keep real earlier examples out of the decision.
2. At **16, 32, 64 and 128 updates** after the fork, compare the same system with both available, with the parent
   removed and with the copy removed. Keep the other learners fixed for each comparison. Score incoming text
   before learning from it. Use the same generated passages and identical starting conditions for the router.
   For each old skill, subtract loss with both present from loss without the parent. A positive difference
   measures the benefit of keeping the parent. Record the parent's standalone score separately.
   Follow [the matched routing check](llm-fundamentals/tasks/00083-return-access.md#records-and-controls)
   on the same ordered targets. Measure both branches on both skills. [F58](llm-fundamentals/00058-fast-opening/README.md)
   showed why their roles cannot be assumed.
3. Try a three-way decision. Release a copy that adds no predictive value. Replace the parent when the copy
   improves incoming predictions and preserves earlier ones. Keep both when the copy helps on new input and
   removing the parent hurts on the examination. Set margins before the comparison and record uncertain cases.
4. First score all four decision times on identical trajectories. Then run the chosen rule online so its
   decisions affect later learning. Independently evaluate the worst increase in bits per character on the
   earlier open probes at each checkpoint and at 512 updates. Measure the first real return **before relearning**.

**What would change the plan?** A parent earns its place if removing it hurts actual routed predictions at
comparable new learning. Compare with simply storing a frozen backup. If the parent scores well alone but
the deployed network still fails, investigate access to the skill. If periodic copies catch damage the alarm
misses, keep periodic trials in contention. If the exam repeatedly keeps copies on familiar material or misses
severe damage, fix the decision rule before scaling.

## 2. Smallest necessary branch

An [80-weight command adapter](visual-motor-agent/00481-second-rule/README.md) preserved two reversals.
[Private vectors](visual-motor-agent/00295-packed/README.md) came close to three full predictors, yet one
misrouted episode caused severe damage. In [F27](llm-fundamentals/00027-private-path/README.md) the only
language path meeting both quality limits added 28.5% more weights. These were different tasks.

[F97](llm-fundamentals/00097-branch-size/README.md) held the assignment fixed. The map led at 128
on i/o, then trailed full by 0.02539 and 0.07298 bits per character at 512. Reversing words
left the best smaller option at least 0.6785 behind. Frozen originals guaranteed that the old
probe losses stayed within the margin.
[F99](llm-fundamentals/00099-lock-map/README.md) tested new stories. Storing 27 indices
and 3,072 private values met both learning limits on i/o and r/s in both orders. Only Full
passed on plain stories. Both Full and the small branch still lost over 0.03 on the average
first return after each swap. [F100](llm-fundamentals/00100-backup-access/README.md)
lowered the gap on all eight comparisons by adjusting the priors. With the switch
hidden, both learned branches still missed both exchanges in SG.

Hold the conflict, starting checkpoint, examples and fork time fixed. First isolate capacity by giving each
candidate the same routing decisions. Then let the network choose. Compare routing alone, a learned input
or output mapping, private parameter vectors, a private attention or feedforward block, one duplicated layer
and a full copy. Freeze the shared computation during this comparison. Give each option the same small budget
for learning-rate selection.

Measure acquisition speed, immediate retention, first-return performance, extra weights, optimizer memory
and runtime. Choose the smallest option that meets both quality limits set against the full copy. Try a
change of underlying rule alongside a symbol remapping. A cheap solution to a spelling change may only
have learned the alphabet. Eventually test whether the learner can escalate to a larger branch on its own.

## 3. Learned connections

[C32](column/00032-learned-neighbors/README.md) tested the design below on two seeds.
The shortlist beat fixed and shuffled links without relying on refusal. Raw and
adjusted scores kept all 32 useful pairs and tied on fresh fair scenes. [C34](column/00034-four-links/README.md)
reduced the list to four. Both rankings still kept all useful inputs.
[C61](column/00061-noisy-links/README.md) flipped one input
and its copy together during discovery. At 25% Adjusted cut live
errors from 3,552 to 348 with equal pair checks. Raw won live with
hidden inputs. [C63](column/00063-noisy-practice/README.md)
removed clean practice before separation. Adjusted retained its
visible advantage on all six seeds. [C64](column/00064-waiting-pairs/README.md)
improved average errors with faster rechecks but missed the
per-seed target. Distinguish additional exits from faster returns.

[C65](column/00065-parity-links/README.md) showed that even
a previous scene can reveal XOR inputs if the regime persists.
[C66](column/00066-single-partner/README.md) removed the
rhythm and all copies. Open won against the permanent shortlist
at two pair checks, with higher memory and CPU cost.
[C68](column/00068-reopen-links/README.md) beat both
by revising the shortlist using all observations. The initial
peak of 276 pairs remained. [C72](column/00072-six-from-start/README.md)
cut that peak to six by maintaining all individual sender counts.

Use the simpler **Reserve** rule from [C31](column/00031-repeated-patches/README.md). A leader and a
rotating challenger preserve slow votes but react quickly to contradictions. Add the background comparison
from [S33](thalamus-sorter/00033-discount-activity/README.md). It rejected shared-rhythm decoys, yet its
measured prediction gain came entirely from falling back to a constant guess.

Give receivers a useful pair, a shared rhythm and a perfect shortcut that later breaks. Vary feedback noise,
hide inputs and test the original rule again before relearning. Compare learned wiring with fixed wiring,
shuffled learned links of the same degree and competition alone. Match pair checks and messages, charge for
sorting and background estimation, and repeat at equal total compute.

Require better predictions on visible inputs at matched coverage. Report errors during acquisition, recovery
time, false refusals, fallback accuracy and hidden-input performance separately. If the only gain is safer
refusal, record that capability and keep the connection-learning question open.

## 4. Recursive composition

[C109](column/00109-recombine-detectors/README.md) learned a new function from eight messages with
their source addresses hidden. With just 32 reports per task
it made 28,318 held errors versus 54,646 relearning the
lower detectors and 395,522 after shuffling learned tables.
Given the four true raw inputs, partition search did better
overall, though it made more errors on never-seen patterns.
Simple lookup on those inputs made 66,368 errors. This tests
new combinations of familiar signals on known layouts.
It requires prior training, known starts and a fixed family
of 224 combinations.

[C74](column/00074-frozen-messages/README.md) trained two
layers in sequence using a local correctness bit at each level.
The top layer discovered disjoint pairs of messages to solve
four-bit parity. [C76](column/00076-held-messages/README.md)
generalized perfectly to unseen combinations on the unique split.
On the ambiguous split both tables were present in every cell,
leaving a selection problem.

[C33](column/00033-frozen-tiles/README.md) tested the sequence below. The learned
symbol assignment worked and every intermediate swap redirected the answer.
The extension supplied two pairs with the first always correct. [C35](column/00035-balanced-groups/README.md)
varied both the assignment and the order. Both seeds passed. [C36](column/00036-discover-groups/README.md)
then recovered groups without a list. The balanced schedule makes recovery
easy to explain. [C37](column/00037-uneven-exploration/README.md)
retained exact recovery with random sampling but missed the planned early lead.
[C38](column/00038-limited-memory/README.md) matched full memory at the end
with four slots but took longer to admit useful operations.
[C60](column/00060-early-admission/README.md) accelerated
admission, with a gain at 256 on just one of four streams.
[C62](column/00062-vote-age/README.md) reduced reversals
but delayed first wins with a 64-trial minimum age.
[C39](column/00039-recursive-actions/README.md) used the unrestricted C37
winners for a second round of discovery. Both seeds recovered all three
effects at both lengths. [C40](column/00040-group-boundaries/README.md)
held group count fixed. Shuffled lengths slowed discovery but preserved
enough alignment to leave the final advantage of original boundaries
unresolved. [C41](column/00041-shifted-cuts/README.md) displaced all five
cuts. The result fell below individual moves. [C42](column/00042-learned-cuts/README.md)
inferred cuts from recurring pieces and sped up discovery at fixed
piece count. [C43](column/00043-unknown-count/README.md) retained
perfect transfer after hiding that count despite many split errors.
[C44](column/00044-variable-count/README.md) varied true counts and
exposed residual errors when applying an operation within a parsed
sequence. [C45](column/00045-matched-moves/README.md) matched primitive
move totals and confirmed sensitivity to order. [C46](column/00046-split-effects/README.md)
tested two rules for combining scores. Different cuts sometimes
preserved even the edited outcome. [C47](column/00047-ambiguous-context/README.md)
allowed both groupings and found that preceding context helped on
conflicts. [C48](column/00048-cue-reliability/README.md) found that
estimates of cue reliability transferred inconsistently.
[C49](column/00049-practice-selection/README.md) improved forecasts
by asking where likely explanations disagreed.
[C50](column/00050-family-balance/README.md) found that balancing
families recovered part of the gain.
[C51](column/00051-borrowed-curiosity/README.md) found a modest
average benefit of matching questions to a learner's own feedback
with full access. [C52](column/00052-fresh-pairs/README.md)
replicated the average gain on fresh pairs, with a smaller gain
on excluded families. [C53](column/00053-shared-questions/README.md)
reduced distinct requests by sharing choices, at some cost to
full-pool forecasts. [C54](column/00054-cell-curiosity/README.md)
found that disagreement among competitive cells could miss common
patterns. [C55](column/00055-random-exploration/README.md)
recovered the missed pattern with random exploration. Keep measuring
previously learned patterns because some later predictions regressed.
[C59](column/00059-practice-timing/README.md) showed why
tracking individual examples matters. Random recovered most
of the cases that only guided practice got right initially.

Start with asymmetric tiles. Independently learn **A** to rotate a tile a quarter turn, **B** to reflect it
and **C** to locate a marked feature. Freeze all three. Choose examples on which order changes the answer.

| Test | What may learn | What it establishes |
|---|---|---|
| Supply the route A → B → C | Nothing | The learned interfaces work together. |
| Learn to select routes from cues on familiar combinations | Connections and selector only | Existing computations can support new behavior. |
| Hold out B → A → C and A → A → C | Nothing during evaluation | The selector can recombine known operations and reuse a step. |
| Expose A → B as one callable predictor and use it in a longer unseen route | Freeze the group and its internal routing | A learned combination can itself serve as a building block. |

Use new tiles and compare with shuffled connections and a direct predictor at matched cost. Swap intermediate
outputs between examples and check whether the answer follows the substituted state. Check the skills in
isolation afterwards. A supplied route tests compatibility. Claim independent composition only when the network
chooses the right route on unseen combinations.

This extends the [neighboring-cell example](BRANCHING.md#start-with-two-neighbors). As in dynamic programming,
the aim is to solve small problems once and reuse their solutions. Computations can share inputs, branch,
merge and send feedback. A strict tree would prevent some of that reuse.

### Simplify a learned network

[Two later tests](BRANCHING.md#when-can-we-remove-or-share-a-predictor) follow growth.
Bypass a parent left with one child after pruning. Try one shared Transformer where
two branches often fire together. In both cases compare rare returns and continued
learning before retiring the original nodes.

## How to keep the goal in view

- Run small comparisons, change one mechanism at a time and set success and stopping criteria before training.
  Use open probes for development. Keep the closed exam sealed.
- After each decisive result, update **Where to resume** and link the report beside the question it answers.
  Put reusable methods and negative results in the [toolbox](TOOLBOX.md).
- Defer larger expert banks and additional teacher timescales until these four questions are clearer.
  Revisit scale when a measured capacity limit justifies it.
- The eventual test is one continuous stream where old skills return in unfamiliar combinations. Measure
  what the network can do immediately, how quickly it learns what is missing and how its memory and compute
  grow. A useful system should need progressively less new learning for problems built from familiar parts.
