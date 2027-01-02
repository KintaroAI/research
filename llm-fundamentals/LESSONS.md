# Reading individual language experiments

[F143](00143-crossed/README.md) uses actual grouped projections and pooled history.
Use the same declared context capacity for incremental and parallel scores. Run
`make sample` in its folder for CPU generation. Its training and timing need fused
BF16 CUDA attention. Long-context results measure runtime only.

[F144](00144-graph/README.md) captures a complete fixed-shape GPU step.
Clone its metrics before another replay. Keep rates on the device.

[F145](00145-rare-cue/README.md) stops on failed admission.
Use `make audit-pilot page` on the saved controls after that stop.

[F147](00147-typed-cue/README.md) checks single cues separately.
A good pilot alone cannot establish that every control learned the target.

[F148](00148-rate-check/README.md) found early loss improvements misleading.
Track held loss and query scale past 15k. Reuse F146's exact corpus hashes.

[F146](00146-story-depth/README.md) uses disjoint TinyStories streams, 100k
updates and a 360-second control. Validate the Dense trajectory and
read continuations before interpreting efficiency. Keep data01 separate.

[F150](00150-thin-cue/README.md) trained a pooled reader to retrieve
a single remote digit. Check cue counts and erasure alongside step counts.

[F149](00149-story-rate/README.md) shows that qualifying a learning rate at 20k
can miss a late collapse. Retain the complete trajectory and measure both readers.

[F151](00151-qk-scale/README.md) normalizes per head before pooling.
Restore the same projection hooks for scoring and generation. The
state dict alone cannot encode which attention transform was used.

[F155](00155-cue-order/README.md) trained the same 960 repeated
digit batches in three orders. Test before and after singleton practice.
A common suffix of 480 steps erased the early ordering advantage.

[F152](00152-story-name/README.md) reserves data01 for a changed-name test.
Run `make eligibility` for the independent input reconstruction on
the failed training prerequisite. Do not score unstable checkpoints.

[F154](00154-story-small-rate/README.md) sustained one grouped reader.
Check loss, erasure and unfiltered samples together. Good byte prediction
can coexist with poor continuity and negligible use of older summaries.

[F156](00156-story-normalized/README.md) separates grouped projections
from pooling. Use normalized Tree and Dense as controls. Keep the same
loader for every downstream probe. Read the samples as well as byte scores.

[F158](00158-normalized-name/README.md) changes just one earlier name.
Report how often both versions win in their own context. Strong
original-only accuracy can conceal a preference independent of the cue.

[F159](00159-normalized-cost/README.md) times all four normalized
updates on one device. Compare within a shape. The last row doubles
the target count. Use the real fits to judge quality.

[F157](00157-story-normalized-long/README.md) compares two normalized
100k fits per architecture on the same 3090. Use the current verify
target. The original class-strided FP32 audit failed a per-byte
precision check. The replacement checks the training layout and
independent FP64 losses against the original thresholds.

[F160](00160-summary-content/README.md) changes only older summaries
on frozen Cross. Use the aligned donor and erasure controls together.
The first start inspired the test.

[F162](00162-name-landmarks/README.md) applies exact sparse
visibility to a frozen Dense with an existing copying skill.
Keep the same priority permutation between masks. Measure ordinary
loss as well as pair retrieval.

[F163](00163-prefix-keys/README.md) keeps the slot budget fixed.
Use the overlap analysis for any experiment reserving input positions.
Do not include keys that contain the answer as a neutral control.

[F164](00164-sparse-layers/README.md) checks all layer subsets on frozen Dense.
Read patterns from input to output. Treat the ordinary loss threshold
as a separate requirement from the name count. Any F stays quadratic.

[F161](00161-tree-long/README.md) closes the 8k comparison.
Use `make readback` there to check the saved states and compare all
128 blocks without a GPU. Keep F151 normalization on for inference.
Use F159 for timing and F158 for the separate 2k name intervention.

[F165](00165-channel-cost/README.md) uses full causal attention in every reader.
Use `channel_model.Reader` for the width tests. Keep the independent
`channel_reference` check and measured update timing alongside operation counts.

[F166](00166-channel-stories/README.md) uses full attention for every reader. Pair starts within width.
Compare measured elapsed time within GPU and report F167 separately for compact controls.

[F167](00167-channel-budget/README.md) compares verified F166 fits to narrower Dense on the same GPU.
Compare both steps and the training clock. Check the parameter mismatch in each row.

[F168](00168-channel-names/README.md) reuses all 26 earlier readers. Keep the entire prefix within 512 bytes
and score both whole names on each version. Preserve the F158 selector and verify the changed spans.

[F169](00169-channel-groups/README.md) requires matched initialization between the two partner schedules.
Compare with Butterfly at equal parameter count at 1,024. Use F167 for a compact alternative.

[F170](00170-channel-transfer/README.md) holds stories fixed while changing the candidate pair to
unseen spellings. Exclude both training streams and resample by pair identity.

[F171](00171-channel-latency/README.md) times prefill separately from a single cached step. Use the
original 4090, explicit prefix and final slot, and the F170 reader hashes.

[F172](00172-channel-neighbors/README.md) requires the F171 cache and both starts. Compare against Dense 768
when judging Cycle256 at 2,048. Measure full prefill and one cached step separately.
[Eight-study offline guide](/home/user/data/research/2026-12-29-channels/index.html).

[F173](00173-channel-clock/README.md) compares synchronized training seconds on the 4090. Keep the F166
control and hardware checks. Its fresh fits extend the training permutation and decay
over the last 30% of the clock. Raise the explicit 100k cap for a projected longer run.

[F174](00174-search-routes/README.md) checks bounded retrieval on full F157 states. Include the best possible
four-block coverage and compare retained summaries to dropping them. Use actual
loss after replacing all layers before claiming language quality.

[F175](00175-search-reader/README.md) requires recomputing sparse history in all four layers. Keep the same
number of summary votes and exact reads for Recent and Mean. Use the
per-quarter loss and the readout and prefix checks.

[F176](00176-search-layers/README.md) restores just one layer at a time. Use the gain on the original target
alongside the error in individual heads. Every full-layer repair is quadratic.

[F177](00177-search-groups/README.md) compares equal slot counts inside rejected nodes. Fit centers only
on training keys. Keep the Time control, per-row uncertainty and full-reader comparison.

[F178](00178-attention-replay/README.md) separates GPU capture from CPU replay. [Guide](../ATTENTION_REPLAY.md).
Use the prepared pack, show both row and output error, and recheck promising
methods through the full reader.

[F179](00179-attention-sharing/README.md) uses the NumPy capture with a stateful selector. Include tile anchors
and contiguous positions. Verify the full reader before claiming time savings.

[F180](00180-search-tiled/README.md) uses the first query in each tile for selection. Recompute weights at every byte.
Check both recency and unshared search under the same summary budget.

[F181](00181-search-speed/README.md) compares warmed CUDA graphs with changing resident inputs. Record
paired medians, separate memory measures and quality at a supported length.

[F182](00182-attention-budget/README.md) lets a single attention query expand its search. Keep the details
until the last possible expansion. Include a control with permuted addresses.

[F183](00183-attention-allocate/README.md) fits read allocation with visible partial outputs. Include a fixed
per-layer split and a perfect-information bound before training a larger allocator.

[F184](00184-search-bind/README.md) requires changing both a query and its binding in matched prompts.
Qualify the full reader before comparing sparse access. Check deterministic graph updates.

[F185](00185-search-shift/README.md) adds a fixed causal delay before positions. Use its restore factory,
which includes the input hook, for qualified synthetic retrieval tests.

[F186](00186-search-lookup/README.md) compares final reads against the same sparse history. Trace per-head
access, paired answer changes and an exhaustive final question.

[F187](00187-search-suffix/README.md) recomputes causal suffixes from a common sparse prefix. Charge all retries
and check errors that survive high-confidence exits.

[F188](00188-search-exception/README.md) keeps the farthest key and its correct value out of the mean. Check
weighted counts, rare access and random versus time-matched controls.

[F189](00189-search-transfer/README.md) uses unadapted F157 weights for exception transfer. Keep the original
Time8 reduction and match score slots among the new controls.

[F190](00190-latent-message/README.md) compresses eight frozen layer-two states into one. Score downstream
behavior only at completed group ends. The encoder is noncausal within a group.

[F191](00191-latent-recipient/README.md) reads completed F190 messages with fresh supervised decoders. Scan
all training offsets for novelty. Reversing contextual states keeps their old histories.

[F192](00192-latent-bits/README.md) packs F190 Ordered messages and tests both frozen readers. Count
2,048 bytes for shared tables and 128 per four-bit record.

[F193](00193-latent-edits/README.md) requires 75% direct recovery on every combination. Stop after
preflight for the original four phrases.

[F194](00194-latent-pair/README.md) checks a second adjective in the F193 driver. Run make audit to
count direct errors for both sets of phrases. Stop before report edits.

[F195](00195-tree-recall/README.md) checks F158 pairs with the original 8K slot count. Preserve that capacity in later probes.

[F196](00196-branch-cost/README.md) compares hierarchical selections to exhaustive squared distance and checks the optimizer before timing.

[F197](00197-summary-readout/README.md) crosses matched pointwise probes and restored states. Check each difficult phrase.

[F198](00198-summary-recursive/README.md) checks root order by reversing children and testing a frozen recipient at a completed boundary.

[F199](00199-branch-replay/README.md) uses deterministic eager repetition and graph checks before timing Key versus Tree, random, two means and Dense.

[F200](00200-summary-history/README.md) crosses old and recent states to verify use of stored information. The four-state rescue is an oracle.

[F201](00201-branch-pilot/README.md) preserves optimizer state on a short pilot before comparing paired recall at the full training horizon.

[F203](00203-attention-idle/README.md) exposes separate arrival, query, idle and drain budgets, including the peak raw backlog.

[F205](00205-exception-budget/README.md) measures whether the peak key still exists in the index before measuring which candidates become votes.

[F206](00206-attention-credit/README.md) accounts for the coarse probe before a second read. Log the prefix balance and peak as well as cumulative work.

[F207](00207-attention-content/README.md) uses a balanced median split at each background merge with a chronological fallback.

[F208](00208-attention-menu/README.md) reuses mean-key scores to pay for allocation. Keep width-only and key-only controls after the common beam.

[F209](00209-attention-moments/README.md) uses projected key–value covariance and score variance to adjust each group for the current query.

[F210](00210-span-probe/README.md) intervenes on the location of exact attention and holds the rest of the frozen reader fixed.

[F212](00212-prompt-retry/README.md) preserves each layer’s own approximate history and substitutes only the requested attention outputs.

[F213](00213-branch-bridge/README.md) trains a single layer of longer exact access and checks it against an equally placed narrower layer.

[F211](00211-menu-transfer/README.md) tests allocation in an entire frozen language model after first qualifying it on replay.

[F204](00204-summary-query/README.md) uses a fixed pre-answer query to select exact detail from a compressed history and crosses the old and recent cues.

[F215](00215-remote-votes/README.md) separates which old keys to keep from how many votes they represent.

[F216](00216-prompt-auto/README.md) compares a causal uppercase cue with equal allocated reads delayed by one or 64 bytes.

[F217](00217-prompt-shift/README.md) moves both mentions by the same offset and checks stored evidence before retrying.

[F218](00218-summary-detail/README.md) holds the answer fixed while giving the selector finer messages and controlling for preferred locations.

[F220](00220-fold-votes/README.md) compares age-dependent resolution with the same number of count-weighted means and measures warmed whole-prompt speed.

[F219](00219-native-retry/README.md) asks whether a model trained with compressed attention can still read the raw keys when needed.

[F221](00221-name-place/README.md) separates a change in position code from a change in available history.

[F222](00222-summary-budget/README.md) asks how far a query can go by opening several short disjoint spans.

[F224](00224-last-retry/README.md) checks the apparent benefit of full final-layer requests after adding real history.

[F202](00202-branch-long/README.md) trains and times the same TinyStories readers for 100k steps, then tests whether a changed earlier name changes the answer.

[F223](00223-fold-front/README.md) compares reallocating the same votes and buying more when the model needs farther details.

[F225](00225-bridge-retry/README.md) tests four explicitly timed full reads in a trained wide-window layer after a long prefix.

[F226](00226-bridge-blend/README.md) checks fixed probability mixtures using saved scores with no new model calls.

[F214](00214-bridge-long/README.md) isolates the effect of training one exact layer with access to a larger local window.

[F227](00227-fold-placement/README.md) checks whether a compressed reader still recalls an early mention when real text precedes the story.

[F228](00228-fold-scatter/README.md) places the first mention on 32 different pages in new stories and compares paired spelling changes at two distances.

[F229](00229-forest-replay/README.md) compares reopening the same number of nodes by mass, age and displaced priority on recorded queries.

[F230](00230-forest-frontier/README.md) tests a binary archive and extra reads of recent children in the full model.

[F232](00232-forest-stream/README.md) tests one-byte updates of the fixed recent-first schedule and checks every logit against each parallel policy.

[F233](00233-fold-depth/README.md) swaps each Fold128 layer back to Dense and checks the reciprocal early-stack intervention.

[F231](00231-fold-tune/README.md) continues Fold128 and Dense on identical stories and compares both ordinary probability and paired retrieval across four checkpoints.

[F234](00234-forest-window/README.md) compares recent-first tree memory with a same-cost recent window and masking all non-singletons.

[F235](00235-deep-names/README.md) builds new long-gap prompts with no individual first-name keys and checks the Dense prerequisite before testing compression.

[F236](00236-forest-paths/README.md) descends inside individual summary entries using the last-layer query, with shifted paths and full reads as controls.

[F237](00237-forest-archive/README.md) backs the compact live cache with a separate store and verifies every path, leaf, parent and last-layer read.

[F239](00239-path-fidelity/README.md) measures agreement with a full last-layer read on every long prefix, including cases where a teacher may be wrong.

[F238](00238-recent-tune/README.md) continues the recent-first tree from both Dense starts, matching F231 schedules and checking a full last layer before and after.

[F240](00240-path-prefill/README.md) uses a Triton kernel to refine four paths in the last layer of every eligible position, including ranking and gathering in the timing.

[F241](00241-path-adapt/README.md) tests a fixed four-path read and matched displaced starts on both F238 trajectories before and after training.

[F242](00242-path-transfer/README.md) holds out new stories and moves the question to pages where no part of the earlier spelling has an individual entry in the fourth layer.

[F243](00243-path-gate/README.md) calibrates a per-head search threshold on separate passages and checks rotating decisions to other heads at the same positions.

[F245](00245-path-combined/README.md) checks trained search at all positions on the same reader against continued Dense on pooled names and separate passages.

[F244](00244-path-precision/README.md) reads BF16 groups in place, checks exact path choices and measures against explicitly dispatched Flash Dense across five prompt lengths.

[F246](00246-path-coarse/README.md) shrinks each remote node at fixed query positions, then varies how many paths can be reopened.

[F247](00247-path-stream/README.md) retains merged last-layer pages on device and reopens paths during live appends, comparing all three readers with the same page kernel.

[F248](00248-path-deploy/README.md) uses the same captured BF16 readers for prompt timing, ordinary text loss and difficult spelling choices with matched continuation.

[F249](00249-path-length/README.md) prepends real text to unchanged 8K targets, requalifying BF16 Dense at each length before comparing trained Key4.

[F250](00250-path-order/README.md) reallocates 128 splits across eight rounds, letting either child win another split at the next round.

[F251](00251-path-hit/README.md) replays the original choices, restoring selected parents in place of their descendants to isolate which intervals carried useful evidence.

[F252](00252-path-position/README.md) isolates an offset in position codes from extra text and screens wrapping and two frequency rescalings on separate Dense pilots.

[F253](00253-path-descend/README.md) reranks only descendants of the first 32 choices while keeping other groups in the final vote.

[F254](00254-path-learn/README.md) continues native Dense and Recent for the same 16.384 million labels and rechecks the original 8K text.

[F255](00255-path-values/README.md) separates changes to a parent’s voting weight from the contents returned by its children.

[F256](00256-path-detail/README.md) reconstructs children recursively from the live value and an int8 half-difference with one FP32 scale per 64 entries.

[F257](00257-subword-corpus/README.md) fits a ByteLevel BPE, saves byte spellings and verifies the packed streams independently.

[F259](00259-subword-slots/README.md) compares contextual means, learned summaries and hard symbol pairs with only the serialized message reaching the decoder.

[F260](00260-subword-events/README.md) contrasts an event with its reversal using identical candidate words, varied verb and both name orders. Check the decoded roles independently.

[F258](00258-subword-dense/README.md) trains and verifies a tied 10,000-subword reader with ordinary causal text examples and full-spelling paired checks.

[F262](00262-subword-bits/README.md) compares decoder updates to selected codes, a marginal usage penalty and twelve binary choices per slot.

[F261](00261-subword-prior/README.md) repeats the short-span and event tests with a language start while keeping original codes, positions and training order.

[F265](00265-subword-consequence/README.md) tests whether a predicted return changes the geometry of frozen transfer messages.

[F268](00268-subword-holdout/README.md) reserves independent stories with four pairs of related animal words at opposite positions.

[F263](00263-subword-recursion/README.md) checks source-free expansion after three recursive merges.

[F266](00266-subword-precision/README.md) separates rounding at a stored root from compounding errors on the way down and up.

[F267](00267-subword-animals/README.md) tests whether nearby messages preserve related animals, actions and themes across different words and positions.

[F264](00264-subword-rate/README.md) measures recovery with one, two or four independently chosen rows per slot at fixed parameter count.

[F269](00269-subword-natural/README.md) tests related words across story fragments, fixed contexts and neutral markers.

[F271](00271-subword-roles/README.md) tests the F265 return key across new names, verbs and positions, then expands the gallery to 1,056 events.

[F272](00272-subword-categorical/README.md) trains recursive child ID restoration with a 12-byte message at every depth.

[F273](00273-subword-future/README.md) tests whether a frozen message predicting ordinary continuation improves retrieval across words.

[F275](00275-subword-synopsis/README.md) builds source retrieval questions with matched lexical rivals.

[F278](00278-subword-expanded/README.md) expands the open synopsis benchmark without relaxing its controls.

[F277](00277-subword-contrast/README.md) contrasts adjacent messages by symmetric in-batch matching.

[F270](00270-subword-binary/README.md) trains through compact root rounding and reopens from bytes.

[F274](00274-subword-protected/README.md) preserves an entire leaf codec and allocates private capacity to its parents.

[F276](00276-subword-open/README.md) compares root, predicted children, real children and unpacked text for matching different lengths.

[F281](00281-subword-matched/README.md) provides the same 64-ID passages with two different 16-ID queries.

[F283](00283-subword-bridge/README.md) compares a shared matching function trained on different views of a passage.

[F288](00288-subword-edits/README.md) tests literal sentence editing against displaced, unrelated and analogous directions.

[F279](00279-subword-depth/README.md) extends the same writer and reader to five merges with sampled shorter losses.

[F280](00280-subword-trits/README.md) compares 96-byte mixed and 103-byte ternary roots with matched training.

[F292](00292-subword-integrity/README.md) compares equal-token marker tests against first natural occurrences for every reader.

[F282](00282-subword-repair/README.md) counts corrections, headers, index costs and per-passage fallback in actual files.

[F287](00287-subword-context/README.md) tests future likelihood on reconstructed context with an exact tail and matched suffixes.

[F294](00294-subword-reopen/README.md) uses expected mistakes to select a true subtree before opening any original detail.

[F295](00295-subword-rowrepair/README.md) separates row length and direction changes on the two sides of a tied text table.

[F284](00284-subword-adapt/README.md) tests both directions of compatibility between old and updated writers and readers.

[F285](00285-subword-handoff/README.md) separates recognizing the object from identifying who gave it to whom.

[F286](00286-subword-keyrate/README.md) compares packed search keys with random projections and the same untrained centers.

[F290](00290-subword-neighbors/README.md) checks matching related animal words across 336 stories with separate detail packets.

[F297](00297-subword-roleprobe/README.md) reads directed transfers from the same frozen keys using a fitted compatibility score.

[F300](00300-subword-unfold/README.md) tests the same local role readout on actual, predicted and decoded children.

[F293](00293-subword-prefix/README.md) tests how a fixed language model uses packed past text.

[F289](00289-subword-preserve/README.md) keeps old summaries readable while learning to find a story from its synopsis.

[F301](00301-subword-retrieve/README.md) separates location, reconstruction and name errors when reopening only two older blocks.

[F303](00303-subword-samepacket/README.md) measures address and exact text from one saved packet on natural stories.

[F306](00306-subword-symbols/README.md) decomposes discrete search by literal overlap and dictionary vectors.

[F307](00307-subword-descent/README.md) tests early and late branching after merging four candidate snippets into one packet.

[F308](00308-subword-second/README.md) compares an uncertain early choice with always opening both halves and a matched lottery.

[F291](00291-subword-dictionary/README.md) compares a fixed and trained dictionary against matched scalar rounding.

[F311](00311-subword-recheck/README.md) recounts phrase reuse, slot swaps, changing answers, family variation and rare code overlaps.

[F309](00309-subword-categories/README.md) checks vocabulary, order, stem separation, unique documents and exact text overlap before scoring.

[F313](00313-subword-filtered/README.md) qualifies a wider lexical panel before F310 inference by rechecking replacements.

[F296](00296-subword-prevention/README.md) tests copying a random ID versus freezing text rows during recursive training.

[F298](00298-subword-edges/README.md) varies which edges transmit hard codes at fixed root storage.

[F302](00302-subword-roletransfer/README.md) separates improved copying of names and objects from matching transfer direction.

[F304](00304-subword-compact/README.md) uses the same 96-byte root as both search input and text source.

[F305](00305-subword-roundtrip/README.md) tests accuracy and convergence through 16 rounds of readback and rewriting.

[F317](00317-subword-borrow/README.md) tests carrying the same literal noun edit across readers after vocabulary protection.

[F299](00299-subword-adjacent/README.md) removes label and story selection from training while testing four pairs of related animal words.

[F310](00310-subword-breadth/README.md) tests eight-way word matching in unfamiliar excerpts with marker and context interventions.

[F312](00312-subword-widerate/README.md) separates geometry, literal code matches and collisions at three address sizes.

[F314](00314-subword-dose/README.md) teaches copying by replacing four or eight IDs while using the altered input as its own target.

[F315](00315-subword-countwords/README.md) counts cross-boundary word pairs on the exact training rows of F299.

[F316](00316-subword-doseroles/README.md) checks whether additional word-copy practice also improves relationship retrieval.

[F318](00318-subword-align/README.md) fits paired maps across versions excluding all twenty test nouns and scores edit and full message transfer separately.

[F320](00320-subword-tworeaders/README.md) practices reading original leaf messages while learning to merge.

[F319](00319-subword-tight/README.md) repeats F291 with a stronger continuous starting point.

[F322](00322-subword-backread/README.md) crosses old and current leaf readers on whole phrases, split by prior exposure.

[F321](00321-subword-repeat/README.md) repeats the strongest copying result with new tree rows, training order and report offsets.

[F323](00323-subword-deploy/README.md) holds the F301 search choices fixed and changes only the messages used for prediction.

[F325](00325-subword-suffix/README.md) Use make test and follow the panel preparation and qualification commands before run and verify. Preserve the original projection and likelihood batch shapes.

[F326](00326-subword-lexicon/README.md) Use make test, preflight, run and verify in the experiment directory. CPU only. Train and read the 18-byte set with the same literal intersection. The separate payload pays for reopening.

[F328](00328-subword-fresh/README.md) Use make test preflight, run and verify with the CPU environment. One panel of 768. Check the F257 and F281 exclusions including the seam. Treat pooled neighbors as descriptive.

[F331](00331-subword-neighborhood/README.md) Use make test preflight, run and verify. Replay F310 on a 3090 and F326 on CPU. Compare the 18-byte literal set with dictionary geometry and corresponding-field equality before interpreting symbols.

[F329](00329-subword-recall/README.md) Run make test, prepare, preflight, run and verify. Match the F258 and F325 settings, balance all three locations and swap suffix forecasts. Test unrelated history before using the selector.

[F330](00330-subword-referent/README.md) Run make test preflight, run and verify on CPU. Select identities using only the original four words in each group. Include a matched deletion and identical-context insertion test.

[F327](00327-subword-sibling/README.md) Use make test preflight, run and verify. Preserve the 3090 and F314 IDs for replay. Score missing neighbors, cross-word retrieval and old versus new packets separately.

[F334](00334-subword-signatures/README.md) Use make test preflight, run and verify on CPU. Choose signatures on the F313 side and score F330 natural and identical-context pairs separately.

[F336](00336-subword-beam/README.md) Run make test preflight, run and verify on CPU. Count internal scores, leaf reads, stored bytes and offline sorting. Apply the word exclusion only after routing.

[F332](00332-subword-align/README.md) Use make test preflight, run and verify. Preserve F327 Copy and Sibling as matched controls. Restrict hidden mate claims to models trained with the predictor.

[F324](00324-subword-deepcopy/README.md) Use make test preflight, run and verify. Use the 4090, F314 Eight and F279 schedule. Count complete passages per root size, including two 128s and four 64s.

[F339](00339-subword-indexscale/README.md) Use make test preflight, run and verify. Match the F331 query bytes and count every visited vector. Separate building, scoring and route storage.

[F338](00338-subword-tinyindex/README.md) Use make test preflight, run and verify on CPU. Require exact half-precision replay. Count dictionary traffic separately from stored bytes.

[F333](00333-subword-wordindex/README.md) Use make test prepare preflight, run and verify with the F257 cache. Check the causal index, the matched sizes, abstentions and categories including empty subsets.

[F344](00344-subword-direction/README.md) Use make test preflight, run and verify. Replay F332 outputs and check blank-line seams. Reverse the request with identical visible spans.

[F337](00337-subword-mentor/README.md) Match F327 and the frozen F326 score projection first. Use make test preflight, run and verify. Keep alignment to the forecast target distinct from search.

[F343](00343-subword-breadth/README.md) Run make test preflight, run and verify. Use the F324 writers. Count bytes, slots, first occurrences, all-token and entire-passage recovery.

[F341](00341-subword-forest/README.md) Use make test preflight, run and verify on CPU. Check old handles after replacement. Evaluate before the last carry at fixed comparisons and price every offline build.

[F335](00335-subword-multistep/README.md) Use make test preflight, run and verify on GPU 1. Keep the F324 continuation and count wrong-sibling similarities as well as whole passages.

[F342](00342-subword-resume/README.md) Use make test prepare preflight, run and verify. Check the transition audit and charge all reader passes. Shuffle arrival order, trial order and exchanged queries separately.

[F347](00347-subword-entry/README.md) Use make test preflight, run and verify. Rotate the same records into old and new positions. Require the whole 430-score budget and compare against the sibling gap.

[F340](00340-subword-fork/README.md) Use make test preflight, run and verify. Reproduce F332. Check the cloned projections, their gradient paths and the original first losses before comparing.

[F350](00350-subword-grouping/README.md) Use make test preflight, run and verify with three Torch threads. Build profiles from all 768 matched contexts first. Separate individual messages from the aggregated profile.

[F351](00351-subword-origin/README.md) Reproduce F350, then make test preflight, run and verify. Check isolated word rows and simple literal context vectors before assigning gains to learned embeddings.

[F348](00348-subword-gap/README.md) Use make test prepare preflight, run and verify. Reopen both Adjacent and Gap32 panels. Match queries and targets while moving only the four candidates.

[F349](00349-subword-votes/README.md) Use make test preflight, run and verify. Preserve the source GPU and projection shapes. Recheck full and approximate votes and the permuted continuations.

[F345](00345-subword-twoside/README.md) Use make test preflight, run and verify on the 3090. Retain F344’s eligibility and score paired reversals. Use the corrected recount.

[F353](00353-subword-placement/README.md) Use make test preflight, run and verify. Require the F340 controls and F350 words. Compare the message with its projection under identical substitutions.

[F352](00352-subword-storybank/README.md) Use make test preflight, run and verify. Pair the same query with and without a true parent. Select four records before pricing any of them.

[F355](00355-subword-hidden/README.md) Use make test preflight, run and verify. Reproduce F349 and check full similarity ranks and tuning from separate pilot stories.

[F346](00346-subword-fourbits/README.md) Use make test preflight, run and verify. Maintain both initialization pairs, actual FP16 and four-bit readers, and old-write diagnostics.

[F356](00356-subword-carriage/README.md) Use make test preflight, run and verify. Compare fixed matched edits and the same 32-ID half with its 64-ID parent.

[F354](00354-subword-relative/README.md) Use make test preflight, run and verify. Compare independent requests, joint assignments and query-free alternatives. Only the extra direction loss is randomized in Noise.

[F358](00358-subword-actions/README.md) Use make test prepare preflight, run and verify. Keep both new word sets and the exact exclusion checks, including historical training sources.

[F361](00361-subword-shortcut/README.md) Use make test preflight, run and verify. Check the F356 arrays and pair searches within their eight 1,024-record banks.

[F360](00360-subword-longrecall/README.md) Use make test prepare preflight, run and verify. Check both banks and the 47 excluded shards. Include the full time to price and use four reads.

[F359](00359-subword-ordering/README.md) Run make test preflight, run and verify. Feed no positions to the predictor. Retain all 24 permutations, the separate sentence panel and validation-only normalization.

[F364](00364-subword-reencode/README.md) Use make test preflight, run and verify. Compare latent, re-encoded and original child keys. Score all candidates for intact and damaged examples.

[F363](00363-subword-homographs/README.md) Use make test pool prepare preflight followed by run and verify. Compare Context and Change with unedited examples and inspect the passage browser.

[F365](00365-subword-prekeys/README.md) Use make test preflight, run and verify on the two original devices. Recheck F361 keys and F360 reads before scoring.

[F369](00369-subword-chronology/README.md) Use make test preflight, run and verify on F258’s 4090. Compare identical shuffled inputs and separate boundary scores from later costs.

[F368](00368-subword-attachments/README.md) Use make test preflight, run and verify with F363. Compare the same word counts with changed actors and swapped sentence orders.

[F371](00371-subword-longpieces/README.md) Use make test preflight, run and verify. Check shuffled orders at 32 IDs and compare original, recovered and re-encoded child links.

[F357](00357-subword-bitdepth/README.md) Use both original devices for make test preflight, run and verify. Reconstruct byte payloads and compare each training and read precision.

[F372](00372-subword-binding/README.md) Run make test preflight audit. Reproduce the failed child reads and stop. There is no fitted model.

[F362](00362-subword-separate/README.md) Use make test preflight, run and verify. Compare the six fitted states including the reproduced F354 Split. Keep both orders and old reads separate.

[F370](00370-subword-offset/README.md) Use make test, prepare the disjoint source windows and preflight, run and verify. Inspect full scores, beam losses, refused true hits and future loss separately.

[F375](00375-subword-actors/README.md) Use make test preflight, run and verify. Carry the exact F372 errors into the intact-name test and compare with its sensitivity check.

[F377](00377-subword-handoff/README.md) Run make test preflight, run and verify. Cross mention placement and relational direction and score both orientations of each event.

[F376](00376-subword-width/README.md) Run make test, prepare, preflight, run and verify. Separate source presence, shortlist, accepted insertions and continuation cost.

[F367](00367-subword-shortbits/README.md) Use make test preflight, run and verify. Compare actual byte reads on both matched and historical model families.

[F378](00378-subword-seller/README.md) Use make test preflight, run and verify. Hold out symbols and constructions separately, compare both inverse directions and control the preposition.

[F374](00374-subword-usefulbits/README.md) Use make test preflight, run and verify. Check individual edit pairs and story prediction on the same actual byte streams.

[F380](00380-subword-accept/README.md) Use make test preflight, run and verify. Match F376 choices, fit on F360 and check true, false and missing-source insertions separately.

[F366](00366-subword-distance/README.md) Run make test preflight, run and verify. Check four distances, sentence openings, and the overlap of the restricted training draws.

[F382](00382-subword-alias/README.md) Run make test preflight, run and verify. Check reassignment and compare per-axis scores and conditional word intervals before interpreting a two-key lookup.

[F379](00379-subword-arrange/README.md) Run make test preflight, run and verify. Keep the writer fixed. Compare story stage, pair terms, keys from another story and randomly assigned orders.

[F383](00383-subword-finalists/README.md) Use make test preflight, run and verify. Reproduce F380 controls and compare equal queries with calibrated acceptance, varying only the number priced.

[F385](00385-subword-fusion/README.md) Use make test preflight, run and verify. Compare mixture and switch to the stronger base, keeping hierarchy shape and branch computation fixed for shuffled placement.

[F384](00384-subword-switchboard/README.md) Use make test preflight, run and verify. Recreate F379 forecasts, calibrate only on F348 pilot stories and hold all thresholds fixed.

[F386](00386-subword-confirm/README.md) Run make test, prepare, preflight, run and verify. Check source exclusions, exact replay of fixed acceptance policies and both missing and supported trials.

[F381](00381-subword-traverse/README.md) Run make test preflight and check setup. Replay the router, audit the branch scores and count exact replies separately from location.

[F391](00391-subword-hedge/README.md) From F383 and F386 replay the two views before each answer. Check the sequence likelihood identity, previous hard choices and cost including both views.

[F388](00388-subword-transferread/README.md) Freeze three matched writers. Teach the same new readers, one without and one with distance labels, then replay and recount both panels.

[F392](00392-subword-donor/README.md) Use GPU 1, make test preflight, run and verify. Match original probabilities and replace only the selected text. Check all posterior likelihoods on CPU.

[F387](00387-subword-sidecue/README.md) Use make test preflight, replay the original sparse address check, then compare corrected reads at chosen and supplied addresses.

[F373](00373-subword-scales/README.md) Use the F354 checkpoint and the four-piece shuffles from F359 and F371. Check all assignment paths and replay early and fresh reads on identical text.

[F390](00390-subword-reassemble/README.md) Recompute all directed joins, including 1,680 possible parent transitions per story. Verify all 40,320 permutations and the displaced-parent control.

[F389](00389-subword-streambank/README.md) Rebuild the three isolated rotations after each write wave, verify hidden timing and check paired benefits for every gap.

[F393](00393-subword-repairloss/README.md) Match the F387 original update, verify isolation of the two targets and recount the stopped and final checkpoints separately.

[F399](00399-subword-ordercost/README.md) Compare a frozen reader on thirteen arrangements of exact text. Match the inferred last fragment and shuffle the other seven separately.

[F395](00395-subword-streammix/README.md) Reuse every F389 winner. Mix two predictions with the F392 rule. Test when a useful record is present or missing, alongside literal retrieval.

[F397](00397-subword-unitread/README.md) Decode matched raw, stretched and normalized messages through the same reader with frozen outputs from F393.

[F394](00394-subword-gaptransfer/README.md) Train matched order readers on Near, Blend and Far messages. Replay the original Split reader and compare continuous and interrupted passages.

[F400](00400-subword-backtrack/README.md) Change one earlier name while holding addresses fixed. Compare temporal neighbors, unrelated filler, reversed neighbors and two live index builds.

[F401](00401-subword-weightupdate/README.md) Separate mixing from updating with identical likelihoods, starting weights and reader costs. Compare declining, accepting and always averaging.

[F396](00396-subword-stableforecast/README.md) Compare ordinary two-level prediction, adding a second read with the original frozen writer on current text, and freezing the entire tree.

[F402](00402-subword-pinned/README.md) Fix the latest piece. Compare all 5,040 orders, walking backward and picking one predecessor with a frozen language model.

[F398](00398-subword-twinroots/README.md) Store two shallower roots at the same 192 bytes. Score one path per query against one deeper root, oracle addresses, shuffled training and literal prefixes.

[F404](00404-subword-protected/README.md) Keep 160 recent IDs. Choose one older record from the preceding bank and read it together with its predecessor. Check the same distant name edits.

[F407](00407-subword-fallback/README.md) Replay the same old memories and choices against two lengths of protected recent text. Test both fixed addresses and independent routes.

[F406](00406-subword-keydrift/README.md) Freeze the post-update writers. Pass the same quotes to the stored and current index and rebuild a third index using only the original roots.

[F405](00405-subword-bankread/README.md) Widen the bank to 8,192 stories. Compare trained and damaged search keys, exact words and a supplied address. Recount ties and duplicate quotes.

[F408](00408-subword-payload/README.md) Keep both search addresses fixed. Read and reprice the two candidates using 96-byte roots or 54 literal IDs. Check selection separately from payload damage.

[F409](00409-subword-keymap/README.md) Encode current text with two frozen writers and fit a ridge map for new queries. Compare damaged pairs, rotation, updating stored means and reindexing.

[F410](00410-subword-rerank/README.md) Keep the initial bank scan fixed. Add a score from a candidate’s best child. Open the chosen path and compare with shuffled and child-only scoring.

[F413](00413-subword-freshnames/README.md) Rebuild a disjoint open panel and bank. Freeze the search rule and repeat the protected fallback comparison with paired edits.

[F412](00412-subword-packetbeam/README.md) Replace a full key scan with a balanced grouped or chronological beam. Compare 65,536 routes with child scoring and one decoded answer.

[F403](00403-subword-generations/README.md) Continue forecast training with an extra read of each current example, using a frozen writer from either the original or most recent generation.

[F414](00414-subword-indexbits/README.md) Round and pack both levels of the grouped index. Keep queries and stored text exact, then price two competing views on identical stories.

[F411](00411-subword-pairpractice/README.md) Keep one practice root per current input. Use the original writer for one half of a random batch and the latest writer for the other.

[F417](00417-subword-vintages/README.md) Swap the dates of even and odd records so each passage appears in both formats. Compare age bias, retrieval and exact reads on identical mixed banks.

[F415](00415-recsa-pool/README.md) Use per-layer trees, candidate-local rotation and one partition softmax. Check exact cue access before crediting a selector for answering correctly.

[F419](00419-subword-datecal/README.md) Center or standardize scores at each date for each query. Check eligibility by taking the best raw match on the correct date, and use scrambled date labels as a control.

[F416](00416-subword-twotrees/README.md) Use the frozen F389 FIFO schedule and F395 Soft mixture. Charge duplicate visits and both indexes. Keep the two priced records and reader work fixed.

[F422](00422-subword-openquota/README.md) Keep a fixed budget of candidate reads across dates. Simulate current keys from readouts and directly match literal quotes. Count how often targets enter the shortlist.

[F418](00418-subword-bridge/README.md) Freeze the tree and the listener. Adapt two positions, exchange whole messages with identical final IDs and separate repeated tokens from new ones.

[F421](00421-subword-timeread/README.md) Compare direct retrieval of a cue and retrieval of a later passage from its story. Replay each chosen path with actual or unrelated predecessors and score both spellings.

[F420](00420-recsa-adapt/README.md) Backpropagate through mean values and frozen key poolers after selection. Compare on the same ordered text and check training cost separately from score counts.

[F423](00423-recsa-kernel/README.md) Fuse recursive selection per query and head. Check tie handling, prefix coverage and changed decisions. Include construction and rotations in the time.

[F424](00424-subword-anchor/README.md) Cross the embedding tables for a mean and one exact subword. Match scale on training examples. Check joint adaptation against feeding the literal directly.

[F425](00425-subword-indirect/README.md) Use disjoint continuations of stored passages. Check coverage, visible-query pricing and actual next-word costs against a lexical index, a supplied address and recent text alone.

[F426](00426-subword-indexbatch/README.md) Batch independent groups at each depth. Compare every placement, finalist and probability, then rotate the order of timed builds with all transfers and encoding included.

[F427](00427-recsa-local/README.md) Change priority within a fixed search budget. Include an early-branch control, compare exposure to actual use and report losses by position within a group.

[F429](00429-recsa-scale/README.md) Time all hidden states with the same input and fixed GPU. Pin the shorter anchor and independently read sampled long paths before measuring speed.

[F428](00428-subword-peer/README.md) Freeze two separately initialized language models. Cross the mean of 15 subwords and retain the recipient’s final literal. Score before and after learning the interface.

[F430](00430-subword-trust/README.md) Check eight slots against a lexical index and shifted suggestions. Calibrate the gap between the two lowest observed costs on independent missing examples. Charge wrong acceptances on paired missing queries.

[F431](00431-recsa-distance/README.md) Match filler across placements and edits. Keep local evidence near the query or insert the same distractors after the evidence. Measure exact access and strict paired wins separately.

[F433](00433-recsa-backward/README.md) Retain selected addresses and recompute mixture weights during differentiation. Compare against autograd on the exact same paths and repeat matched training.

[F436](00436-subword-backoff/README.md) Compare stricter refusal, a fixed blend and updating both predictions after each revealed answer. Count individual harm and worst losses in addition to average savings and reader work.

[F432](00432-subword-neighbor/README.md) Keep the same 128 subwords available for reading. Allocate the last 96 scores to checking predecessors and compare to covering more anchors and to shuffled predecessor keys.

[F434](00434-subword-lexmap/README.md) Fit a map using only subword embeddings. Apply it to a stored FP16 mean and test two unchanged readers on word identity and story continuation.

[F437](00437-subword-backtest/README.md) Freeze all thresholds. Transfer to previously unscored stories with the same bank size and a quarter short distractors. Check frequency and size of missing harms.

[F438](00438-recsa-force/README.md) Open a known group at the answer position only and keep the attention weights untouched. Force a nearby group in the same parent as a region control.

[F439](00439-subword-timefold/README.md) Add both unit keys in FP64, store their sum in FP16 and keep its magnitude for the final dot product. Test changes to ranking separately from rebuilding the hierarchy.

[F441](00441-recsa-locate/README.md) Train a locator from masked repetitions and open one group in the ordinary tree. Count both the hits that help and the intact stories hurt by unrelated retrieval.

[F444](00444-recsa-index/README.md) Use a separate content tree for addresses and retain chronological attention for reading. Count construction, scored keys, exact retrieval and strict wins separately.

[F445](00445-recsa-reread/README.md) Compare reading a selected phrase in short context against giving it a forced route. Include the retrieved word alone, a wrong passage and unchanged recent context.

[F443](00443-subword-repfold/README.md) Replicate on separate story documents using exactly the same observed and future words at different gaps. Check both GPU transfer and partial batch consistency.

[F435](00435-recsa-length/README.md) Keep training targets fixed and vary only context resets. Test long intact text separately from a break between relevant facts.

[F440](00440-subword-courier/README.md) Train a writer with a separate language model. Freeze it and teach an independent listener to predict continuations and reconstruct ordered source IDs.

[F448](00448-recsa-accept/README.md) Measure the likelihood of a shared observed suffix under two candidate contexts, and check the result against a fixed probability blend.

[F447](00447-subword-padfold/README.md) Keep every story and pad both banks to the same full query batch shape. Reorder the queries and vary duplicate rows to verify equal forecasts and zero duplicate weight.

[F450](00450-recsa-near/README.md) Compare best recent and remote contexts in the same retrieval space. Use one for a hard choice or blend their probability distributions. Compare fixed and displaced decisions.

[F449](00449-subword-chain/README.md) Concatenate independent two-position messages, break only older summaries while preserving every literal, and isolate rare repeats available only in the first two blocks.

[F452](00452-recsa-unseen/README.md) Change story, filler and cut position while retaining every earlier threshold. Displace the soft weights by panel to isolate personalized selection.

[F451](00451-subword-runs/README.md) Use immutable append IDs and one global beam across sorted blocks. Charge burst work, all merge levels and raw tails. Check source coverage by arrival age.

[F456](00456-recsa-append/README.md) Build a KV cache with one-time carries. Compare streaming against full evaluation at matched prefixes and poison future cells.

[F455](00455-subword-runfair/README.md) Separate the effect of recent slot allocation from content grouping. Compare completed and incomplete pages and keep a missing-source guard at matched scores.

[F459](00459-recsa-ordinary/README.md) Run retrieval outside known questions. Score name-like and other targets separately and preserve all probability outside the eligible set.

[F453](00453-subword-rehearse/README.md) Practice different numbers of messages with the same operations and targets. Test the original task as well as extension, including literal suffixes.

[F446](00446-recsa-resume/README.md) Move filler within paired training stories while holding the word, position and training schedule fixed. Compare autonomous openings and ordinary language cost.

[F458](00458-recsa-latency/README.md) Time 64 individual cache appends including carries and logits. Separate fixed CUDA graph replay, ordinary dispatch and initial prompt processing.

[F462](00462-recsa-limit/README.md) Limit the blend weight to one minus two to the negative allowed loss in bits. Check exact vocabulary rank and unconditional loss separately from two-way wins.

[F463](00463-subword-envelope/README.md) Pack 28 learned signs and 14 literal IDs into 28 bytes. Feed the actual serialized fields to the independent model and compare direct literals, keywords, displacement and variable-length suffixes.

[F460](00460-subword-pageclose/README.md) Hold questions and arrival time fixed across partial and complete page layouts. Track the same records through later closures and measure displaced earlier sources.

[F464](00464-recsa-compact/README.md) Compare rounding on each cache insertion to F456. Count KV bytes, loss changes, top IDs and all 16 paths per token.

[F466](00466-subword-keypairs/README.md) Freeze F463 and pair independent stories that select identical Rare IDs in order. Swap only the 28 learned bits and score absent targets separately.

[F465](00465-recsa-permit/README.md) Fit a correction gate to the two forecast distributions on 12,288 histories. Test ordinary words and full-vocabulary recall. Rotate gate outputs as a control.

[F442](00442-subword-lifespan/README.md) Follow six writing dates across three more updates. Compare one or two practice formats against rotating all earlier writers through two slots.

[F467](00467-subword-depthbudget/README.md) Match total comparisons across depths and track where true paths die. Count exact top-two records lost and lower-ranked ones promoted by pruning.

[F468](00468-recsa-rolling/README.md) Bucket by carry depth. Keep the current position and token on device. Feed sampled tokens back and test exact outputs and cache writes under fixed precision.

[F470](00470-recsa-strength/README.md) Add the best local and remote cosine scores to the calibrated gate. Compare log loss against predicting interruption explicitly at the same training prior.

[F457](00457-subword-reindex/README.md) Hold passages and readers fixed over six writing dates. Compare mixed and same-date coverage, exact access, missing sources and subword prediction.

[F471](00471-subword-tags/README.md) Check how much stable lexical addressing needs on six writing dates. Compare budgets, fixed weights, random tags and rebuilding from changed readouts.

[F472](00472-subword-lexvote/README.md) Keep the first learned finalist. Use distinct subwords and ordered pairs to choose a complementary second one. Shift scores among the same candidates as a control and count lexical work.

[F475](00475-recsa-nominate/README.md) Offer one canonical word versus the retrieved conditional distribution. Test nomination evidence separately and keep the weight below .9.

[F469](00469-subword-bitmerge/README.md) Serialize every tree edge before combining. Compare training on real, duplicate and unrelated children at equal steps. Test the identical merge one level deeper.

[F454](00454-recsa-varied/README.md) Pair each story with both possible layouts across complementary schedules. Count correct branch openings separately from successful answers.

[F474](00474-subword-keychain/README.md) Compare chained and direct alignment on paired fragments without rebuilding. Check indirect retrieval within dates as well as between them.

[F479](00479-subword-budgetpost/README.md) Separate correct passages skipped by the posting budget from those outranked by distractors. Charge the subsequent tag reads.

[F476](00476-subword-tagtest/README.md) Test fixed eight-ID and sixteen-ID addresses on fresh stories. Hold model versions fixed and count high-confidence mistakes separately.

[F477](00477-subword-edgewidth/README.md) Compare width and precision at fixed hard delivery, with recency and mismatched practice in every architecture. Measure damage from dropping magnitudes after training.

[F483](00483-subword-silence/README.md) Calibrate on the largest wrong lead across writing schedules on disjoint questions. Compare no retrieval against a small probability and equal-cost displaced permissions.

[F481](00481-subword-pairpost/README.md) Test how many true hits share only one tag before replacing singles with pair lists. Count dictionary reads, address space and net promotions separately.

[F482](00482-subword-keymetric/README.md) Compare original, current and aligned queries, full refresh and a perfect reader on the same original passages. Separate weak ranking from incompatible scores across dates.

[F484](00484-subword-edgepack/README.md) Freeze the trained tree. Round each 28-value child to four bits per coordinate and preserve exact bytes. Compare both full and similarly rounded controls.

[F478](00478-subword-lexbank/README.md) Test both orders of literal and learned search. Compare final prediction and the displaced correct answers alongside case counts, memory and lookup work.

[F488](00488-subword-pairread/README.md) Price all eight passages on visible IDs. Compare access with selection and permission separately. Report small negative effects as well as their size and long-tail gains.

[F461](00461-recsa-address/README.md) Add an auxiliary address objective to one head at the three branch resolutions. Remove every hint before evaluation.

[F486](00486-subword-delayread/README.md) Vary the interruption on the same stories. Force the right candidate onto the list and supply its address separately to distinguish ranking, choice and permission to use it.

[F473](00473-recsa-sampled/README.md) Compare samples under shared draws, verify cache contents against eager decoding, and time prefill, preparation and steady decoding separately.

[F487](00487-subword-edgelevel/README.md) Round nonterminal parent outputs to the same 14-byte format as leaves. Share parent weights. Test against a one-step four-leaf reader, latest, broken and prior shallow skills.

[F490](00490-subword-lateaccess/README.md) Price rejected candidates in shadow on the first eight outcomes. Keep those issued prices unchanged. Charge 103 positions even on final refusals and rotate late grants to match work. Measure the number and severity of errors.

[F489](00489-recsa-relay/README.md) Ask a trained routing head to send one earlier location to a separate reader. Keep both models frozen and test a shifted address and a differently trained sender.

[F493](00493-subword-visible/README.md) Check a winning passage against the no-passage forecast on visible IDs before issuing future predictions. Pair it with the same count of grants by original lead and a rotated control. Check calibration as the bank grows.

[F491](00491-subword-edgemix/README.md) Mix two and four leaves while scoring one forecast per case. Compare shared short forecasts to dedicated short practice and any unseen bracket to both short references.

[F496](00496-subword-replay/README.md) Capture rotated queries, keys, values and outputs. Replay candidate rules on CPU and then run each rule in all layers with unchanged weights. Separate reference fidelity from real prediction cost.

[F494](00494-recsa-delegate/README.md) Check a second reader on different stories and ordinary text. Separate strict preference, first place and loss on names.

[F495](00495-recsa-storytime/README.md) Move the name on the same long story and qualify a shorter complete story. Check whether separators in a prompt mark document boundaries in training.

[F500](00500-recsa-linebreak/README.md) Retokenize and verify the exact edit. Distinguish a directional log-odds shift from changing both answers.

[F480](00480-recsa-layerwise/README.md) Separate exact local layers from global search. Count evidence outside the local chain before setting a reach criterion.

[F497](00497-subword-edgefill/README.md) Test repeated leaves at constant merger cost. Compare each passage separately, a dedicated short model and replacing the full set of repeated references.

[F498](00498-subword-fidelity/README.md) Rank by offline head output error to check imitation. For actual next-word quality, run the substitutions in all layers and measure actual validation loss. Track first-choice corrections and regressions separately.

[F492](00492-recsa-tail/README.md) Score identical suffixes at every length, including short resets. Replace earlier content at the same shape to detect remote influence.

[F503](00503-recsa-position/README.md) Use short resets and frequency changes as controls before interpreting dense failures after extending the input.

[F499](00499-recsa-swap/README.md) Rotate keys at the original positions before averaging. Count the represented words in the final mixture and test the interaction with position handling. Count exact overlaps.

[F502](00502-subword-namecheck/README.md) Track which individual decisions survive edits, split by whether attention can reach the clue directly, and check that the original reader succeeds before attributing any distant failures to compression.

[F505](00505-recsa-frontier/README.md) Partition the old history in descending powers of two. Keep 16 summaries per scale. Control prior mass independently of the angle of old keys.

[F501](00501-subword-edgepractice/README.md) Hold the four-leaf rows fixed. Replace half the shallow practice with one chronological three-leaf grouping and test the opposite grouping separately.

[F485](00485-recsa-onehead/README.md) Isolate one head by masking all gradient rows outside its query and key maps. Audit both optimizer moments and test the choices after training.

[F504](00504-recsa-nearest/README.md) Compare a reservation with the same number of openings chosen by score. Record valid and padded work as well as the intersection of retained answers.

[F506](00506-recsa-aging/README.md) Hold virtual positions and stored averages fixed. Compare counting original tokens with giving each occupied scale one block of total weight.

[F509](00509-recsa-donor/README.md) Exchange only old summary banks across two histories. Keep age, counts and the local stream. Resample both directions of each donor pair together.

[F508](00508-recsa-width/README.md) Keep the budget fixed and force the newest openings. Check retention beyond their direct reach and the longest tested dependency.

[F507](00507-subword-edgecount/README.md) Supply each child size as a centered scalar. Compare with identical practice without the projection and test reversed or erased sizes at fixed weights.

[F510](00510-recsa-reopen/README.md) Test the location and apparent distance of retrieved keys separately, holding prior weight fixed.

[F511](00511-recsa-fixedage/README.md) Separate a fixed virtual age from the real age of retrieved keys. Check the same retained wins on different stories.

[F512](00512-recsa-relocate/README.md) Pair the locator with the actual reader. Count address hits, solved hits, first choices and retained intact decisions separately. Compare the very same proposal at real and virtual positions.

[F514](00514-recsa-confirmage/README.md) When a reader can use nearby names, test reassigning rotary positions to retrieved keys at a constant short distance. Keep a displaced source at the same virtual slots.

[F515](00515-recsa-closer/README.md) Test apparent age on the exact same addresses, then count the original intact wins lost. Compare the selected groups with a full locator scan and a shuffled tree.

[F513](00513-recsa-exchange/README.md) Exchange only addresses across independent inputs. Keep the reader’s own query, keys, values and softmax. Resample whole donor pairs.

[F516](00516-recsa-transferage/README.md) Change only the rotary positions of the selected group. Report how many clues the search reached, wins among those and losses on intact stories.

[F517](00517-recsa-permission/README.md) Compare always reading, choosing one view and combining two at fixed locations. Rotate the choices to test how well confidence matches each query.

[F518](00518-recsa-stratify/README.md) Move each story’s intact and interrupted decisions together within source and distance strata. Check the exact expectation as well as permutations.

[F520](00520-recsa-mining/README.md) Compare matched mined and random negatives on long interrupted contexts even when short in-batch validation favors random sampling.

[F521](00521-recsa-trigger/README.md) Check full-vocabulary first choices for both edits even when two-name preferences survive mixing. Separate wrong switches from missed calls.

[F519](00519-recsa-diversity/README.md) Match actual node scores, count reachable and nominated correct groups separately, then evaluate the one proposal a reader can choose.

[F522](00522-recsa-rerank/README.md) Hold the first locator scores fixed while replacing only the extra reader’s question. Count every shortlist without the right group as a miss.

[F524](00524-recsa-utility/README.md) Compare training on future prediction likelihood with training on the correct address. Keep both candidates and Recent available, and set the initial weights before revealing any targets.

[F525](00525-recsa-call/README.md) Calibrate outside the report stream, record both first choices and check whether a gate detects only that a name is likely.

[F526](00526-recsa-keyprior/README.md) Compute an earlier-passage score once, then compare corrected choices with the score alone, displaced scores and simple introduction features.

[F523](00523-recsa-minedread/README.md) Count newly solved and newly lost addresses separately. Rerun the actual reader on intact and interrupted pairs. Track the same strict and full-vocabulary wins.

[F527](00527-recsa-assignment/README.md) Hold the memory ranking fixed and exchange the weight given to older text between paired questions. Compare with optimized constant weights and test a smaller linear rule.

[F530](00530-recsa-decoy/README.md) Change the spelling at a remote copy while keeping the true clue intact. Test whether nearby evidence protects the same correct answers at matched read counts.

[F528](00528-recsa-openings/README.md) Match early and late introductions by name pair, source, gap band and placement. Test actual predictions and use a separate bank of plausible true sources as a diagnostic.

[F529](00529-recsa-branch/README.md) Keep every leaf fixed and supervise which parent contains the source at each tree level. Exchange sibling messages to test their role.

[F533](00533-recsa-branchread/README.md) Test learned summaries on matched introduction positions and carry the actual read through both edits. Distinguish reach, selection and use.

[F532](00532-recsa-follow/README.md) Spend half on a content tree and use the remaining scores for event-word postings or neighbors. Compare with direct and displaced lookups.

[F531](00531-recsa-stream/README.md) Time retrieval, pricing and the actual selected forecasts together. Require matching original costs before calling shared prefix evaluation exact. Track approximate timing and changed choices separately.

[F536](00536-recsa-reciprocal/README.md) Make the same eight passages serve eight questions with different answers. Compare random and similar groups and displace only the additional question input.

[F538](00538-recsa-chain/README.md) Compare preserving chronological links with using the best event to guide another search, then intervene on its identity.

[F537](00537-recsa-selective/README.md) Separate declining lookup from declining expensive checks after retrieval. Compare learned benefit with predicting a source hit, an exact call-count expectation and an alternative search method.

[F534](00534-recsa-words/README.md) Keep the known target time, hidden word and search views separate. Test the unchanged reader with a supplied earlier word, a wrong location, a learned choice and a missing source.

[F541](00541-recsa-floor/README.md) From baseline A and retrieval R choose max(tA, cR) per ID and solve for one normalizing c. With t = 2^(−b), extra log loss on any ID at this history is at most b.

[F539](00539-recsa-visible/README.md) Score already visible words causally after each candidate. Check masked spellings, exchange only the new question input and compare to the untouched ranking separately.

[F540](00540-recsa-canopy/README.md) Fit matching local and recursive summary functions, then compare reach, ranking, full-scan agreement and narrower search.

[F542](00542-recsa-calibration/README.md) Measure shifts in score thresholds and which queries earn calls separately. Compare search on matched questions and preserve complete histories in uncertainty estimates.

[F544](00544-recsa-pointer/README.md) Mix Recent with attention over two old records. Compare uniform copy and wrong pairs, charge the projections, and split results by whether the word is available.

[F545](00545-recsa-interaction/README.md) Check how often inserted true examples have the lowest similarity before fitting. Compare against cosine with identical candidates and literal proposals.

[F546](00546-recsa-sharedprice/README.md) Reuse forecast states to check visible likelihoods. Audit future invariance, count vocabulary projections, preserve separate timing of lookup and downstream scoring, and compare with a copy head.

[F535](00535-recsa-naturalguard/README.md) Test whether refusing retrieval helps by selecting the right calls or simply by reading less. Compare uniform thinning within each window and measure harm where no matching name exists.

[F548](00548-recsa-admitted/README.md) Train the final comparator on questions whose source really survived retrieval. Audit how often inserted answers are the worst matches. Hold candidate lists, first-stage retrieval and update counts fixed.

[F547](00547-recsa-unitkey/README.md) Normalize the sum after combining adjacent keys. Compare original lengths and displaced lengths at identical tree visits, then test the frozen reader.

[F549](00549-recsa-repeatread/README.md) Replicate each reader with its original controls and thresholds. Distinguish a helpful copy head from one that preserves the required share of full forecasts.

[F543](00543-recsa-continuous/README.md) Score all IDs of a continuous block. Share an old bank and unmodified causal history, recompute only the current question states, and compare with separate interventions for every offset.

[F553](00553-recsa-streamrank/README.md) Freeze the comparator and reader. On identical lists compare continuation prices with and without a source. Separate gains from newly recovered passages from changes when the source stayed out.

[F551](00551-recsa-finalists/README.md) Compare the words actually predicted by reranked passages with the frozen readers. Separate gains on newly available records from score changes on the same ones.

[F554](00554-recsa-reconnect/README.md) Compare retrieval with a strong short-context baseline. Use separate odds for how far back to look locally and whether to open an older passage.

[F556](00556-recsa-nested/README.md) Protect a capable short-context baseline separately. Reset local evidence when the chosen address changes while carrying trust in the policy.

[F550](00550-recsa-fastpost/README.md) Keep the search rule fixed, verify even the losing candidates and time through the final forecast. Check the cost of refreshing frequency weights on updates.

[F558](00558-recsa-protected/README.md) Try one neighborhood with low prior mass behind a mixture of long and short local histories. Reset trust in the individual passage while carrying the policy odds.

[F555](00555-recsa-blendlist/README.md) Alternate distinct candidates from separately capped tree and lexical searches. Audit overlap, both single searches and a rotated second list. Charge lexical record scans before reranking.

[F552](00552-recsa-grid/README.md) Separate regular position choice, removing masks, and a fixed count across banks. Count both passage overlap and the exact earlier words still reachable.

[F560](00560-recsa-vote/README.md) Preserve the strongest ranked hit as a control when using nearby votes. Check total reads touching a source and the number of different stories reached.

[F557](00557-recsa-liverank/README.md) Gather the 16 finalists before computing their features. Compare live Found ranking over these tiny batches with cosine, including all transfers and forecasts.

[F563](00563-recsa-lookback/README.md) Use observed words to decide whether a longer local context is already useful. Charge for scoring that evidence even if no memory is consulted.

[F562](00562-recsa-livepost/README.md) Compute fresh inverse frequencies on the current query instead of refreshing the table at every insert. Verify full rankings on changing prefixes. Reserve scratch for each reader or serialize access.

[F564](00564-recsa-phase/README.md) Randomize the offset of real resumptions against the fixed clock. Evaluate the same ending and report how long it takes to open a useful neighborhood again.

[F559](00559-recsa-span/README.md) Hold the address, temporal shift and overall prior fixed. Compare exact, pooled and sampled readings of the same span and subtract improvement after source removal.

[F561](00561-recsa-doublebank/README.md) Test identical questions with oldest and newest addresses at each posting cap. Keep the tree and physical IDs fixed. Separate each arrival cohort before pooling.

[F567](00567-recsa-tape/README.md) Keep a natural uninterrupted stream and a displaced earlier passage. Measure bits per byte as well as subword and retain true transition costs.

[F569](00569-recsa-echo/README.md) Keep the last matches of an exact pair, extend the match and vote on the observed successor. Maintain causal copy-weight odds including zero for each match length.

[F570](00570-recsa-backoff/README.md) Add frequency and previous-token controls before inferring meaning from a phrase cache. Separate formatting and word fragments for evaluation only.

[F565](00565-recsa-mixcost/README.md) Use a single query encoding for both traversals. Keep identical finalist budgets, include reranking and compare choices, bytes and completions at the measured costs.

[F572](00572-recsa-vspans/README.md) Use identical continuation votes with and without passage retrieval. Remove the source and keep targets, clock and voting rule identical.

[F573](00573-recsa-selectread/README.md) Count padded batches, compare always first and always both, and hold calls fixed within each group for the random assignment. Rank confidence need not price the value of a second read.

[F574](00574-recsa-warrant/README.md) Keep a strong recent reader with short continuation votes and give a small initial prior to a more flexible reader. Compare to the same flexible reader without passages.

[F568](00568-recsa-headcache/README.md) Select exact key and value pairs during indexing. Compare with swapped local offsets at the same storage and evaluate both intact cost and the contribution of the source.

[F566](00566-recsa-spread/README.md) Count three stages separately. A clue can match the source, its capped list can omit that source, and later scoring can discard it. Match actual posting visits before comparing coverage.

[F571](00571-recsa-pairclue/README.md) Spend part of a fixed visit budget on pairs of rare words and preserve visits for other lexical clues. Include dictionary traffic and storage in the cost.

[F575](00575-recsa-defer/README.md) Require cumulative local evidence against 512 recent IDs before a costly read. Update only on issued forecasts and keep unedited call and value controls.

[F576](00576-recsa-secondvalue/README.md) Train on paired First and Both forecasts from disjoint prompts. Hold exactly 32 second calls per 64 concurrent prompts. Compare ranking inputs alone, visible fit and source identity.

[F580](00580-recsa-firstprior/README.md) With likelihood updates compare the complete continuation under Recent R and one older view O. The mixture minus Recent is p times (O minus R). Changing a positive p alone cannot reverse its sign.

[F578](00578-recsa-pairstop/README.md) Probe query pairs by decreasing rarity weight through the last tied weight. Stop once their total length covers the visit quota. Count row offsets and duplicate tag comparisons.

[F579](00579-recsa-permute/README.md) Transpose two earlier blocks at arbitrary subword boundaries. Evaluate from the first token, count contacts and report costs by time since the return.

[F581](00581-recsa-alarm/README.md) Check for a suffix of the preceding block where a short local context explains observed IDs better. Verify causality, the first block and false alarms separately.

[F582](00582-recsa-changeprice/README.md) Keep Four and calibrate an exception on a separate earlier segment. Compare maximum surprise against a learned alarm at equal calibration spending and score from the first token back.

[F577](00577-recsa-damped/README.md) Test a fixed contribution against equally weighted shifted offsets and the original full opening on different documents. Keep original lookup device and launch shape when small numerical changes can redirect search.

[F583](00583-recsa-paircost/README.md) Time live tag extraction, full lexical rescoring, interleaving, contender encoding and both reads. Charge time relative to a no-memory prediction.

[F586](00586-recsa-period/README.md) Use full stops on both histories to test whether a local surprise alarm depends on broken words. Include the sum as well as the maximum over recent costs.

[F584](00584-recsa-transfergate/README.md) Freeze the weights and threshold, shift to a second shard, score the first token back and subtract the gain with the source removed. Report the budget separately by workload.

[F585](00585-recsa-changeclock/README.md) Pack admitted remote calls before encoding and search. Time the common local forecasts, votes, padding and alarm. Separate existing-index throughput from building each new index.

[F587](00587-recsa-bucket/README.md) Accumulate credit from permissions across jobs. Test bursts, prefix limits and average demand at different interruption rates on the same evidence.

[F588](00588-recsa-wholejoin/README.md) Check what survived in local history. Moving an interior passage away can leave the introduction right before the target, changing the reader’s task.

[F589](00589-recsa-topicjoin/README.md) Preserve both a missing passage within a familiar story and a real return after another story. Compare absolute prediction cost alongside the benefit attributable to retrieval.

[F590](00590-memory-reader/README.md) Reverse either assignment, ask about both objects and split by clause order. Direct English got only 1/62 complete scenes in opposite order.

[F591](00591-memory-bridge/README.md) Audit each record through a one-hop question. The original decoder recovered all 492 records, yet the joint adapter scored only 504/1,024 against 961 for English.

[F592](00592-memory-ground/README.md) Separate usable content from similarity. Both original and mapped vectors failed every reordered cosine comparison.

[F593](00593-memory-transfer/README.md) Check both directions, then separately rephrase each source. Comparing both alignments solved all 246 pure reordering pairs after lexical mapping.

[F594](00594-memory-objective/README.md) Keep substitution, order and reverse questions separate. Supervised lexical slots passed every paired lookup but only 24/128 reverse scenes.

[F595](00595-memory-reuse/README.md) Match reasoning calls. Two owner queries on original English solved 273 groups. The gain over compressed inputs was uncertain.

[F596](00596-memory-covariance/README.md) A counting rule also solved 87/128 original scenes. The mean pairing gain missed 10 points in both primary tests.

[F597](00597-memory-index/README.md) A rule using the two changing words in each clause found every requested version. The consistent 96-bit projections found 86.84% and 51.51%.

[F598](00598-memory-recall/README.md) Charge missed retrievals even if the answer is right. Literal clause keys found all records in both streams.

[F599](00599-memory-repair/README.md) Changing the address after reading the first record beat the most recent relevant record, even with all misses charged. Check each internal choice.

[F600](00600-memory-width/README.md) Trace both choices. Greedy vector matching without fitting the six coefficients gave 17,408/17,408 in a follow-up. F596 had already learned the slots.

[F601](00601-memory-insufficient/README.md) Count competing links locally. Always include a plain mean when the correct relation can be found by word overlap.

[F602](00602-memory-transfer-roles/README.md) Use paired role reversals with identical word bags. A frozen writer can record ordered roles for later questions. A template rule solved all 128.

[F603](00603-memory-transfer-history/README.md) Swap the original owners while keeping the ending fixed. Follow the predicted name to the updated visit and verify every stamp. The activity, event schema and question program were supplied.

[F604](00604-memory-reader-choices/README.md) Measure stopping and interpretation separately. Qwen finished on the box color alone on 1,390 valid questions. The supplied evidence produced only 22/512 correct intermediate owners. Unknown was always right with no memory on adverse questions.

[F605](00605-memory-role-display/README.md) Reverse the lines without changing the facts. Only 108/512 intermediate owners were right in both orders. Even a broken chain gave the original intermediate name 417 times. The city address was supplied.

[F606](00606-memory-question-program/README.md) Give the executor the intended request as a control. It answered 24,528 of 24,576 valid cases with the right evidence. Every question about a location included the word “city”. Only 14 of 48 wordings worked across all items with examples.

[F607](00607-memory-concrete-queries/README.md) Require agreement after changing both identities and record order, then count accepted mistakes. Four readings still agreed on 101 wrong requests. The gain over the rule was uncertain.

[F608](00608-memory-reading/README.md) Separate failure to reach a source from ranking and reading. In 126 cases a selected word matched, but newer postings crowded out the source. Supplying all three passages at once gave 72. Counting names gave 192 because each distractor contained a different option.

[F609](00609-memory-note-rank/README.md) When 95 true sources reached the shortlist, predicting from original text selected 94. The top four notes included 91. Supplied notes retained 166/192 wins, below the 90% target. Exact name counts matched the reader. The pair directory added only one net shortlist hit over spaced words.

[F610](00610-memory-pickup/README.md) Reopening four originals kept 339/345 of the full-list wins at 60.69% of ranking inputs. With the same per-question ceiling, reading in lexical order solved 327. The hint and candidate search both changed. The live command got 336/384 on stored history. Counting names matched the model. Writing and ranking with notes cost 10.11 times as many tokens as ranking originals over 384 queries.

[F668](00668-event-roles/README.md) stores the two FP16 slots for each transfer once. Pair by unordered actors before sampling wording. Check every direction and mention order jointly. A failed direct read at a new position can coexist with an almost perfect decode.

[F669](00669-event-geometry/README.md) With local cosine tests, balance each reversal and score all four comparisons jointly. Hold out a placement as well as a spelling.

[F670](00670-event-writer/README.md) Train the same compressor at leaves and merges. Check isolated wording before interpreting a miss at a deeper node.

[F671](00671-event-features/README.md) Score matching and identity on the same rows. Recompute the eight-piece feature cache from the pinned language checkpoints. Keep unknown wording separate from new actors.

[F672](00672-event-pointer/README.md) Carry the chosen ID and strength separately. Check whether all answers came from the right clause. Use a deterministic tie rule at each merge.

[F673](00673-event-fusion/README.md) Normalize contextual scores by the median training margin per role. A shared clause decision can prevent independent names crossing events. Check whether it also loses other valid facts.

[F674](00674-event-confirm/README.md) A matching word in a different sentence can hide a broken event. Move block boundaries and verify each role against its source occurrence. Check simultaneous events separately.

[F675](00675-event-windows/README.md) Split recovery into coverage, an available correct record, and the final winner. Count repeat copies of the same occurrence and test upper overlap separately.

[F676](00676-event-duo/README.md) A shared source can fill both slots on every example. Keep the two strongest distinct source occurrences and test genuine repetition separately from multiple paths.

[F677](00677-event-spacing/README.md) Check coverage, extraction and final rank separately. For the same perfect proposal coverage, additional views can still select more invalid combinations across sentence boundaries.

[F678](00678-s4-probe/README.md) Moving inner slots across positions lost every complete middle window. Decoding and rewriting recovered them. Qualify the reader on the exact grammar before interpreting losses.

[F679](00679-s4-objectives/README.md) Mask before writing. Agreement alone lost 408 exact triples with the middle missing. A supervised reader still failed on one name despite exact text.

[F680](00680-s4-readers/README.md) A cosine-matched perturbation can be harmless while an equally large reconstruction error changes a specific role. Swap one vector at a time.
