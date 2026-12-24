# Ordered context in a thalamocortical loop

Research note for [vm-00264](../00264-routing/README.md), 2026-12-21. [Explore two histories with the same final image](/home/user/data/research/visual-motor-agent/exp_00264/routing.html) · [Earlier review of local competition](cortical-routing.md)

**Preserve the observation, carry forward a prediction of what could follow it, and let the next observation decide how much influence that prediction earns.** A useful meaning for a “warmed up” cortical population is a change in readiness. The expected population needs less additional evidence. Its expectation alone cannot certify what arrived.

In our first paired example the current top-left letter is **c** in both worlds. The earlier A transition suggests looking at cell 16, which now contains **k**. The D transition suggests cell 10, which now contains **h**. A representation can keep **c** in the same sensory slot in both cases and store different context next to it. Nothing requires selecting an entire Transformer for either history.

## Which parts have biological support?

| Mechanism | Evidence and limits | Design implication |
| --- | --- | --- |
| An input can branch | In mouse visual cortex, many individual neurons projected to multiple areas in structured combinations. [Han et al.](https://pubmed.ncbi.nlm.nih.gov/29590093/) In a mouse somatosensory slice preparation, a path through higher-order thalamus could drive a second cortical area after the direct connection was cut. [Theyel et al.](https://www.nature.com/articles/nn.2449) | Allow a direct path and several overlapping recipients. Anatomical branching does not mean a single axon selects a different target on every spike. |
| Several streams can meet | In mouse higher-order sensory thalamus, investigators found converging layer 5 inputs from different cortical areas on a subset of reconstructed relay cells. [Integration of cortical signals](https://pubmed.ncbi.nlm.nih.gov/34282018/) In a visual circuit, higher-order thalamic signals included mismatches between locomotion and visual motion. [Roth et al.](https://pubmed.ncbi.nlm.nih.gov/26691828/) | Keep the identity and confidence of each contribution. A local estimate can combine complementary evidence while retaining disagreements. |
| Cortex sends both content and control back | In studied sensory circuits, layer 5 can drive higher-order relays, while layer 6 often modulates transmission. Layer 6 can excite relay neurons and recruit inhibition through the thalamic reticular nucleus. The net effect can change with the pattern of activity. [Circuit review](https://pmc.ncbi.nlm.nih.gov/articles/PMC11358609/) · [Crandall et al.](https://pubmed.ncbi.nlm.nih.gov/25913856/) | Give a branch two outputs, a proposed update and a bounded change to the sensitivity of future recipients. The mapping to two tensors is our choice. |
| Context can change competition | In mouse V1, activating a neuron tended to suppress neighbors with similar responses. [Chettih and Harvey](https://www.nature.com/articles/s41586-019-0997-6) In mouse attention tasks, mediodorsal thalamus helped sustain a cortical rule and switch between cue contexts. [Schmitt et al.](https://pubmed.ncbi.nlm.nih.gov/28467827/) · [Rikhye et al.](https://pubmed.ncbi.nlm.nih.gov/30455456/) | Compete locally among redundant interpretations. Two different features can both pass. These results do not specify a global winner, fixed 10% budget or gradient mask. |
| Feedback can prime particular cells | Experiments in mouse visual cortex found local dendritic responses to feedback from another cortical area. [Fişek et al.](https://www.nature.com/articles/s41586-023-06007-6) In mouse slices, input from higher-order somatosensory thalamus could cooperate with other inputs to increase excitability in particular pyramidal cell types. [Brandalise et al.](https://www.nature.com/articles/s41467-025-60835-w) | Adjust the response to new evidence. Permit a strong unexpected input to override the bias. Each effect was measured in a particular circuit. |
| Order and elapsed time matter | Single cortical dendrites can distinguish orders of stimulation. [Branco et al.](https://pubmed.ncbi.nlm.nih.gov/20705816/) Learned responses in mouse V1 depended on sequence and timing. [Gavornik and Bear](https://pubmed.ncbi.nlm.nih.gov/24657967/) Hippocampal lesions impaired aspects of this sequence plasticity. [Finnie et al.](https://pubmed.ncbi.nlm.nih.gov/34314678/) Human hippocampal patterns distinguished overlapping sequences, and human medial temporal neurons could anticipate upcoming images. [Hsieh et al.](https://pubmed.ncbi.nlm.nih.gov/24607234/) · [Reddy et al.](https://pubmed.ncbi.nlm.nih.gov/26449885/) | Represent direction, the time since the last event and a trace of prior context. The experiments span different scales and do not establish a single chain of cortical columns. |

### Where the assumptions go beyond the evidence

The thalamus contains distinct nuclei with different inputs, targets and functions. Similarity and temporal correlation are useful engineering rules for grouping inputs. There is evidence for patterned activity shaping developing visual projections [during refinement](https://pubmed.ncbi.nlm.nih.gov/19874788/). That leaves the proposed online general similarity sorter unproven. Attention-related synchrony across pulvinar and visual areas [in macaques](https://pmc.ncbi.nlm.nih.gov/articles/PMC3714098/) is also compatible with coordinating communication over existing connections.

A shared world estimate is a useful abstraction for the **loop as a whole**. Reciprocal activity sustained a movement plan in a mouse [frontal thalamocortical circuit](https://www.nature.com/articles/nature22324). In the [attention task](https://pubmed.ncbi.nlm.nih.gov/28467827/), mediodorsal thalamus supported rule-specific cortical activity without itself relaying the category. A compact signal can decide which representations to sustain without storing the contents of every modality. There is no basis here for assigning a complete, centralized world model to thalamus.

The proposed “warmed up columns” have a close computational relative in [Hawkins and Ahmad’s sequence memory model](https://www.frontiersin.org/journals/neural-circuits/articles/10.3389/fncir.2016.00023/full). Context puts some cells in a predictive state. When matching input arrives those cells win more easily, while surprise recruits a broader response. That algorithm is a hypothesis. The dendrite and sequence findings above support ingredients of it.

## What to carry between observations

Keep one state per location or object. Within it retain separate contributions from appearance, motion, and eventually action and other senses. Each stream writes a feature, timestamp, validity and a predicted feature for the next update. A missing sample is marked absent. It should neither count as evidence against a prediction nor repeatedly strengthen it. A fast stream can update without waiting for all other streams.

For the existing model, a clip is four frames and supplies a 4 × 4 grid of 64-dimensional codes. Six consecutive clips provide the 24 observed frames. The following is a **proposed controller**. Only the correspondence and timing diagnostics in vm-00264 have been measured.

| Field | Meaning | Update |
| --- | --- | --- |
| Observation | Current feature at this location, plus its stream and time | Preserve a direct path to the existing predictor. |
| Directed association | Which earlier sources support this destination | Compare features in chronological order. Keep a sparse distribution with an unmatched option. Do not force a copy when nothing matches. |
| Timing | Age, recent intervals, uncertainty about the next change | Update from visible changes. On a hold, advance age and decay readiness without relearning a self-transition. |
| Context | A short trace of which branches were active, in what order | Update after evidence arrives. Carry separate traces at different decay rates. |
| Reliability | How well the previous proposal predicted the *new observation* | Compare against copying and account for near ties, missing data and unexpected changes. |

### One causal update

1. **Before the next input**, each active branch sends the shared state a proposed next feature and a small vector of readiness scores for possible successors. Cache both with their target time. Distinguish “stay here” from “move to this other location”.
2. **On arrival**, compute bottom-up matches without the prior. Check proposals that are now due. For a changed feature, a simple reliability score is `clip((copy_squared_error − prior_squared_error) / (copy_squared_error + ε), 0, 1)`. Reduce it when source matches tie. A predicted change that fails to occur is also an error. On a genuine hold with no change expected, decay the old score. Avoid counting a perfectly copied static background as a successful motion prediction.
3. **Branch locally.** For slot i and branch b use `score = sensory_match + β × reliability × tanh(previous_readiness) − usage_penalty`. Standardize sensory scores within each competing group and bound β. Keep an always-available direct path. The two strongest supported branches can contribute with normalized weights. A rejected prior loses its bias immediately. Allow another branch to compete on surprising input. A low-confidence stream can abstain.
4. **Integrate evidence.** Each branch supplies a candidate residual. Sum weighted residuals within a stream, keep stream-specific slots, and read them through target-specific attention. Bound the total residual and retain the untouched observation. Predict future clips with the same shared Transformer. Keep both the content update and the control message for the next observation. Do not feed a prediction back as a new observation.
5. **Store order.** If a population has activation vector a, form a directed transition as `a_previous ⊗ a_current`. Use a low-rank projection if necessary. Update a short recurrent trace with this transition and the previous trace. Reversing the input reverses the association. Including the trace matters when the same pair has several continuations. Reset working state at an actual episode boundary, never on a hidden world label.

Use the raw stream only for causal change timing if necessary. At age zero the newest four-frame code mixes three old frames with one new frame. The analysis matched two *earlier stable* clips. It did not establish that a mixed clip yields the same matches. For Discs, estimate soft local displacements and confidence from motion features. A whole-patch reassignment is a poor match to sub-patch motion.

### How this could address forgetting

Within an episode, a short trace may let the same content activate different continuations. Across episodes, an evanescent trace cannot preserve a lost skill. Lasting knowledge would need to reside in the shared predictor, slow association weights or the selected branch parameters. Start with the shared model frozen and small trainable residual branches to isolate what the extra state can express. Extra capacity alone could improve performance. The matched controls and context interventions below are necessary to test context use. Test retention separately with a trainable base.

The [existing sorter](../../thalamus-sorter/dev/conscience_with_predictive_override_column.py) already bounds the gate on a predictive bias. Its emitted logits use the current window. For anticipatory priming, cache the previous prediction *before* the arriving sample. The [hierarchy study](../../column/00005-hierarchy/README.md) is a precedent for using winner transitions. [vm-00216](../00216-long-bank/README.md) gave almost all of the mixture weight to one of two selected branches. In [vm-00217](../00217-clock/README.md), a pair chosen at random every sixteen ticks kept pace with learned routing. Measure actual contribution as well as selection frequency.

## Smallest tests that could change the decision

1. **Timing first.** Give the existing predictor a causal age and interval feature. Compare +7 and +8 on matched targets, the other six ages, and Discs +8. This checks whether a clock accounts for most of the benefit.
2. **Order before experts.** Compare direct conditioning on the transition and timing with the same features plus bounded feedback. Keep the same compute and parameter budget. Use histories with the same final frames and the same earlier multiset in different orders. Give them different continuations. Include repeated features and an identical-history control where no causal model can tell which answer will occur.
3. **Intervene.** Swap only the cached context across matched final images and ages. Use swaps within the same condition as a control. Compare intact, erased and wrong context. Check the next prediction before seeing new evidence, then count how many observations are needed to recover from misleading context. Prefer the simpler model if the extra route gives no reliable improvement over direct conditioning or a matched random gate.
4. **Learning last.** Fork identical weights and optimizer states. Vary forward gating and restricted updates independently. Keep idle optimizer moments and parameters fixed when updates are restricted. Measure old performance both with the learned route and by restoring the old route for evaluation. If restoration rescues performance, access changed. If it fails, inspect shared weights and feature drift. Record A, D, joint, Discs, switch cost and branch usage at the established checkpoints. Compare without old episodes first and against the published rehearsal baseline. No biological finding above implies protection from gradient interference.

## First tests

[vm-00265](../00265-priming/README.md) tested the four steps above. The clock alone left age-zero performance low. Supplying a delay line of signed changes solved fixed-delay recall, and swapping the priming signal left that result unchanged. The delay line plus the latest code can reconstruct every earlier clip. Testing a compressed state will require a task with an unpredictable delay and a target that depends on the relation between events. The learning mask selected the same two branches throughout D-only adaptation. There was no measurable retention advantage under the learned routing policy.

## Separating memory within an episode from retention across training

[vm-00266](../00266-loop/README.md) used a recurrent vector of 32 values per location. With 24 to 64 distractor frames, the model answered 8,191 of 8,192 paired cells correctly. Swapping the final state between orders while keeping the original mixture weights removed all credit. This supports carrying a learned state through a sequence. It leaves the circuit that computes such a state in the brain an open question.

Selecting two of four branches settled on one pair. A penalty for recent activity spread first choices but left most of the mixing weight on two branches. Learning only the new rule drove old-rule accuracy close to zero in every model. Reinstating the former mixture on the same inputs restored much of the fatigue model's joint A/D accuracy, from 55.77% to 84.68%, while old-rule performance remained zero. Future tests should measure control of access and stability of the representation separately.

## Routing to an isolated readout

[vm-00267](../00267-reserve/README.md) kept all old scored pixels fixed. A first-batch prediction error spike and a repeated visual code identified the new context on all open histories after recruitment. Giving a spare readout branch the frozen final state yielded just 1.36% paired accuracy on N. Linear classifiers reading the state after the cues and after the gap reached 99.70% and 23.56% respectively. The same distractors left much greater separation between opposite orders when the opening marker was familiar. Test whether changing how the marker initializes the shared memory can preserve order information under both markers. The selector had one opportunity at the known switch, so its ability to recognize changes during uninterrupted learning remains untested.

## Keeping cue order separate from the rule

[vm-00268](../00268-reset/README.md) used the familiar post-marker GRU state when the learned key recognized the new marker. The original and reversed rules require the same order information. The selector retained the rule choice outside the GRU, and the GRU then processed the same cue dynamics from a common starting point. A spare branch alone learned the reversed answers. Both rules passed in all 12,288 paired cells at 6k, 12k and 24k with old forecasts unchanged. The earlier branch trained without the intervention got zero paired cells when given the new state only at evaluation. This demonstrates a useful separation of context and order on a single synthetic task. The next question is whether the initial state can be neutral or learned without selecting a familiar context by hand.

## Learning a post-marker state from prediction error

[vm-00269](../00269-start/README.md) learned a separate 512-value starting state for the new context by backpropagating through the frozen GRU. It reached 99.98% joint R and N at 3k and 100% by 6k while preserving old forecasts. A state retrieved from earlier contexts helped sooner, but the only repeated opening also won the similarity comparison. Clearing the learned state at evaluation dropped the 24k joint score to 31.40%. Training with zero throughout reached 66.00%. For a new context with the same cue dynamics, the evidence supports learning an initial state alongside the spare branch. Whether retrieval accelerates this under equally frequent prior openings remains open.

## vm-00270 · Recovering a rule after an interruption

[Report](../00270-stream/README.md) · [Task 00285](../tasks/00285-stream.md) · [Controller](../dev/stream_model.py) · [Return scores](../dev/stream_live.py)

Test a stream of 42 unannounced visits. The original readout stays frozen. Four high-error unmatched observations sharing a distinctive opening recruit a branch. It keeps its own learned post-opening state, optimizer and partial batch until the next visit. Each novel rule returned nine times. All 18 returns selected the correct branch immediately. An early return can still fail while the branch is learning. On N's second visit both learners chose slot 0 and got zero of 16 cells right on the first cue pair.

With a zero start, the first passing held-out checkpoint was 6k (99.92% joint across R, N and S). With retrieval it was 24k. The bank had one prior observation for each distinct opening. Retrieving an R state helped S, while the O state selected for N slowed acquisition. Both learners scored 100% from 24k to 63k. Every old scored pixel stayed intact. The first pair was perfect at all subsequent visits after each novel rule first passed a 16-pair block. This result relies on stable visual markers and available slots. A next test would share an opening between incompatible rules and use recent prediction errors to choose again.

## vm-00271 · Error feedback behind the same opening

[Report](../00271-hidden/README.md) · [Plan](../tasks/00286-hidden.md) · [Decision rule](../dev/hidden_model.py) · [Live readout](../dev/hidden_live.py)

Keep one active choice per opening, including through interruptions. When the active forecast exceeds four times the calibration mean, score the other path on the outcome just observed. Use the lower-error path next time. Train the spare when it wins or both fail. This recovered the right path on the second window of all 14 hidden changes after recruitment. There was no optimizer step between first and second predictions. Distinct openings required no recovery on those changes. From 24k onward Hidden reached 96.875% joint including transition costs and 100% outside the first pair of every block. The fixed selector scored 0% on the shared opening test.

Clean feedback let this policy react quickly. During initial learning it made 77 harmful revisions. A four-example recruitment batch also included two correctly predicted familiar R examples at a hidden change. The next question is how often bad observations can cause an unnecessary switch, and whether requiring a second win compensates for its extra delay on real changes.

## vm-00272 · Isolated misleading feedback

[Report](../00272-confirm/README.md) · [Plan](../tasks/00287-confirm.md) · [Confirmation](../dev/confirm_model.py) · [Live metrics](../dev/confirm_live.py)

Wait for two consecutive challenger wins on the same opening before changing paths. Any intervening win by the incumbent, tie or low error clears that key's pending win. Still use the immediate evidence for training. The same 325 reversals of m/n feedback after 6k caused 325 false changes under one win and none under two. The latter required a second wrong forecast on each of 11 real switches. Overall live R/N errors after 6k fell from 5,378 to 354. The policies trained on identical examples and produced the same weights. Both sent 104 reversed R examples to N and omitted 221 reversed N examples. A reversal from R is a valid answer for N here.

Equal numbers of misleading events and real changes in the final held-out stress test led to 1,536 letter errors each. Joint paired accuracy differed because one or two missed windows in the same pair cost the same score. With clean feedback one win cost half as many individual errors. No bursts were tested. A useful check would cluster the same number of misleading outcomes into runs of two or three.

## vm-00273 · Bursts of misleading feedback

[Report](../00273-bursts/README.md) · [Plan](../tasks/00288-bursts.md) · [Run](../00273-bursts/Makefile) · [Controller](../dev/confirm_model.py) · [Timing and recovery](../dev/bursts_live.py)

Keep the vm-00272 corruption budget and turn isolated reversals into 65 doubles and 65 triples. The same key must collect one to four consecutive challenger wins. Credit stays immediate. Four stopped all 130 false switches after 6k. Compared with Two, live R/N errors fell from 5,554 to 706. All four runs learned identical weights. Each of 11 later genuine changes under Four cost four wrong forecasts, taking 128–208 rendered frames. Each training example includes 24–44 history frames plus eight target frames. A hundred examples and a hundred frames are very different allowances.

In the held-out test, genuine changes were frequent. Four missed twice as many individual letters as One under bursts but got more paired cells completely correct. None reached 95% joint with burst feedback. In these tests, waiting has to outlast the entire burst to save errors on it. Otherwise the wait just moves some mistakes into the following clean period.

Use bursts_data.py to generate the two masks and bursts_run.py to invoke the shared training, evaluation and scoring code. bursts_audit.py verifies held-out images. bursts_checks.py independently checks the stream, timing, selection and learning. bursts_media.py shows three events one decision at a time.

## vm-00274 · A second visual cue for faster switching

[Report](../00274-band/README.md) · [Plan](../tasks/00289-band.md) · [Run](../00274-band/Makefile) · [Controller](../dev/band_model.py)

Use two rows of background pixels as a separate cue. During 6k clean examples, associate the brighter side with low-error predictions by each path for that opening. Freeze those counts. If the first two challenger wins each have cue support, switch immediately after the second. Otherwise keep the four-win rule. The visual front end explicitly separates the strip and restores the blank edge for the frozen image encoder.

Aligned shortened 7 of 11 genuine changes after 6k. Mean delay fell from 165 to 113 frames. The same shortcut triggered 12 false switches. Compared with Four it saved 224 letters on real changes and cost 704 on bursts and recovery. Shuffling the timing of the strip yielded 31 false switches and 2,706 live errors, against 1,186 aligned and 706 for Four. All training assignments and model weights matched. On the frequently changing held-out burst test Aligned missed 544 fewer letters than Four but lost more joint cells. No policy reached 95% joint.

band_data.py renders the strip and generates a matched shuffle after calibration. band_run.py uses the shared training and evaluation code. band_live.py separates the costs, band_checks.py and band_audit.py verify decisions and scores, and band_media.py displays the original opening and a high-contrast enlargement of the strip. Keep the timing of the cue separate from its total frequency. The control preserves the R/N imbalance.

## vm-00275 · Waiting for a third supporting observation

[Report](../00275-three/README.md) · [Plan](../tasks/00290-three.md) · [Run](../00275-three/Makefile) · [Controller](../dev/band_model.py)

Use `--wins 3` with band_run.py to require visual support on the first three challenger wins, otherwise wait for four. The saved support bit records agreement throughout the current streak on that opening. The default remains two for vm-00274. band_live.py compares both shortcuts on the saved stream. band_checks.py and band_audit.py verify that only routing changed, including equality on shared predictions. three_media.py aligns the earlier and current results by example.

Three took an early switch on 6 of 11 genuine changes. It rejected all 65 doubles and 64 of 65 triples. Its single false switch cost four wrong predictions in recovery. Letter errors fell from 1,186 with Two to 674 with Three, but Four had only 706. One more false alarm would have erased the advantage. Under frequent held-out changes, Two missed 368 fewer letters than Three with bursts. Neither reached 95% joint. Check sensitivity to new cue draws before settling on a default.

## vm-00276 · Repeat the visual cues with the predictors held fixed

[Report](../00276-draws/README.md) · [Plan](../tasks/00291-draws.md) · [Run](../00276-draws/Makefile) · [Replay](../dev/draws_run.py)

With 512 paired cue draws, Three beat Four 300 times, tied 46 and lost 166. Mean savings of 13.6 letters on 520,128 live letters support a small average benefit. A single false switch erased the lead in 71 of 191 draws with exactly one such switch. Keep Four on the long stream. In the frequent-change tests Two made the fewest letter errors in every draw. The relative number of real changes and misleading bursts is worth estimating online.

The optional seed in band_data.strips uses separate live and test streams and keeps the earlier draws when omitted. draws_record.py uses record=True in confirm_train.py and confirm_eval.py to save both pre-feedback forecasts. draws_inputs.py checks training credit for both possible active paths at every match before decoding. If credit can change, reusing those predictions is invalid. draws_run.py replays the original draw first and checks the actual assignments on all new draws. Set WORKERS in the Makefile to adjust CPU parallelism. draws_stats.py summarizes paired savings and checks the planned decision, draws_check.py reconstructs the mistakes from the event times and draws_media.py shows the historical examples and new distribution. Only cue uncertainty varies here. A replay on one learned history cannot measure variation across training seeds.

## vm-00277 · Adaptive evidence for switching

[Report](../00277-persistence/README.md) · [Plan](../tasks/00292-persistence.md) · [Run](../00277-persistence/Makefile) · [Controller](../dev/persistence_model.py)

Two visually supported wins could switch the predictor when three of the last eight challenges persisted. A separate four-win choice lets the controller keep monitoring even after an early switch. Use persistence_data.py to permute the two orders together on the frozen vm-00276 forecasts and persistence_run.py to carry one state across changing conditions. The matched opposite-rule example provides the feedback during a burst. This requires identical histories, forecast pixels and a verified outcome swap. persistence_scores.py measures switching costs, persistence_check.py reconstructs the reference and chosen paths, and persistence_media.py shows two challenges in the same stream.

Across 128 paired schedules Adaptive nearly tied the fixed shortcut. It saved 110.1 letters per stream in stable periods but lost 100.9 during rapid changes. Most of that loss came in the first sixth of the rapid periods. The detector changed its permission in the expected direction. Waiting to accumulate evidence cost almost all of the possible gain.

## vm-00278 · Revising a forecast before confirming a switch

[Report](../00278-provisional/README.md) · [Plan](../tasks/00293-provisional.md) · [Run](../00278-provisional/Makefile) · [Controller](../dev/provisional_run.py)

Keep the four-win reference. Temporarily forecast with the challenger after two supported wins, restoring the reference if the streak breaks before confirmation. provisional_run.py extends the earlier streams with 128 fresh paired draws, longer bursts and interruptions relocated across true changes. provisional_scores.py counts through the first correct prediction in each visit. provisional_check.py reconstructs the choices from runs of evidence. provisional_media.py shows how changing the length of a single burst affects the forecast.

Provisional won all 128 new draws with short, isolated bursts, preserving every genuine delay and saving 170.4 letters against Two. The benefit came from recovery. With four or five misleading examples both policies committed to the wrong choice. With relocated bursts Provisional won 70 draws, tied six and lost 52. Rapid periods regressed, so test overlap before assuming faster rollback is generally useful.

## vm-00279 · Choosing from the observed frames

[Report](../00279-suffix/README.md). Run `make run` with VISION pointing to vm-00222 and SOURCE to vm-00250. In `suffix_model.py` the two Reduced checkpoints each predict observed frames 17 through 24 using 16 frames. Compare mean squared code error plus mean squared pixel error. Use all 24 frames for the actual prediction. `suffix_scores.py` compares constant, shuffled and informed choices. `suffix_check.py` checks the split history, decisions and forecast selection. `suffix_media.py` shows the short and full predictions.

Every letter decision agreed with the informed control on these boards. Joint reached 86.32% and food 55.81%. The timing of the first change remains difficult. The two snapshots were chosen after separate stages of training. No automatic assignment of updates or test of retention yet.

## vm-00282 · Real reversals on a continuous board

[Report](../00282-crossing/README.md). `crossing_cache.py` evaluates the two frozen vm-00279 choices at age three on the four finite sets of reachable boards. `crossing_run.py` indexes by past actions and current board, supplies only the current suffix choice and completed +7 errors to each controller, and compares actual letter misses. `crossing_check.py` reconstructs the trajectories, routes and readings. `crossing_media.py` shows the first rapid short reversals. Use `make run` with VISION from vm-00222, SOURCE from vm-00250 and PARENT from vm-00279.

Provisional beat Supported in at least 75% of draws at each pace with short bursts. Choosing the last +7 winner beat Provisional on every draw across six conditions. The action that just finished was always recognizable at this age. Real reversals affect the next input. This differs from the earlier artificial feedback errors. No updates, other ages or unseen visual vocabulary tested.

## vm-00283 · Shift the input while preserving the target time

[Report](../00283-alignment/README.md). `alignment_run.py` checks for two equal complete display intervals, pads the current display to four copies and counts the padding against the forecast horizon. `alignment_scores.py` tests +7 letters, all eight horizons, motion +8 and the first rapid short draw of vm-00282. `alignment_check.py` and `alignment_media.py` audit and illustrate the time correspondence. Use `make run` with VISION, SOURCE, PARENT and CROSSING pointing to vm-00222, vm-00250, vm-00279 and vm-00282.

Conditional repetition left Discs unchanged but worsened the first displayed frame. At age zero, the target at +7 becomes the fourth model prediction after adding three copies. Both correspond to a transition. The right specialist alone is insufficient there.

## vm-00284 · A single forecast per inferred interval

[Report](../00284-midpoint/README.md). `midpoint_model.py` reads the output step nearest the estimated middle of each future display, with and without input alignment. `midpoint_scores.py` compares against vm-00283 and checks transfer to five and nine frames. `midpoint_check.py` reconstructs the times, predicts a subset and recounts the measures. `midpoint_media.py` shows how a shifted input provides a model prediction beyond the original +8. Use VISION, SOURCE, PARENT and CROSSING from vm-00222, vm-00250, vm-00283 and vm-00282 respectively.

Both corrections together reached 13,349 of 13,349 at +7 on the familiar seven-frame displays. The mean across eight horizons rose on the two unseen durations. The joint scores fell enough to fail the transfer criterion. None of the four methods got any of the faster two-change conflicts right.

## vm-00286 · Predict changes on the training clock

[Report](../00286-events/README.md). `events_model.py` displays the four most recent distinct states for 6, 7, 7 and 4 steps. If two changes are due it builds another context from the model's own rendered first prediction. `events_scores.py` counts the one- and two-change contrasts and control choices. `events_check.py` and `events_media.py` verify and illustrate the result. Use VISION, SOURCE, CROSSING and PARENT from vm-00222, vm-00250, vm-00282 and vm-00284.

All 3,810 two-change conflicts correct with feedback versus zero when holding the first estimate. Both fast and familiar regular displays reached 100% glyph accuracy at all eight horizons. All 41,613 misses on the longer display came from ages five through eight, where only one complete interval was visible. This is a frozen replay-free inference test with exact repeats.

## vm-00288 · One observed interval

[Report](../00288-interval/README.md). `interval_model.py` compares ordinary prediction, two equal intervals and one complete interval. `interval_scores.py` separates incorrect change counts from incorrect content. `interval_check.py` replays a physical tape and `interval_media.py` illustrates the timing errors. VISION, SOURCE and PARENT point to vm-00222, vm-00250 and vm-00286.

On 64 fresh boards, One reached 100% mean glyph accuracy across horizons for fixed durations four, six, eight and ten. It had the right rule even when durations alternated, but the last duration predicted the wrong one every time. Mean accuracy fell to 53.125% versus Raw at 64.96%. Treat the timing rule as conditional on regular displays. At duration ten the conflict metric alone misses all errors from ages zero through two.

## vm-00280 · Assigning complete episodes

[Report](../00280-assignment/README.md). In `assignment_train.py` each episode gets a writer before learning, based on the first 24 frames. Keep every idle weight, moment and optimizer clock fixed. `assignment_eval.py` scores independent error routing, forced predictors and an informed choice per world. `assignment_check.py` rebuilds the inputs and repeats the first episode of each visit with per-parameter AdamW. Match the gradient flags of the live slots even inside no_grad when checking the exact errors. `assignment_media.py` renders the chart and video. VISION, DISCS, TAPE and SOURCE use vm-00222, vm-00241, vm-00243 and vm-00250. CARD=0 uses the RTX 3090 with PCI ordering.

One Error copy learned all of D, A and the second D. The other learned all of Discs. Final food was 59.23% but the letter skills replaced each other, ending at 0.67% joint. The first D result of 86.51% depends on an untouched reserve.

## vm-00281 · Competition for a spare third copy

[Report](../00281-third-copy/README.md). Extend the assignment scripts with Three and RandomThree and use the capacity audit and media options on CARD=1. The vm-00280 two-copy repeat uses the same stream with slightly different numerical results on the RTX 4090. Compare Error and Three only through the first difference in chosen writer when checking training parity.

Three let both spare copies learn Discs, switching the writer 229 times within that visit. Joint fell to 13.46% after Discs and 1.44% after A. One episode back on D restored 86.31% and the last three-way separation held through the final reading. The original first D episode reached 86.24%, so the speed of the recovery alone says little about savings in relearning.

## vm-00289 · Remembering which frozen predictor to call

[Report](../00289-keys/README.md). `keys_model.py` collects one sum per specialist. Lag correlates activities across consecutive clips, Static within a clip and Scrambled across randomly permuted clips. Each lookup uses one encoder and three dot products with normalized sums after key formation. `keys_scores.py` selects the corresponding archived forecast from vm-00281 Three at 816k. `keys_check.py` and `keys_media.py` audit and illustrate disagreements. VISION uses vm-00222, PARENT uses vm-00281.

Lag lost 76 joint hits, all on the seven ages of one A board. It reached 86.18% joint with only 24 calibration examples, but its final lead over Static was just 2.47 points. This selector saw a mixed calibration draw with all three specialist choices already available.

## vm-00290 · Recruiting slots by visual similarity

[Report](../00290-spread/README.md). `spread_inputs.py` generates normalized Lag keys for the original vm-00280 episodes and a set with a shifted observation start. `spread_run.py` takes only the available keys, chooses an existing or unused slot and adds the new key. `spread_check.py` and `spread_media.py` verify and illustrate allocation across visit orders. Use VISION from vm-00222 and TAPE from vm-00243.

With a threshold based on past concentration, only one A episode would update D in the original sequence. A first created a broad group that could absorb D, while D first could split A when a spare slot remained. Four of twelve conditions passed, none with either fixed threshold. No predictor weights changed.

## vm-00292 · Temporal baselines for recruitment

[Report](../00292-centering/README.md). `centering_model.py` substitutes local temporal means or first differences for the global baseline in the vm-00290 key. `centering_check.py` derives all input keys again and checks the original decisions. `centering_media.py` illustrates rapid allocation of the final slot. Use VISION, TAPE and PARENT from vm-00222, vm-00243 and vm-00290.

Local and Delta both used the last free slot on the second Discs episode in the original order. Neither passed any order or phase condition. Global replicated all four prior passes. These comparisons leave the original thresholds in place.

## vm-00287 · Small private parameter sets

[Report](../00287-vectors/README.md). `vectors_train.py` optimizes either all weights, one-dimensional parameters or a random set of the same size. `vectors_eval.py` materializes a second view from the frozen base and private replacements. The selector compares the two views on the observed suffix. `vectors_check.py` compares each update to per-tensor AdamW for 16 steps, checks the frozen state and replays a sample of the predictions. `vectors_media.py` illustrates the differences. Use VISION, DISCS and SOURCE from vm-00222, vm-00241 and vm-00250.

Private vector values take 63,232 bytes at 32 bits each if the positions are implicit. Joint rose to 85.74% at 96k with 88.40% D. Even the better whole forecast per history with the answers known would reach only 77.70% D at 24k. Neither small view passed the acquisition deadline. Retaining the original predictor was essential.

## vm-00285 · A margin for changing the writer

[Report](../00285-margin/README.md). The assignment scripts add Ten, Quarter and Half and a margins mode to check and visualize their first divergence from vm-00281 Three. Set PREVIOUS to that archive. A challenger must beat the last writer by strictly more than the margin. Open evaluation makes a fresh choice from each 24-frame history.

Quarter gained 34.41 mean joint points with all 40 readings from 500 ticks passing. Half preserved a slot for A, but the 52.08% advantage at the first Discs handoff was barely sufficient. These are comparisons on the same 816k stream. A margin cannot create an advantage when all models make similar errors.

## vm-00294 · Learning rate of private vectors

[Report](../00294-rates/README.md). `rates.py` runs Triple (0.00009) and Ten (0.00030) through the Vectors trainer with a learning rate argument. Keep 0.00003 for prior comparisons. `rates_check.py` compares forecasts and scores with the two archived controls and applies the predeclared tie rule. `rates_media.py` displays the original and the competing trained forecasts. Set VISION, DISCS and PARENT to the archives from vm-00222, vm-00241 and vm-00287.

Ten first passed at 3k and cleared all later readings. At 24k it gave 86.15% joint, 89.11% D and 55.91% food. Keep the frozen original available for A and motion. The alternate view alone dropped to 6.51% A and 0.05% food at 96k.

## vm-00291 · One misplaced episode

[Report](../00291-writers/README.md). `writer_train.py` precomputes frozen Lag decisions from vm-00290. Guard keeps the previous occupied writer within 0.05. `writer_eval.py` uses Key for independent visual lookup. Auto in the test files is the separate suffix selector. `writer_check.py` checks 43 readings, including both edges of the disputed 469 updates at 349,500 and 350,000.

Spread lost 61.31 points of forced D after one A episode went to the wrong copy. D stayed at 27.71% until the first episode back on D. Guard changed just that assignment, held 89.02% D through A and cleared every joint, D and food threshold from 24k. Score inside each absence. Looking only at the final 816k reading hides the loss.

## vm-00296 · Hidden switches with mature keys

[Report](../00296-handoffs/README.md). Use VISION from vm-00222, PARENT from vm-00290 and FULL from vm-00291. `handoff_run.py` computes decisions for all 24-frame histories with eight targets left. `handoff_scores.py` separates pure and mixed 32-frame windows. It counts recovery at the start of eight consecutive correct decisions. `handoff_check.py` rebuilds the scores using unique four-frame clips, and `handoff_media.py` shows the rapid switches. WORKERS controls CPU processes.

Guard made 400 changes across 400 actual switches versus 618 for Nearest. All pure windows were correct for both. Two final changes left too few ticks after Guard handed off to demonstrate recovery. Almost 37% of rapid examples were mixed. An immediate update on each complete window would write all of them.

## vm-00293 · A slot's own error history

[Report](../00293-surprise/README.md). `surprise_train.py` compares the chosen predictor's error over observed frames 17–24 with three times its running mean after at least 32 writes. The mean uses gain 1/32 once mature. Use a trusted lower-error alternative or a spare. `surprise_eval.py` records Auto as the primary suffix selector, Key as a single visual lookup. Auto compares all three. Key uses an unused predictor only when no slot is occupied or the best similarity is below 0.50.

A single alarm on the first D episode at 12.73 times the mean opened a separate slot for D even though A had lower absolute error than either spare. The fresh A-first order gave 86.73% four-endpoint joint for Surprise, 64.91% for Near. Near recovered in one episode after D returned. The 500-tick boundaries were given. There is little evidence for the precise threshold.

## vm-00295 · Three small contexts in one Transformer

[Report](../00295-packed/README.md). `packed_train.py` loads the active one-dimensional parameters, AdamW moments and clock before each episode and saves them after 469 updates. It reuses the two vm-00291 writer traces and the vm-00294 winning rate. Use FULL for vm-00291 and RATES for vm-00294. Key in the test files is the visual lookup. Auto compares observed suffix errors.

Packed Guard passed all 38 readings from 24k and averaged 86.42% joint at the four visit ends versus 86.43% for full Guard. Spread sent one A episode to D and cut forced D from 89.66% to 8.64% for 226k ticks. Check the scores before the return. Training still computes full gradients, and the comparison changes both the writable subset and the learning rate.

## vm-00297 · Windows spanning a hidden switch

[Report](../00297-transitions/README.md). `transition_inputs.py` makes 32 rapid films of 3k frames from seed family 312. `transition_train.py` applies all, single-rule only, or randomly matched updates on packed states. No crossing a film boundary. `transition_eval.py` uses mature Guard keys for the primary test. The `auto` row in the summary means Key. The raw per-tick Auto choice is the suffix diagnostic. `transition_check.py` rebuilds the films and replays 500 ticks. `transition_media.py` shows the example windows. FULL is vm-00291 and RATES vm-00294.

After film 2, even Pure fell to 18.17% joint. Guard sent 522 pure A windows to D on this film. All three arms recovered by 12k. Late joint averaged 81.96% with all windows and 86.20% with the hidden-boundary control.

## vm-00298 · The spread of a mature visual group

[Report](../00298-radius/README.md). `radius_inputs.py` generates 3,000-frame letter streams, extended to 3,500 when Discs is inserted. `radius_run.py` uses mean cosine distance to each center, obtainable from the stored sum and count. Use VISION, PARENT, FULL and PRIOR from vm-00222, vm-00290, vm-00291 and vm-00297. `radius_scores.py` stores confusion counts for pure and mixed windows. `radius_check.py` reconstructs all decisions. `radius_media.py` shows a disagreement and motion cut.

The D radius was 0.01521 and A's was 0.22657. Radius eliminated all 265 errors on the fresh movies but produced 58 extra switches. Use the logarithmic penalty. Dividing distance by radius alone missed all but one pure D window across the new movies. The older films used for design stay separate.

## vm-00299 · Familiarity of a frozen predictor

[Report](../00299-familiarity/README.md). `familiarity_inputs.py` compares the vm-00241 forecast of frames 17–24 from 1–16 with repeating the last encoded clip twice. `familiarity_run.py` matches the resulting bit to the majority in each occupied slot. `familiarity_check.py` verifies the predictions and allocations. `familiarity_media.py` shows the mistakes over a complete order. VISION, DISCS, TAPE and PARENT are from vm-00222, vm-00241, vm-00243 and vm-00290.

On D the relative bit changed with starting phase and sent only 453 of 896 open queries to the D slot. A fixed threshold of 0.125 passed all orders. Treat that as a development control because the value came from open data.

## vm-00300 · Thresholds from training errors

[Report](../00300-envelope/README.md). `envelope_threshold.py` uses only updates 810432 through 900479 for its estimates. `envelope_inputs.py` creates seed 315 observations and `envelope_run.py` augments the prior schedules with six new orders. `envelope_check.py` verifies the training prefix and assignments. `envelope_media.py` shows the phase effect. Use VISION, DISCS, PARENT and PRIOR from vm-00222, vm-00241, vm-00290 and vm-00299.

Maximum (0.0341093) and Quantile (0.0278802) transferred poorly from the 24-frame training context to a 16-frame input. They mislabeled 174 and 264 of 480 familiar A episodes respectively. The development threshold of 0.125 passed the new stream.

## vm-00301 · The age of a prediction check

[Report](../00301-window/README.md). `window_inputs.py` predicts observations 25–32 with either 16 or 24 prior images. `window_run.py` separates a write decision on a completed example from a visual lookup with the last 24 observations. `window_check.py` recounts all phases and matches the Early assignments to Maximum. `window_media.py` illustrates paired histories on seed 315. Set CAL, PRIOR and PARENT to vm-00300, vm-00299 and vm-00290. Use the vm-00243 tape with the original vision and predictor.

Keep the probe length consistent with the error estimate. Full passed all 18 allocation schedules. The 16-frame versions each passed six. Even Full marked seven aligned A episodes unfamiliar and sent them to the D slot, a risk with learning enabled.

## vm-00302 · A-first test of writer margins

[Report](../00302-reorder/README.md). `reorder_train.py` uses the vm-00285 writer rules on the vm-00293 stream. Three chooses the lowest observed prediction error. Quarter and Half require a reduction greater than 25% and 50% respectively to change writers. `reorder_eval.py` always uses the lowest-error suffix prediction independently at test time.

The margins cut 66 writer changes to seven and three. Mean joint at the last four visit ends was 86.74%, 86.22% and 86.36%. All passed 30/30 required readings. Neither margin improved mean joint by ten points. In both margin runs the first D episode cut the first copy's A score from 88.83% to 6.42%. A spare preserved the aggregate score. Check individual copies as well as the independent readout.

## vm-00303 · Seven votes before a write

[Report](../00303-consensus/README.md). `consensus_inputs.py` compares the frozen 24-to-8 error with the vm-00300 maximum at seven successive offsets. Single uses the first vote and Seven requires four. Both packed models start updating at frame 38 and take 463 updates per episode. Auto selects among all three slots by error on observed frames 17–24.

On the aligned D, Discs, A, D stream the first vote sent seven A episodes to D's slot. The first such episode dropped joint from 86.58% to 9.25%. Seven kept all A episodes together and passed 52/52 readings from 24k, versus 32/52 for Single. The extra 9,792 frozen probes may be avoidable. Every later offset alone agreed with the majority on this stream.

## vm-00304 · Learning after correcting the writer

[Report](../00304-reassign/README.md). `reassign_run.py` reuses Guard from vm-00297 All. Patch changes 777 pure A examples with boundary information. Radius changes these and 8,406 mixed examples without that information. The open visual lookup is fixed. `reassign_check.py` compares the common prefixes and replays the first disagreements.

By 6k the only difference in Guard and Patch assignments was 522 A examples sent to D. Correcting these raised joint from 47.35% to 83.65%. Radius reached 84.01% there. Its gain across the three late readings was 1.59 points over Guard, below two. This assumes mature centers and an existing D slot.

## vm-00305 · Clock and allocation failures

[Report](../00305-tempo/README.md). `tempo_inputs.py` draws paired display timings on separate orbits and caches the seven overlapping votes. `tempo_run.py` compares all offsets and their majority at frame 38. `tempo_check.py` reconstructs every observation and choice. `tempo_media.py` separates mark from assignment errors. Set PRIOR to vm-00303, CAL to vm-00300 and PARENT to vm-00290.

At six and eight frames the majority treated all 1,568 A examples as unfamiliar. At seven frames every majority mark was right but the policy passed 28/48 orders with starting phases. A low second cosine can spend an extra slot within A before motion or D arrives.

## vm-00306 · No supplied boundaries

[Report](../00306-unbroken/README.md). `unbroken_inputs.py` builds a circular cache for two orders of a single 48k stream, including four-frame codes and scores. `unbroken_run.py` selects writers and scores them at the update tick from frame 38. `unbroken_check.py` reproduces inputs and paths. `unbroken_media.py` shows the active slot, window purity and 120-tick history ribbons at the first motion entry.

Delay is measured eight ticks later than in vm-00298. Radius retained all pure assignments. Last started a run of eight correct choices within 31 ticks on every switch but identified just four or five of 7,504 pure motion windows. Check sustained routing through each visit. The reference uses mature centers and the three other methods start empty.

## vm-00307 · Count requests for a new slot

[Report](../00307-patience/README.md). `patience_run.py` delays recruitment and updates the existing winner during the wait. The count resets when an existing slot wins directly. `patience_check.py` reconstructs the earlier baseline and checks all deferred and accepted choices. `patience_media.py` separates the first mixed recovery from sustained hits after the motion onset. PRIOR is vm-00306.

Sixteen requests passed only with D first. A-first gave the third slot 61 mixed examples and zero pure ones. At 32 the 12 consecutive errors were all held choices on the first motion visit. At one and eight requests the early recoveries occurred on mixed examples and masked poor pure accuracy.

## vm-00308 · Provisional assignments

[Report](../00308-probation/README.md). `probation_run.py` activates a temporary writer at a request but withholds updates to key sums and counts until the 32nd consecutive request. Predictions remain frozen. The output `held` records these temporary assignments in Provisional and deferred openings in the delay controls. `probation_check.py` verifies every path. `probation_media.py` shows the distinction between activation and commitment. PRIOR is vm-00306, DELAY vm-00307.

Both Provisional and a shorter delay of 24 passed in both orders. The longest pure error run fell from 12 to one for Provisional. All 62 provisional assignments per order led to a permanent slot. If requests end early, real learning would leave changes to the tentative slot.

## vm-00309 · Fresh continuous starts

[Report](../00309-entry/README.md). `entry_inputs.py` uses the seed and interruption options of `unbroken_inputs.py`. `entry_run.py` tests the 48k stream from A, D and motion, then repeats A with a one-action D interruption. `entry_check.py` verifies the changed prefix and every assignment. `entry_media.py` pairs the altered and original frames. The fourth order overlays the first 2,500 frames in `pulse.npz`. The original order is the one in `frames.npy`.

Wait24 and Provisional passed every start. Provisional missed seven pure motion examples per pass and retained every pure letter assignment. Its ten provisional assignments on ticks 143–152 of the stress case were abandoned. A real update during those ticks would remain in the later D slot.

## vm-00310 · Train the uninterrupted stream

[Report](../00310-ongoing/README.md). `ongoing_train.py` reconstructs the sums and counts for each prefix of vm-00309's A-first run. All 47,963 decisions lead to private updates, even during provisional use. The summary calls the visual lookup auto and the error-based reader suffix. In test files these are Key and Auto.

All three policies missed the primary goal. With One the visual reader lost motion and the suffix reader found it in the same slot as A, passing at 24k, 36k and 48k. Provisional assigned all pure D correctly, but gave its D writer 3,164 mixed examples too. Its D score was 78.00% at 24k and 77.69% at 48k by either readout.

## vm-00311 · Retime the familiarity probe

[Report](../00311-retime/README.md). `retime_inputs.exposure` returns the last five runs of identical images with three complete inner durations of at least four. Their representatives occupy 6, 7, 7, 7 and 5 frames or we keep the real last 32. `retime_run` crosses the two clocks with one or two requests before storing a routing key. Use the vm-00305 observations and keep their original keys.

Retiming eliminated all 1,919 changed speed false alarms. Retime Two passed 48/48 original and 70/126 changed tests. In 12 failures the assignments were perfect and the open lookup failed. Distinguish retrospective recognition from real-time prediction. The rule assumes exact repeated pixels and the training cadence.

## vm-00312 · Match the writer key to the observed forecast

[Report](../00312-aligned/README.md). `aligned_inputs.py` chooses the existing 24-frame retimed predictor input as the source of the writer key if eligible. Otherwise keep the ordinary first 24 frames. `aligned_run.py` compares both against the exact same familiarity marks. Open lookup sees raw 24-frame histories. Set TEMPO to vm-00305 and PRIOR to vm-00311.

This raised changed speed passes from 70/126 to 126/126 on both sets. The fresh writer had zero mistakes. The earlier boards still had 116 isolated A errors across the original and changed schedules. Check this in continuous time before using it as a training rule. It assumes exact repeated pictures and a known display cadence.

## vm-00313 · Display jitter and continuous switching

[Report](../00313-drift/README.md). `drift_inputs.py` changes the durations of the same boards from vm-00309, retaining total time and all motion frames. It shares one frozen forecast for each repeated tuple of five source indices. `drift_run.py` applies Probe to the familiarity signal only and Aligned to the writer key as well. Base both on the most recent 38 frames. Keep the real last 32 frames for scoring assignments and the actual first 24 of those for Live and Probe keys.

A-first jitter mistakes fell from 13,305 to 10 of 42,693 pure windows with Probe and seven with Aligned. Both passed all starts. The simpler Probe meets the criterion here. Keep Aligned in mind for independent episodes. No weights changed in this comparison.

## vm-00314 · Which updates to suppress

[Report](../00314-selective/README.md). `ongoing_train.fit` accepts a boolean keep vector. All routing statistics and choices remain in selection.npz. Training logs use sentinel index 3 (real slot indices 0–2) and costs −1 on skipped updates and advance no optimizer clocks. `selective_train.py` compares drops based on true transitions with random drops matched per writer between every saved state. Use vm-00310 as CONTROL.

Both new runs kept 42,693 updates. Pure needed hidden labels but passed from 12k. At 48k it reached 89.22% D, with 97.93% of its errors on the first visible frame. Matched required future counts and fell to 75.05% D. The ordinary online learner needs a causal substitute.

## vm-00315 · Wait for agreement before learning

[Report](../00315-steady/README.md). `steady_train.steady` retains an update when all available proposals in the latest 32 agree. A change pauses writes for 31 ticks, with no pause at startup. Proposals and evaluation reads continue. Matched is a diagnostic that knows future counts per slot and checkpoint interval.

Steady trained on 42,168 examples and averaged 87.45% D over 24k, 36k and 48k. It beat All by 9.55 points and Matched by 5.24 on the first recording. It removed all seven wrong pure writes and 4,730 of 5,270 mixed ones but lagged at 6k. The first visible age accounted for 1,641 of 1,713 D errors at 48k.

## vm-00316 · Same pause, second recording

[Report](../00316-second-stream/README.md) · [Overnight findings](../00316-second-stream/OVERNIGHT.md). Use the vm-00306 stream (321) and vm-00308 A-first Provisional trace with the unchanged vm-00315 pause. Both arms ran on the 3090. Seed 324 used a 4090. Both started from the original vm-00241 checkpoint.

Steady first passed all floors at 24k and held at 36k and 48k, gaining 19.80 points on mean late D versus All. On seed 324 the gain was 9.55. The second recording was used in routing development. It had no matched random control. At 48k the latest board's first frame accounted for 1,680 of 1,780 D errors. Test long absences before concluding that pausing preserves the skill.

## vm-00317 · Retention during an absence

[Report](../00317-absence/README.md). Resume vm-00315 Steady including the final 31 frames and writer proposals, visual sums, familiarity counts, private values, moments and clocks. Use the last vm-00309 Discs frames, the vm-00300 threshold and the vm-00290 open keys. The continuation in `absence_inputs.py` uses seed 332 and 80 blocks of 2,500 A and 500 motion frames. `absence_route.py` uses the committed router throughout. The gap's first possible write has no warm-up delay. `absence_check.py` reconstructs the decisions and supports optional CPU prechecks with `--cache` and `--ticks`. Production tests leave the learner untouched.

After 240,000 ticks without D, a 31-tick pause on writer changes preserved 88.05% D by blocking all 4,776 proposed writes to its slot. Continuous learning ended at 0.98% D. After 6k ticks all 101 writes to D under continuous learning had mixed worlds. Directly reading that slot confirmed damage. Only slot two was eligible for unfamiliar examples. No run of those lasted the 32 ticks needed to resume updates. This tests isolation and leaves long runs of unfamiliar examples open.

## vm-00318 · Competition from another substitution rule

[Report](../00318-competition/README.md). The shared continuation code in `absence_inputs.py` and `absence_train.py` accepts the new seed, schedule and checkpoint. `competition_inputs.py` uses seed 333 and the first substitution cycle that differs from D at every letter. `competition_route.py` continues the original router, while `competition_eval.py` and `competition_check.py` use all 14,336 matched open +7 letters to score D, E, both and E answers on D histories. The last-frame boards coincide. The seven ages include the first frame after a change.

A fourth letter rule E took over D’s slot. After 469 updates D fell from 88.05% to 6.45% despite correct retrieval on every D history. At 48k E scored 89.35%, D 1.97% and both 1.26%. The 31-tick pause protects against short runs of unfamiliarity. Here every proposal was unfamiliar, so learning reached D’s slot on 47,969 ticks. The 95 later board changes never restarted the pause. This pilot tests a deliberately incompatible rule, with a separate continuation planned for the existing court.

## vm-00319 · Breakout joins three occupied slots

[Report](../00319-breakout/README.md). Resume vm-00317 Steady at 240k independently of vm-00318. The watched court from `fourth_inputs.py` uses seed 334. `fourth_route.py` reuses the same writer and adds a visual test lookup for Breakout. `fourth_eval.py` uses the 1,024 open regular starts at +8. The 1,005 eligible ball and 1,024 paddle positions include misses. It also measures last-frame copying. `fourth_check.py --replay` adds a 1,000-tick optimizer verification to the independent recount. The score files label the visual reader Key and the observed-error reader Auto. The summary uses auto for visual and suffix for observed error.

Watching Breakout for 48k ticks reduced D from 88.05% to 6.70%. The model predicted 75.29% of paddles and 0 of 1,005 balls within two pixels at +8. The first mixed window updated Discs. The next 31 ticks were skipped and all further 47,968 updates went to D’s slot. D was already at 11.35% before visual lookup switched to A. Forcing D at 48k gave just 2.92%. Even with the learned slot selected, the ball was undetected 978 times. The report reproduces the additional comparison with the original D center. All single-world Breakout windows scored below 0.116 cosine, while all open D keys scored above 0.952. The existing 0.5 gate only recruits when a slot is free.

## vm-00320 · What if a full router can decline?

[Report](../00320-veto/README.md). The writer in `veto_route.py` returns 255 if the best familiarity-compatible cosine falls below 0.5. That breaks the run of 32 proposals and does not move the center. In `veto_train.py` the actual update log uses the slot count for skips. The reader still chooses a predictor. `veto_eval.py` caches each distinct set of private values once in forecasts/ and evaluates visual (Key), observed error (Auto) and forced reads. `veto_check.py` independently verifies the stream, writes and open scores. Use `make test run` with the vm-00319 archive.

A full router that could refuse mismatches held D at 88.05% but rejected all 47,999 subsequent Breakout windows. Paddle accuracy stayed at 1.86%. The only update went to Discs on the first mixed window. The known-stream diagnostic on vm-00309 is static, so its high admission rates do not measure correct routing or continual learning.

## vm-00321 · A spare slot for Breakout

[Report](../00321-vacant/README.md). The provisional spare inherits the vm-00241 state and stores the first key only on request 32. Use vacant_route.py and vacant_train.py, then veto_eval.py, vacant_check.py and vacant_media.py. A spare slot recruited on tick 33 held D at 88.05% and learned the Breakout paddle (73.34% at 48k). It hit zero of 1,005 balls at 48k. All three earlier slots and their optimizer states matched vm-00320 at every checkpoint. Only a single mixed update reached Discs, followed by 31 pending requests and 47,968 updates to the spare. Still one shared Transformer. This increased capacity by 15,808 values plus state. It leaves the full-bank problem open.

## vm-00322 · Which half should stay fixed?

[Report](../00322-synapse/README.md). The mask ranks inherited change from vm-00241 times the square root of Adam v within each private tensor. synapse_train.py restores protected values and moments after each update. The stream is locked to vm-00318 and can only train slot 2. synapse_eval.py scores each distinct vector once and can reuse saved visual routes. Freezing the highest-ranked half of D’s private weights left 4.23% D after 6k ticks on E, compared with 4.45% for a random half. Both learned E. At 6k Ranked returned E answers on 10,975 of 14,336 D positions. This is a negative result for this proxy, fraction and one shuffle.

## vm-00323 · Can the router refuse similar letters?

[Report](../00323-bound/README.md). bound_route.py raises the minimum match for high-error histories once the best compatible center has 32 keys. Its norm divided by count is the assigned keys’ mean cosine to the center. bound_diagnostic.py checks static admission separately. A cutoff based on a slot’s average similarity protected D at 88.05% on a new letter rule. It refused all 6,000 windows and left E at 6.30%. On prior training windows minimum D similarity was 0.9477 and maximum E 0.8005. The opening center gave 0.8329. This is an exploratory separation on recordings we inspected. The gate alone does not teach the new rule.

## vm-00324 · When the spare becomes too selective

[Report](../00324-reserve/README.md). The Spare arm in bound_route.py creates a fourth private vector with its first accepted key after 32 consecutive requests. A spare learned for 32 ticks and then its own cutoff rose above 0.98. Every E history found the new slot, but E stayed at 1.00% from tick 500 through 6k. At tick 64 the new threshold was 0.9868 and a 0.9811 similarity was refused. After tick 63 no run of proposals reached 32, although 136 further keys entered the center.

## vm-00325 · A small tolerance lets the spare learn

[Report](../00325-tolerance/README.md). Use bound_route.py and bound_check.py with --tolerance 0.05 for Spare. Each high-error slot requires at least max(0.5, norm(sum)/count − 0.05) once it holds 32 keys. The previous-writer margin stays separate. With four slots and 0.05 tolerance, the model reached 81.03% E by 3k. At 48k it held 88.05% D, 88.64% E, 83.92% paired A+D and 60.84% food. At 48k A lost 0.79 points as eight histories selected the new slot. The screen and long prefix matched. All original positions were protected, but the fourth slot adds 15,808 private values and state. A return to learning old worlds is still untested.

## vm-00326 · Which of three slots can we reuse?

[Report](../00326-retire/README.md). retire_calibration.py reproduced the last 24k ticks of vm-00317 and sampled both familiar slots on every 61st eligible schedule point, leaving 320 and 60 live comparisons. The ratio of substitute to own total losses was 1.6055 for slot 1 and 1.4564 for slot 3. On commitment retire_route.py pools familiar key sums and counts in the survivor. retire_train.py reinitializes the vacated position from vm-00241. Three occupied slots could cover four worlds when the motion slot took over A. The planned loss ratio retired the motion slot instead and failed the food criterion. The pixel-only ratio had the opposite ranking. This is an exploratory alternative identified after inspection. Three private states total 667,464 bytes excluding the common index, model and reference. Reset uses reference moments.

## vm-00327 · What breaks when all four worlds return?

[Report](../00327-return/README.md). return_inputs.py generates fresh 1k visits in a 4k cycle. The 31-frame prefix is from vm-00318. return_route.py computes both live trajectories before scoring them, using pixel-only ratios from vm-00326 to select Higher. return_train.py resumes all values, moments and clocks. On return, 19 updates spanning a D-to-E switch dropped D from 89.03% to 32.32%. Both banks still found D’s slot on every history. D had only those updates between 3k and 6k. Both arms made 224 mixed D-to-E writes and 143 E-to-A writes. The three-slot survivor learned on 11,303 pure A windows and no pure motion windows. The four-slot motion specialist had 10,981 updates on pure motion. Returning to every world creates failures that read-only probes missed.

## vm-00328 · Learn immediately and confirm later

[Report](../00328-buffer/README.md). buffer_train.Buffer learns live, snapshots every 32 consecutive updates and promotes the previous snapshot. Any interruption discards the partial and pending blocks with optimizer, leaving the stored state intact. One working model, one extra pending private record of about 185 KiB. Active readout uses live values. Delaying permanent updates by one 32-update block kept D at 89.17% and E at 88.78% at 48k with both banks. None of the 367 mixed updates survived. At tick 3020 both returned to tick 2987 after 19 mixed D updates and 13 pure. The full trajectory retained no mixed writes but also discarded 1,331 and 2,392 pure updates respectively. This is one fixed stream where transition contamination lasted less than 32 ticks. The smaller bank still has no motion learning.

## vm-00329 · Two keys can share one set of weights

[Report](../00329-twokeys/README.md). twokeys_route.py reconstructs the separate familiar sums from vm-00317 and checks their exact merger against vm-00326. Writer continuity is tested in key space before mapping to private slots [2,1,2,0] in zero-based order. Routing bytes fall from 98,352 to 65,604. No proposal or open key decision changed due to float32 on this recording. Two compact keys restored motion learning in all twelve visits while sharing one slot with A. With three slots the model reached 85.15% A+D, 89.17% D, 88.78% E and 59.03% food at 48k. With the same pending buffer, 10,752 pure A and 9,920 pure motion updates committed. D and E followed the original paths. This depends on two existing familiar keys. We still need to learn that arrangement from scratch.

## vm-00330 · Should the two keys write different layers?

[Report](../00330-contest/README.md). At merger, contest_train.py compares normalized private Adam second-moment mass per block. Slots 1 and 3 in vm-00317 give keys for A and Discs, assigned blocks 4–6 and 1–3 respectively under Ranked. Each can train 7,488 coordinates while all layers predict. Both exclude 832 interface coordinates. Splitting the six writable blocks between A and motion lost 4.65 points of mean food accuracy against unrestricted sharing. Reversing the assignment also fell short. Only the two restricted arms match on both interface and writable count. D and E followed the same trajectory as in vm-00329.

## vm-00331 · Can imagined inputs protect motion?

[Report](../00331-distill/README.md). Synthetic teacher rehearsal recovered 2.78 to 3.46 points of mean food accuracy when the router refused pure motion windows. Rolling the teacher forward fell short of the extra point required. The frozen private vector, pooled moments of old code planes and count cost 71,432 bytes. Added 1,412 auxiliary losses without an extra optimizer step. All teacher targets matched hashes after mirroring parameter flags under no_grad. The generator never saw an old example at return.

## vm-00332 · Can an empty router find four keys for three slots?

[Report](../00332-fresh/README.md). An empty router discovered four keys using three private vectors. It learned D and E and kept all four floors at every late reading. Early visual lookup missed A even when its predictor remained accurate. At 3k, 621 of 896 A histories went to D, but the first slot still scored 88.76%. Letting all private vectors predict the observed suffix gave 85.64% mean late A+D versus 77.65% by visual lookup.

## vm-00333 · Does the order or length of a visit matter?

[Report](../00333-interleave/README.md). Changing visit order cost 0.27 points of mean A+D and varying duration cost another 3.78. All three schedules passed all late floors, but no 96-tick visit retained any update. The 504-tick visit to the fifth A board also retained nothing. None of the 809 applied mixed windows reached committed weights. The controls share boards and within-world motion, with new visit lengths changing the letter cycle counts.

## vm-00334 · Let the familiar predictor handle uncertain reads

[Report](../00334-radiusread/README.md). Falling back from weak specialist matches to the familiar slot gained 3.44, 3.58 and 7.36 points of mean paired A+D across three schedules. This required no retraining or extra predictor pass. This was post hoc on vm-00332 and transferred to the training schedules of vm-00333. Fallback matched late suffix-based scores. At 6k Jitter had yet to keep a single D update and joint accuracy was only 0.13%.

## vm-00335 · Can a short visit leave a lasting update?

[Report](../00335-offset/README.md). Taking the pending copy after eight updates preserved 88 updates across 11 of 12 short visits, with zero mixed commits. Mean paired accuracy changed by +0.06 points. The original snapshot rule left all 96-tick visits without permanent updates. Offset leaves 24–55 unconfirmed changes instead of 32–63 after a full block. No accuracy advantage is established.

## vm-00336 · Can a full bank give one slot back?

[Report](../00336-cede/README.md). Giving the familiar slot back to the frozen predictor freed it for Breakout at tick 43. Only 64 pure updates survived. Paddle reached 16.41%, below copying, so the test stopped at 6k. The shared slot reverted to base and was reinitialized with its base moments for the new specialist. Frozen skills lost the ability to update. No mixed changes became permanent.

## vm-00337 · Let a clear winner learn

[Report](../00337-relative/README.md). Admitting a clear winner raised paddle accuracy from 16.41% to 71.09% at 6k with three adjustable vectors and a frozen prediction option. All five floors held through 48k. The ball still failed. The relative exception kept cosine at least 0.50 and at least twice the runner-up, with unchanged familiarity constraints. Of 47,958 pure updates, 47,904 were permanent. Four read options include the fixed base for A and Discs. No claim that these two skills can still update.

## vm-00338 · Five worlds, every direction of change

[Report](../00338-circuit/README.md). The live model cleared all five floors through 60 changes of world at late readings. The committed copy missed the paddle floor once. None of 415 mixed updates became permanent. At 40k the live and committed paddle scores were 74.02% and 68.65%. The A and Discs base remained frozen. Row 274 of the open court test repeated, so a second recount drops it from every reading.

## vm-00339 · Three changed letters and no spare slot

[Report](../00339-nearby/README.md). The full bank protected D and failed to learn a sixth rule that differs on three letters. It accepted 76 isolated histories into the D key without a single pure F update. Retaining a skill does not demonstrate acquisition. The three changed successors reveal failure even when most answers would match D.

## vm-00340 · A sixth world within the previous storage budget

[Report](../00340-repack/README.md). Reusing two idle optimizer histories paid for a sixth world. D+F on the three changed letters reached 85.86% at 6k and 85.42% at 48k. Two private predictors became read-only. At tick 44 the closest high-error key supplied the new weights and optimizer history. The next question is how to keep every specialist writable.

## vm-00341 · Four specialists take turns with two optimizer histories

[Report](../00341-resident/README.md). Four specialists took turns using two optimizer histories. Each retained 7,040 correct updates with no mixed commits. Live paddle accuracy dipped to 68.07% at 32k while committed accuracy stayed above 70%. All 28 cold starts reached promotion, so aborted attempts have unit coverage only. The six-world circuit tests a previously trained bank.

## vm-00342 · Which part of a specialist makes the next one learn faster?

[Report](../00342-inherit/README.md). A close relative learned faster with its parent’s optimizer history as well as its weights. The first paired 60% readings were 250 ticks with both, 500 with only weights and 3k from the fixed reference. Both early contrasts exceeded five points, although the first shrank to two points by 500. The contribution of the clock is unresolved.

## vm-00343 · Wait before changing a routing key

[Report](../00343-guard/README.md). Delaying routing changes removed all 302 mixed key contributions on the six-world return without changing any forecast. On arrival it blocked 76 wrong contributions to D and changed some F reads. Fresh training is required to verify the changed query decisions. The two extra sums take the older three-predictor version over the earlier storage allowance.

## vm-00344 · Protection without learning when F arrives

[Report](../00344-intact/README.md). A fresh run kept D’s key and weights exactly while refusing every F-only training update. Paired D+F remained 5.99%. Protecting memory alone did not teach the rule. Compared with immediate key updates, the reader gained three F cells and lost 137. This is verification on the original recording.

## vm-00345 · Use smaller updates when optimizer history is missing

[Report](../00345-temper/README.md). Reducing the learning rate on cold restarts raised the worst late paddle score from 68.07% to 75.88%. All four specialists kept learning and both readers cleared every late floor. The cold rate is one quarter for the whole run. Prior optimizer availability alone determines the rate. Transfer beyond the 800-tick visits is open.

## vm-00346 · The optimizer clock explains the early gain

[Report](../00346-moments/README.md). The fastest F learner copied D weights and its step counter while resetting both moments. Paired D+F first cleared 60% at tick 150. All four conditions finished at 85.83% committed. Inheriting the old counter changed the effective first step. Its norm was 3.12 times the fresh optimizer step. This new-skill test does not cover resuming an older specialist.

## vm-00347 · A shuffled prelude consumes the last specialist

[Report](../00347-decoy/README.md). A 256-tick shuffled prelude took the last specialist at tick 44. It retained 32 updates on shuffles, then trained on no F-only window. Paired D+F fell to 5.92% versus 85.86% on the clean arrival. The rule protected previous weights but spent its available capacity on random pages.

## vm-00348 · Wait for consistent evidence before recruiting

[Report](../00348-cohere/README.md). Requiring rejected observations to agree saved the last specialist for F. Nine blocks were rejected before recruitment at tick 343. D+F reached 85.94% versus 5.92% on the identical stream. Each block of 32 high rejections had to match the norm of the nearest eligible parent’s mean signature. This can reject a new but more variable world.

## vm-00349 · Unequal visits favor gentler restarts

[Report](../00349-uneven/README.md). Under 60 unequal visits the quarter rate on cold starts raised the late paddle minimum from 67.29% to 77.15%. Both readers passed every late check. No 64- or 96-tick visit retained a weight update. Five real interruptions preserved both prior histories. Live paddle averaged 79.44% versus 74.80%.

## vm-00350 · Saving a slot through 4,096 shuffled ticks

[Report](../00350-shuffles/README.md). The guard preserved the last slot through 4,096 shuffled ticks. After 6,000 F ticks paired D+F reached 85.94% versus 5.92% with immediate recruitment. All pure shuffled windows were refused. One pure F entered the D key. The F trajectory matched the shorter disturbance.

## vm-00351 · One continuous run through noise, a new rule and six returning worlds

[Report](../00351-journey/README.md). After 4,096 shuffled ticks the router learned F alongside five older skills. Paired D+F reached 80.54% in 500 F ticks and 86.09% after 60 visits. All nine late checks passed. Ball 1/1,005 at the end. 28,672 correct weight updates retained, none mixed. After recruitment no mixed key additions. Thirteen bad additions before it. Worst late paddle 77.15%.

## vm-00352 · The letter consistency test blocks motion

[Report](../00352-motiongate/README.md). The consistency test that protected against shuffled letters rejected all 187 Breakout blocks in 6k ticks. Paddle stayed at 4.59% versus 71.09% with immediate release. A separate routing check through 48k rejected all 1,499 blocks including those first 187. Training and scoring stopped at 6k. The comparison used the vm-00337 arrival.

## vm-00353 · Distance from familiar keys lets motion through

[Report](../00353-isolate/README.md). Requiring strong separation from all old keys as an alternative to letter consistency let Breakout enter at tick 75. Paddle reached 71.09% at 6k and the late minimum was 70.70%. Ball prediction failed. The known motion run retained 47,872 Breakout updates. All 11 mixed E steps rolled back. The letter comparisons checked decisions only.

## vm-00354 · Short visits can leave eight permanent updates

[Report](../00354-shortstay/README.md). Earlier first confirmation kept eight updates in each of four 96-tick visits. None survived at 64 ticks. Mean live paddle changed by just +0.03 points. 28,320 correct steps kept. No mixed step retained. Evictions rose from 16 to 19. All six late floors held for both readers.

## vm-00355 · The router spent its motion slot sooner on shuffled frames

[Report](../00355-scramble/README.md). Chronological Breakout got a slot at tick 75. Shuffling the identical images got one at 43. Distance from old keys can make disorder look like a stronger candidate. Only two original adjacencies survived. The router would confirm 3,648 shuffled steps. Decision test only.

## vm-00356 · Local continuity works until entire clips are shuffled

[Report](../00356-smooth/README.md). Local continuity stopped all 127 individually shuffled blocks. A shuffle of eight-frame groups got the slot at 75, just like the real movie. The groups preserved 3,584 adjacent steps. Ordered decisions were unchanged. No training.

## vm-00357 · Protecting the old keys before recruitment

[Report](../00357-presplit/README.md). One temporary sum protected the keys before recruitment. It removed 13 unsafe additions on the combined recording and 563 on a familiar circuit. The old keys still adapted. No changed writers. All combined open lookups unchanged. On the familiar circuit 14 supplemental F lookups changed. No new training.

## vm-00358 · The largest jump caught the first scramble but missed a later one

[Report](../00358-peak/README.md). The largest one-tick jump delayed a false release on shuffled eight-frame clips from 75 to 2,859. Ordered still released at 75. Individually shuffled frames never released. Three small clip joins passed in one window. The router would confirm 1,184 shuffled updates. No training.

## vm-00359 · A second block separated ordered motion from shuffled clips

[Report](../00359-twice/README.md). Two consecutive qualifying blocks allocated the motion slot at tick 107 and withheld it across both 4,096-frame permutations. The shuffled clip block at 2,859 failed to repeat at 2,891. Ordered paid 32 ticks. Allocation only, with learning still to test.

## vm-00360 · Motion can be learned after refusal, with a long wait

[Report](../00360-recover/README.md). After 4,096 shuffled frames, the router waited 1,067 ordered ticks. Paddle recovered to 71.09% live and 71.00% committed. The 500-tick deadline failed. All 4,896 retained writes were correct. Eleven mixed signatures remained in the E key. Zero ball hits at the end.

## vm-00361 · A less restrictive motion test admitted all eight arrivals at tick 107

[Report](../00361-arrivals/README.md). Relaxing one motion threshold admitted all eight ordered arrivals at tick 107. The original passed seven of eight by 500. Neither allocated a slot on shuffled clips. The median wait fell from 283 to 107. Fourteen shuffled blocks qualified alone, none in consecutive pairs. No training.

## vm-00362 · Earlier motion learning after a shuffled movie

[Report](../00362-sooner/README.md). On the same shuffled-to-ordered movie, Breakout training began at ordered tick 683 instead of 1,067. Paddle reached 71.58%, but the 500-tick target and ball prediction still failed. 4,096 shuffled and 6,000 ordered ticks. No shuffled or mixed weight update retained. Paddle +6.54 points early, +0.49 at the end. Ball 0/1,005. [Summary of all 43 full-router experiments](../00362-sooner/SESSION.md).

## vm-00363 · Learning a seventh world by giving up one optimizer history

[Report](../00363-seventh/README.md). The [plan](../tasks/00378-seventh.md) continues Journey at 52,596 with G, which changes three D transitions disjoint from F. Full vs Trade, seed 378, 6,000 G ticks after vm-00351. Trade recruited at 77, confirmed at 140 and retained 4,992 updates. D+G 88.24% vs 5.32%, F+G 87.41%, D+F 86.24%. Single-rule board resets still entered 31 retained windows. Run `make test run CARD=1` in a fresh output folder with the five archives listed in the report. `seventh_inputs.py` drops the twelve alignment frames. `seventh_route.py` reuses the idle guard sum and reserves slot 5 for the reference or idle writer, leaving 4 for a new private vector. Keep the new sum in float32 even with double precision incoming features. `seventh_train.py` resumes a live cold run and contracts two histories to one at recruitment. It charged 573,696 bytes after the trade against the same 634,624-byte persistent array limit. `seventh_eval.py` appends the fixed reference after the actual private vectors on each read. `seventh_check.py --replay` audits optimization separately from training. The final D+G and D+F comparisons use different sets of 2,688 disputed cells. `seventh_media.py` shows those sets on the matched grids. No older world returned during this screen.

## vm-00364 · Seven worlds return with one saved optimizer history

[Report](../00364-sevenback/README.md). The [plan](../tasks/00379-sevenback.md) continues vm-00363 Trade. One vs Keep, seed 379, 48k ticks over 84 unequal visits. Late minimum live paddle 76.66% vs 68.36%. All 699 mixed updates rolled back. First new confirmation after 120–124 ticks on 50 visits, none on ten shorter trainable visits. Use `make test run CARD=1` with a fresh OUT. `sevenback_inputs.py` generates a balanced schedule and `sevenback_route.py` carries the final 31 real frames' context and open G streak. `sevenback_train.py` keeps one saved history or retains all earned histories in the larger control. It confirms 32 inherited G steps at tick 7. Assign credit by source time when checking contamination. `sevenback_eval.py` scores the selected predictor per world and stores lossless pixel deltas to the opening images. `sevenback_visits.py` records 84 visits per policy. `sevenback_check.py --replay` independently reconstructs all decisions and scores, and checks optimizer arithmetic through 6k. `sevenback_media.py` shows the short and longer G returns and the comparison. The smaller policy uses 573,696 persistent specialist bytes against 1,079,552 at peak for Keep. The reduced rate applied to 30,116 updates versus 3,135. Use a matched rate control to separate momentum retention and update size.

## vm-00365 · Which mattered more on return, optimizer history or learning rate?

[Report](../00365-ratepair/README.md). The [plan](../tasks/00380-ratepair.md) adds one run on the verified vm-00364 stream, with unchanged specialist access and no training replay. Matched vs One at identical rates, −0.29 points on mean live paddle exits. Matched vs Keep with the same history policy, +3.46 live and +5.30 confirmed. No incorrect permanent updates. Seed 379. Use `make test run CARD=1` with a new OUT. In `ratepair_train.py`, an uninterrupted run uses quarter rate if its writer differs from the last to confirm work. This decision is independent of the availability of saved moments. Of 30,116 quarter-rate steps, 26,981 came in runs that started with a saved history. The first changed rate vs Keep came at tick 3,365. `ratepair_eval.py` scores both live and confirmed predictions. `ratepair_check.py` checks all rate and access decisions, reconstructs the first 6k ticks of optimizer arithmetic and pairs the 84 visits across three policies. `ratepair_media.py` shows what survives rollback. At 30,775 Matched and Keep tied at 79.39% live paddle, yet confirmed only 78.03% and 68.36% respectively. All 33 returns exactly preserved the preceding confirmed paddle weights. One is the only policy here within the 634,624-byte specialist budget. Short visits still need safer, earlier confirmation.

## vm-00366 · What survives a 96-tick visit?

[Report](../00366-firstfour/README.md). The [plan](../tasks/00381-firstfour.md) changes the first block of each new writer run after the vm-00363 Trade checkpoint. First confirmed at ticks 92–96 vs 120–124 for One. All five adjustable worlds kept four updates on a 96-tick visit. Three improved and two declined on return, averaging −0.028 points. All 699 mixed updates rolled back. Use `make test run CARD=1` with a fresh OUT. `firstfour_route.py` recomputes the vm-00364 stream with feedback into the keys and stops before training if a mixed or incorrect contribution would be retained. `firstfour_train.py` uses one optimizer history and preserves the inherited G cadence. New runs close blocks at 4, 36, 68 and so on. A change at visit 52 evicts F's history and reduces its rate for 145 writes. `firstfour_eval.py` pairs each specialist's own score and confirmed vector at the short exit with the next entry. D's paired result also depends on G. `firstfour_check.py` verifies all decisions and scores and reconstructs optimizer arithmetic through tick 6,000. `firstfour_media.py` shows the update timing and forecasts. Test repeated short visits to a partially learned rule to measure accumulation.

## vm-00367 · Five competing Transformers keep two skills and acquire a third

[Report](../00367-five/README.md). Five copies of vm-00241 at 960k, same optimizer states and frozen vision. Rank by observed suffix error at episode starts. Greedy had 52 within-visit writer changes, Quarter none. At 84k D remained 88.39% and 88.29% before returning. Both winners had forgotten A. Distinguish trained alternatives from untouched backups and test the original writer separately.

## vm-00368 · Starting with the unknown rule leaves its specialist intact for 60,000 ticks

[Report](../00368-dstart/README.md). Same episodes and hardware as vm-00367, first visits reversed. D took T1 immediately. With T1 busy, all 22,512 initial A loss pairs and four corresponding rows matched the earlier order one position over. D stayed unchanged until return. The order and duration of absence changed together.

## vm-00369 · A large prediction error can protect the Transformer that learned A

[Report](../00369-threeskills/README.md). One opening surprise exceeded three times the proposed writer's previous mean after at least 32 episodes. It reassigned D to unused T2 even though T1 won on raw error. The 25% margin then kept T2 on Discs despite a 23.76% improvement available elsewhere. Test longer absence and sensitivity to this threshold.

## vm-00370 · D survives 252,000 ticks away while motion erodes the A backups

[Report](../00370-fivegap/README.md). Within the 3090 run, Greedy went from four A models to one by the end of Discs. Quarter assigned 314 and 165 of 480 motion episodes to T2 and T3. T4 with one and T5 with zero gave all A predictions at 288k. Compare duration inside this run as the short run used a different card.

## vm-00371 · Five different starting checkpoints still produce a D specialist

[Report](../00371-distinctfive/README.md). Different points along the same vm-00241 trajectory. T5 learned D in both arms, while all four other models retained A. Greedy kept its most-used A writer above 87% until A practice resumed. Quarter switched too late for that writer. Both D specialists fell below the food floor eventually.

## vm-00372 · Accurate live forecasts can conceal severe loss of an old skill

[Report](../00372-livefive/README.md). Every 16 ticks all five issue a 24-to-8 forecast, scored on arrival before choosing the current writer. Seed 324. There were 5,270 mixed training windows. Greedy T3 went from 86.80% D to zero with 1,955 pure D writes and 125 mixed windows. Pure live forecasts and final scores are insufficient retention tests.

## vm-00373 · A stable three-model assignment emerges on a second recording

[Report](../00373-liveagain/README.md). Same live procedure as vm-00372. A stable mapping eventually emerged on one recording, with T3 recovering A after falling to 12.07%. No individual kept A throughout. Quarter had 164 switches on both streams, with different failures. Only Greedy on seed 321 passed all scheduled requirements.

## vm-00374 · A smaller switching margin spared the D model but cost the original A specialist

[Report](../00374-alarmgap/README.md). The same alarm assigned new D to T2 in both arms. T3 offered a 23.76% improvement on Discs. Only Ten switched. Quarter first lost D at 96k. Ten first lost A on T1 at 240k but T5 already covered A. Two similar final joint scores hid different types of forgetting.

## vm-00375 · A pause after a handoff skips mixed windows but still loses skills

[Report](../00375-livepause/README.md). The writer can stay in place through a change. Waiting until the decision changes can also miss the damaging updates. Both policies continued to make every forecast. The first skips were at 48 and 624.

## vm-00376 · Pausing after a large error protected the bank on one recording

[Report](../00376-livecool/README.md). Both policies skipped mostly windows across a change. Quarter skipped 1,925 mixed and 140 pure updates. T3 recovered A after dropping to 52.23%. T3, T1 and T5 could cover the three skills across the final checks. The threshold 0.10 was chosen using this stream.

## vm-00377 · One update per decision preserved A while a different model learned D

[Report](../00377-liveonce/README.md). First D score above 80% moved to 6k. Live D fell by about four points. Greedy had five fixed late trios and Quarter nine. The change reduces training by 93.75% and aligns the examples with the causal routing evidence, so test timing separately.

## vm-00378 · Random writers lost A even with an error-based reader

[Report](../00378-blindfive/README.md). Full-rate updates on the seed 324 movie. The best individual A accuracy at 6k was 6.44% or 6.29%. Neither arm had three qualifying models at any reading. The vm-00372 competing controls also missed some open requirements. One sequence cannot estimate the average effect of random assignment.

## vm-00379 · A loss-triggered pause and switching margin worked on both recordings

[Report](../00379-coolagain/README.md). T1 took all pure D updates in both arms. Quarter T3, T4 and T5 each retained A and never received a pure D or Discs update. The pause hurt Greedy relative to the full-rate control. The recordings share a generator and open probes.

## vm-00380 · On a new recording, a short pause protected A while another model learned D

[Report](../00380-freshfive/README.md). The pause skipped 1,940 mixed and 258 pure updates, with a significant early acquisition cost. D only just cleared 80% at 24k. Both treatments passed every late check and had similar live letter accuracy. This third movie shares the same generator and open probes.

## vm-00381 · One update per forecast transferred with a switching margin

[Report](../00381-onceagain/README.md). Both policies used 2,999 gradients. Quarter reached 80% D only by 12k. Its T3, T4 and T5 all kept A above 86% despite very different update counts. The single Greedy group failure occurred at 24k and reflected which model supplied the answer.

## vm-00382 · Delaying a sparse update by eight ticks still preserved the skills

[Report](../00382-lateonce/README.md). Only the final training window had the same timing as the immediate control. The budget result is more robust than the identity of the winning expert on this movie. Both schedules still train at a fixed phase relative to choices.

## vm-00383 · One update per decision and a switching margin passed all three streams

[Report](../00383-oncefresh/README.md). The same model indices retained A on all three streams, while T2 lost A and learned D. All start from identical copies, use lowest-index ties and begin with A. The pause after high loss also passed all three with better live D on this recording. The generalization check is limited to the same generator.

## vm-00384 · The same sparse examples failed with random assignment

[Report](../00384-blindonce/README.md). Same seed 324 stream and model starts. Sparse random assignment sent at most 351 pure D updates to any single predictor, compared with 1,093 on T2 for Quarter. The full-rate random controls also failed, though they acquired D faster. One random sequence per policy.

## vm-00385 · Consecutive eight-frame forecasts improved early D prediction on one recording

[Report](../00385-strideeight/README.md). Across matched forecast times every measured image error improved. This roughly doubles both gradient and routing cost relative to the previous sparse schedule. Check the early A dip on additional streams.

## vm-00386 · A lower hurdle for unused challengers preserved both original letter specialists

[Report](../00386-sparegap/README.md). On the same known-start schedule as vm-00374, the unused T3 improved error by 23.76% and took over on Discs in both policies. The letter specialists stayed unchanged through the long gap. This is protection by routing on one familiar recording. All unused copies were eventually consumed.

## vm-00387 · One of five Transformers learned D while three kept A

[Report](../00387-fiveatlas/README.md). The comparison includes 606 open readings, live forecasts, all assignments and the 240k absence. The sparse policy switched writers only 29 times in 7,508 consecutive pairs fully within one visit. Repeating four full tagged studies reproduced their outputs. These comparisons reuse the same pretraining and open questions.

## vm-00388 · Choosing by pixel error recovered a narrow miss on A

[Report](../00388-readfive/README.md). Reusing the three recordings from vm-00377, vm-00381 and vm-00383 held all learning fixed. Pixels redirected 36 histories to T4 on recording 321. All runs passed with that reader. Latent alone passed four. Every late check had a perfect individual predictor for each rule at display age four. At age zero even the best single model averaged below 19% on each rule. The full interactive comparison of training policies is in vm-00387.

## vm-00389 · World changes touched 11% of forecasts and accounted for 35% of pixel error

[Report](../00389-livecost/README.md). Mean error per clip was highest when the targets included a change. When a change occurred during the input and targets stayed in one visit, a different trained predictor often had much lower error. Timeliness of feedback is worth testing.

## vm-00390 · Fresh feedback halved the error after a world change in the inputs

[Report](../00390-lagfive/README.md). Training and forecast times stayed fixed. Almost all savings came from changes during the observed history. Changes during the targets were still difficult. Test scoring every eight ticks while training every 16 on a longer recording beginning with D.

## vm-00391 · Four of ten Transformers took most of the training

[Report](../00391-tencontest/README.md). Use tencontest.py for two active predictors, one read-only challenger every 16 ticks and private AdamW clocks. tencontest_scores.py checks the smallest group covering every late window. tencontest_media.py generates an offline decision timeline and open image comparisons. T4/T6 repeatedly passed on A, T8/T10 on the ball. A fifth model, T9, was needed for 95% coverage in every late window. The final pair scored 5.48% on letters, but choosing by observed suffix error among ten gave 75.08%. All six late snapshots follow Breakout. Include other phases before drawing retention conclusions, and examine false detections alongside hit rates.

## vm-00392 · One future frame per grid improved letter prediction

[Report](../00392-cliptime/README.md). Use cliptime.py to expand the future time positions in the T4 predictor while keeping the same 24 observed frames and frozen vm-00222 vision. Each arm continued for 24k A ticks. Across six late checks, one frame per grid improved +7 on the three boundary views from 67.99% to 89.19%, with 99.99% on steady views. Two frames solved much of the first-view problem but shifted errors to view seven and reduced perfect boards. One frame takes 32 KiB of forecast codes instead of 8 KiB and adds computation. The first view remains difficult. This single run says nothing about motion or retention in other worlds.

## vm-00393 · Can two Transformers divide a forecast by region?

[Report](../00393-patchvote/README.md). Use patchvote.py to test ten frozen Transformers on frames 17–24 after seeing the first 16. The two best by whole-image error compete on 8 × 8 or 16 × 16 tiles, with a fixed map over all eight future steps. The runner-up won a third of letter patches and almost half of motion patches. None of the spatial methods met the planned two-point gain with four wins in six checks on letters, food or ball. Blending by global error helped letters but lost 5.01 points on ball. Letting all ten compete per patch hurt every skill. The map might lag moving objects. This test did not train local experts or reproduce the live pair.

## vm-00394 · Does finer future timing help moving objects?

[Report](../00394-motiontime/README.md). Use motiontime.py for 24k continuations on the Discs and Breakout streams. The original T8 and T10 see identical inputs under both output formats. motiontime_scores.py checks exact object counts, recording splits and misses. One frame per grid gave lower pixel MAE at every horizon, yet lost on both primary measures at every late check. The one-frame round trip preserved all food targets but only 87.16% of the balls. Ball prediction already dropped to zero after conversion. This is a test of adapting the original model to new packing, with no conclusion about training from scratch.

## vm-00395 · Does a patch winner move with the object?

[Report](../00395-driftmap/README.md). Use driftmap.py with the authenticated vm-00393 archive to move each tile's model ID according to similarity between frames 16 and 24. The original two forecasts stay fixed. Where intensity and model choice both changed, the transported assignment picked the closer forecast 54.65% of the time on letters, 54.09% on Discs and 51.04% on Breakout. Across all pixels whose true intensity changed by at least 16 levels, Drift lowered MSE versus Hard in every world, while Whole still had the lowest MSE. These are six checks of one frozen run. A shuffled displacement control could separate directional evidence from moving the map at all.

## vm-00396 · Do predictors benefit from learning more on the patches they win?

[Report](../00396-patchlearn/README.md). Use patchlearn.py for the fixed pair T8 and T10. After both have predicted, the lower-error model on each 8 × 8 tile gets three times the weight of a loss within its own objective. Normalize separately per predictor and average 2 × 2 tiles to weight the code loss. Training was separate per world. Local Hard reached 25.64% on the ball against 22.85% for Uniform Hard and 23.58% for Uniform Whole. Local Whole reached 26.00%, and Local T10 alone reached 28.09% as a diagnostic. Food changed by 0.29 points under Hard. The gain supports weighting training on Breakout, with little evidence to favor assembling images by tile. This one sequence does not test retention.

## vm-00397 · Does the right training weight need to land on the right patch?

[Report](../00397-tilemix/README.md). Use tilemix.py with study 397 and the authenticated vm-00396 logs. The control preserves the exact multiset of both models' weights on each step and redistributes it across 64 tiles. The original placement raised ball accuracy by 2.19 points over shuffled placement using the same fixed patch selector. It also helped T10 alone. Discs failed the two-point test. The shuffle changes spatial correlations and the distribution after latent pooling. A spatial shift control could preserve more of that structure.

## vm-00398 · Does stronger competition improve motion prediction?

[Report](../00398-tileratio/README.md). Use tilemix.py with study 398 and vm-00396 controls. At 100/0 a model that loses everywhere would skip the entire update, including its AdamW clock. Neither model missed an update. T10 alone reached 32.22% ball accuracy. On Discs both predictors deteriorated, and the combined 5.44% food score fell below either individual score. Stronger competition passed the planned tests for Breakout only. Inspect forecast disagreement and boundaries before increasing competition in a shared system.

## vm-00399 · Do competitive updates preserve skills when worlds alternate?

[Report](../00399-tilelife/README.md). Use tilelife.py for one stream alternating 2,000 ticks per world. Keep the same pair and AdamW moments. Both pairs improved on both primary objects on average during the late gaps, despite large drops at individual visits. Local beat Uniform on the ball after Discs at all six checks. It already had some of that advantage before Discs. Neither primary met the retention criterion. T10 alone led on ball and T8 alone on food in the Local pair. Check whether the selector can recover these advantages without world labels. This one order and one gap length are a weak test for protection against sustained forgetting.

## vm-00400 · Can a random newcomer earn training alongside four experienced Transformers?

[Report](../00400-newcomer/README.md). Use newcomer.py with the final vm-00391 T4, T6, T8 and T10 vectors, a random fifth and fresh private optimizers. The parents each trained on exactly Discs, Breakout and A. Both incumbents train every tick from 32 and a challenger tries every 16. New got 208 updates, spanning 11 stretches of 16 or 32 ticks. The last came at 49,264. All 48 A windows straddled a board replacement. No substantial skill emerged. Try a minimum stay after admission before changing which models may compete. One seed, one world order and different amounts of pretraining across models.

## vm-00401 · Does a random Transformer take up Breakout when the other two know Discs and A?

[Report](../00401-thirdworld/README.md). Use thirdworld.py with vm-00241 Run at 972k and vm-00243 Reverse at 12k. These branches share 960k training ticks. The third model starts with the random weights from vm-00400. The sole inactive challenger forecasts every 16 ticks. New trained on 528 of 19,690 windows contained in Breakout, with no increase in late share or ball skill. All three failed the ball criterion. At the first switch both parents fell to zero on open A, yet during A they scored over 85% on sampled live contests on every visit. These are different questions and timings. Reproduce the timing check from saved forecasts with thirdworld_letters.py. Test a minimum stay after a successful challenge to see whether short bursts limit learning.

## vm-00402 · Does the third Transformer learn Breakout given a million ticks?

[Report](../00402-longthird/README.md). Task 00417, longthird.py. Same two incumbent Transformers trained on Discs and A, one random newcomer, frozen vm-00222 vision, latest window only, two seats, all three compete every 16 ticks. Exact 60k vm-00401 prefix. At the last Breakout exit P1 and P2 scored 45.97% and 46.67% on the ball and New 0.60%. The newcomer won 335 challenges, with 332 stays of 16 ticks and three of 32. It received only 16 of the final 5,907 within-Breakout ticks. Board changes account for 2,672 of 2,704 within-A updates by New. P1 and P2 still scored 82.73% and 77.33% on A before return at 998k. Report 996k separately from 1M because the last world was A and both parents scored substantially higher on the ball after A. The fixed order prevents a causal attribution.

## vm-00403 · Can a Transformer keep its old skills by updating only 10% of its weights?

[Report](../00403-salience/README.md). Task 00418, salience.py and salience_eval.py. Same P1 and stream as vm-00401. One Transformer, no replay, one dense gradient per tick, fresh per-coordinate Adam states that pause outside the mask. Top and Random updated 269,920 of 2,699,200 coordinates each tick. Top touched 89.55% at least once. Random reached all by 2k and had the best A after the final three Breakout visits (87.26% vs Top 77.64%, Dense 49.55%). Across nine 4k gaps, Random had 87.25% just before A returned. Zeroing all but the last mask dropped late A below 0.5% for both. The additive code path survives masking. The first A timing remains hard and no arm reliably predicts the ball. Random had the smallest net weight movement. Compare lower-rate Dense before attributing its advantage to random selection itself.

## vm-00404 · Can a random tenth keep letters and learn the ball in a million ticks?

[Report](../00404-ratecontrol/README.md). Task 00419, ratecontrol.py and salience.py. Both methods used full inference and no replay. The early A advantage for a fresh random tenth shrank to 0.92 points over the last three Breakout exits. Both passed the 10.60% ball threshold at 990k and 996k. Ordinary training at the reduced rate reached 37.18% ball after Breakout, fell to 23.45% after Discs and recovered to 42.75% after A across the same visits. Its poison accuracy dropped 9.02 points away from Discs, versus 0.46 with random updates. Use matched phases when judging forgetting. A single dip can reverse before the next visit. The lower rate gave 1.64 times the first-visit displacement, limiting what we can infer about masking. Use 32-bit clocks and check the Random pilot on the original 3090. The comparison uses the 4090 for both sets of forecasts.

## vm-00405 · Can a fresh random 30% learn the ball faster while preserving Discs?

[Report](../00405-writebudget/README.md). Task 00420, writebudget.py. The shared trainer accepts a per-update budget. This run selected 809,760 positions at each step. All 72 saved pairs of masks contained the smaller selection. The ball first reached the threshold with exactly 107 hits at 360k and stayed above it at every later saved Breakout exit. It matched lower-rate Dense on the late mean within one hit. Ball accuracy after Breakout, after Discs and after A averaged 37.21%, 31.87% and 36.72% respectively. The 30% model lost 0.91 points on poison discs over both intervening visits versus 9.02 for Dense. Both random runs train and verify on the 3090 and evaluate on the 4090. Test another mask seed before generalizing.

## vm-00406 · How much does a Transformer forget in 200,000 ticks away?

[Report](../00406-longabsence/README.md). Task 00421, longabsence.py and longabsence_scores.py. Group vm-00402 into A → Discs → Breakout → new A boards, each 100k. The 300k point tests A before retraining. Ordinary dropped from 88.63% to 1.59% by tick 100,032 and still scored just 4.14% at 300k. By 300,500 it was back at 85.09%. Lower LR and Random 30% recovered within five points by the first return sample at 32 ticks. Random 10% retained A at 87.53% but reached only 2.69% on the ball. No method kept food or poison within five points of the end of Discs practice. Both scores partially rebounded during the final A block in every run. The first 31 updates after each change use windows spanning two worlds. Changes from vm-00405 include world order and exposure counts.

## vm-00407 · Can a Transformer play a cursor puzzle by drawing its next command?

[Report](../00407-cursor/README.md). Task 00422 introduced cursor_world.py, cursor_train.py and cursor_eval.py. Each decision predicts a four-frame letter and four frames of outcome. Three matching clear votes trigger one simulator action on a 6 × 6 grid. Cursor updates add eight frames, motion updates one. Seed 42201 reserves 180 ordered pairs throughout teaching and recovery. Frozen vm-00222 vision recovered all five commands across 1,296 boards each. P1 achieved both clicks with no extra moves on 180/180 unseen starts at 24k and 100k. Within 32 updates of switching to Discs every first-command tile was closest to blank. The first 31 windows contained both worlds. No first clicks after 200k away. The initial 500 demonstrations from P1 also scored zero. After 500 new demonstrations it still completed no clicks. The score measures usable control on new pairs in the same grid. It cannot establish whether the underlying rule was erased.

## vm-00408 · Does clearing the frame history protect cursor control?

[Report](../00408-cursor-switch/README.md). Task 00423. command_train.py resumes the predictor, moments and dense clocks. Mixed preserves the last 31 frames. Fresh waits for a full Discs window. Both lost cursor control without changing the reader. At 32 elapsed frames Fresh still had 180/180 hits after one update, Mixed had 0/180 after 32. At 16 updates all 720 initial command tiles in each were closest to blank. Compare both frames and optimizer steps. command_eval.py repeats the frozen rollouts, command_verify.py checks the updates and command_reference.py matches overlapping controls.

## vm-00409 · How quickly does cursor control come back?

[Report](../00409-cursor-return/README.md). Task 00424. Continue vm-00407 at 300,500 with the original optimizer and the actual visual history. Regenerate seed 42203 from its start, then take only the 11,500 remaining updates. The first 500 ended just after a first click. First clicks reached 175/180 on return at 6k versus 17/180 initially. At 12k both targets were completed optimally on all 180 starts. The runs use different demonstrations and optimizer histories. The samples cannot establish a speed ratio or which part of the skill survived.

## vm-00410 · Can smaller updates preserve autonomous cursor control?

[Report](../00410-cursor-rates/README.md). Task 00425. `command_motion.py` checks open +8 object centers by two inference paths and recounts saved pixels. `command_reference.py` verifies all 27 Ordinary checkpoints from vm-00407 through vm-00409. Use the three archived manifests. Random masks use seed 41801, fresh every update. Both masks leave all weights active for inference and pause Adam state outside the selection. Random 10% held up at +32 but cost more demonstrations to acquire the task. All four models produced first-command tiles closest to blank at +500 and after 200k updates away. At 300k, Random 10% still scored 85.87% on A but just 1.79% on the ball. A blank tile establishes a control failure without resolving whether the navigation rule was lost.

## vm-00411 · Do five command squares preserve cursor control?

[Report](../00411-cursor-squares/README.md). Task 00426. Use `square_world.py` for 8 × 8 squares with 2 px gaps, in UDLRC order. Off pixels are 48. For a command, 48 distinct random pixels in one square rise to 225 in each of four frames (42601 for practice, 42602 for frozen feedback). Reuse actual mask history. Decode via the largest sum across four frames with ties spending one action. Exact off inputs tie but 1,201/1,296 unlit reconstructions chose Left. Inspect first-command margins and repeated actions in `square_eval.py` alongside both clicks. `square_compare.py` pairs the same starts in vm-00408 and vm-00410 and checks movement and open motion. Rendering and reader changed together. At 500 Discs updates Lower LR retained 152/180 first clicks but at 200k away just 1/180. First return within five points was 2k demonstrations for Lower LR and Random 30%, 6k for Ordinary and Random 10%.

## vm-00412 · Can we still read the next direction when the cursor loses its way?

[Report](../00412-direction-probe/README.md). `movecheck.py` records 408 boards per saved vm-00411 snapshot. `movecheck_fit.py` fits offline ridge classifiers on 228 separate boards. `movecheck_features.py` and `movecheck_stats.py` reconstruct features and scores independently. `movecheck_media.py` shows native actions, changes across layers and the fixed and refitted predictions. Use the Makefile with a fresh OUT. After 10k Discs updates refitting at L6 gave 80–92% balanced accuracy while fixed L6 gave 25–31.7%. At 200k away all fixed L6 scores were 25%. Random 10% just reached 52% refitted against 42% for vision, with only 15 examples per vertical direction. A classifier trained with labels can use board geometry. It never steered or clicked.

## vm-00413 · Can unlabeled centering recover the original direction classifier?

[Report](../00413-direction-center/README.md). `recenter.py` takes the 852 unmarked boards outside both vm-00412 splits. `recenter_correct.py` translates L6 by the difference in means with fixed reader weights. `recenter_verify.py` and `recenter_check.py` independently verify the features and four equivalent score offsets. `recenter_media.py` displays individual boards. Use a fresh OUT and the vm-00222, vm-00411 and vm-00412 archives. After 10k Discs updates all four corrected readers scored 42.7–48% balanced accuracy and never chose Up or Down. Only 36 calibration boards had cursor and target in the same column. Direction scores varied much less across boards than at teaching. Centering alone cannot restore that variation.

## vm-00414 · Does doubling a trained Transformer delay forgetting?

[Report](../00414-double-depth/README.md). `deepgrowth.py` inserts six residual identities, transferring Adam by name. `deepgrowth_train.py` reproduces the first 500 unscaled steps for seven extra checks and trains Grown for 200k updates. `deepgrowth_verify.py` audits both switches. `deepgrowth_eval.py` supports FOLLOW=--follow, with ticks counted since growth. `deepgrowth_scores.py` recounts the saved command pixels, `deepgrowth_motion.py` measures open acquisition and parameter changes and `deepgrowth_media.py` displays paired paths. The two models fell below 80% between 12 and 16 updates. Doubling did little to slow changes to the inherited weights. The first 31 motion windows still include cursor frames.

## vm-00415 · Does protecting inherited weights help after doubling a Transformer?

[Report](../00415-growth-rates/README.md). `growthrate_train.py` reuses the exact doubled vm-00414 checkpoint. The six added blocks always train at 0.00003. Frozen updates only the added blocks’ weights and Adam state. Tenth and Hundredth scale the learning rate of all inherited coordinates, including the last normalization. Keep both learning rates distinct from the fraction of trainable weights. `growthrate_verify.py` checks both switch updates. `growthrate_eval.py` and `growthrate_scores.py` replay square control across 18 checkpoints. `growthrate_motion.py` checks object locations and displacement. `growthrate_media.py` makes the offline comparison. One sequence per method, with Tenth trained on a different card. After 200k updates, first clicks were 176/180 frozen, 0 at 10% and 162 at 1%, against 4 for Grown. The 1% rate kept Discs accuracy near Grown immediately after Discs, then lost most of it during Breakout. Ball accuracy was 12.3% versus 37.3%. Test the original six blocks at 1% to isolate the value of growth.

## vm-00416 · Do we need new layers to keep an old skill?

[Report](../00416-grow-again/README.md). `growagain_train.py` updates six blocks at 0.0000003 (Slow) or resumes Hundredth after 100k Discs updates and appends six blocks before the final normalization (Again). Again slows both inherited groups to 1% while training the fresh group at 0.00003. `growagain_verify.py` checks the three new phase starts, including the inherited moments. `growagain_eval.py` and `growagain_scores.py` compare frozen play against the same 12-block reference. `growagain_motion.py` includes 500 and 10k Breakout checks. `growagain_media.py` marks the shared prefix. Six slow blocks preserved 171/180 clicks after Discs and 151 after Breakout, but got 0/1,005 ball locations. Again scored 161 clicks and 60 ball hits. Its poison score fell from 60.1% to 40.0% in 500 updates and ended at 3.7%. Growth plus slowing the middle six was insufficient. Test the inherited path before concluding that its representation is lost.

## vm-00417 · How small can a Transformer be and still play the cursor game?

[Report](../00417-cursor-width/README.md). `cursorwidth_train.py` varies hidden width from 192 to 4 at fixed six blocks, four heads and frozen vision on the vm-00411 square demonstrations. All predictors start fresh with seed 43201. The earlier P1 checkpoint only fits width 192. `cursorwidth_verify.py` checks the first and last Adam updates and the full trace per size. `cursorwidth_eval.py` and `cursorwidth_scores.py` play and reconstruct all 54 assessments. `cursorwidth_media.py` compares 396 starts per check. First clicks at 100k were 138, 33, 0, 0, 1 and 2 out of 180 at widths 192, 96, 48, 24, 12 and 4. W96 clicked 35/36 aligned boards without opening with a click on any held start. W4 clicked 33/36 aligned boards but also opened with a click on 158 unaligned ones. Check both behaviors. No size reached 80%. One sequence and the late gains at W96 and W192 limit capacity claims.
